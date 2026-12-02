"""Run 36-case Agent trajectory, exact calc, LLM-as-Judge faithfulness & Pass@5 stability."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent.llm_client import OpenAICompatibleClient, build_llm_client
from app.agent.quote_agent import QuoteAgent
from app.config import get_settings
from app.db.repository import QuoteRepository
from app.db.session import get_db_session, init_db
from app.parser.pipeline import parse_directory
from app.retrieval.embedder import get_embedder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import get_reranker

EVAL_DATASET = ROOT / "data" / "eval" / "eval_dataset.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"


async def _judge_faithfulness(
    inquiry: str,
    response_dict: dict[str, Any],
    *,
    llm_judge: OpenAICompatibleClient | None = None,
) -> dict[str, Any]:
    """Evaluate faithfulness of response against tool outputs & retrieved citations."""
    if llm_judge is not None:
        prompt = (
            "You are a strict RAG Faithfulness Judge. Score from 0.0 to 1.0 whether the "
            "quotation answer and numbers are fully grounded in the citations and deterministic "
            'tool outputs without fabrication. Return JSON: {"score": float, '
            '"reason": str}.\n\n'
            f"Inquiry: {inquiry}\nResponse: {json.dumps(response_dict, ensure_ascii=False)}"
        )
        res = await llm_judge.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        try:
            parsed = json.loads(res.content)
            return {"score": float(parsed["score"]), "reason": str(parsed.get("reason", ""))}
        except Exception:
            pass

    # Deterministic groundedness verifier when running offline
    status = response_dict["status"]
    if status == "clarification_needed":
        trace = response_dict.get("tool_trace", [])
        grounded = bool(response_dict.get("clarification_question")) and (
            "ask_clarification" in trace
        )
        return {"score": 1.0 if grounded else 0.0, "reason": "Clarification grounded"}

    if status != "quoted" or not response_dict.get("quotation"):
        return {"score": 0.0, "reason": f"Unexpected status {status}"}

    q = response_dict["quotation"]
    citations = response_dict.get("citations", [])
    has_citation = len(citations) > 0
    has_calc = "calculate_quotation" in response_dict.get("tool_trace", [])
    expected_total = round(
        q["unit_price"] * (1.0 - q["discount_rate"]) * q["quantity"] * q["freight_factor"],
        2,
    )
    math_exact = abs(q["total_price"] - expected_total) < 0.02
    score = 1.0 if (has_citation and has_calc and math_exact) else 0.5
    return {
        "score": score,
        "reason": f"citation={has_citation}, calc_tool={has_calc}, math_exact={math_exact}",
    }


async def run_all(offline_fast: bool = False) -> None:
    settings = get_settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    init_db(settings.database_url)

    cases = [
        json.loads(ln)
        for ln in EVAL_DATASET.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    if offline_fast:
        retriever = HybridRetriever.from_chunks(
            parse_directory(settings.spec_dir),
            embedder=get_embedder(backend="hash"),
            reranker=get_reranker(backend="lexical"),
        )
    else:
        retriever = HybridRetriever.load_or_build(
            spec_dir=settings.spec_dir,
            index_dir=settings.index_dir,
        )

    llm_client = build_llm_client()
    llm_judge = llm_client if isinstance(llm_client, OpenAICompatibleClient) else None

    tool_matches = 0
    calc_exact_matches = 0
    calc_total_cases = 0
    clarify_correct = 0
    clarify_total = 0
    faithfulness_scores: list[float] = []
    case_logs: list[dict[str, Any]] = []

    with get_db_session(settings.database_url) as session:
        repo = QuoteRepository(session)
        agent = QuoteAgent(retriever=retriever, repo=repo, llm_client=llm_client)

        for case in cases:
            resp = await agent.run(case["inquiry"])
            tool_ok = all(t in resp.tool_trace for t in case["expected_tools"])
            if tool_ok:
                tool_matches += 1

            calc_ok: bool | None = None
            if case["expected_quote"] is not None:
                calc_total_cases += 1
                if resp.quotation is not None:
                    exp = case["expected_quote"]
                    calc_ok = (
                        resp.quotation.sku == case["expected_fields"]["sku"]
                        and abs(resp.quotation.total_price - exp["total_price"]) < 0.01
                        and resp.quotation.moq_met == exp["moq_met"]
                    )
                else:
                    calc_ok = False
                if calc_ok:
                    calc_exact_matches += 1

            if case["should_clarify"]:
                clarify_total += 1
                c_ok = resp.status == "clarification_needed" and all(
                    mf in resp.missing_fields for mf in case["expected_missing_fields"]
                )
                if c_ok:
                    clarify_correct += 1

            judge_res = await _judge_faithfulness(
                case["inquiry"], resp.model_dump(), llm_judge=llm_judge
            )
            faithfulness_scores.append(judge_res["score"])

            case_logs.append(
                {
                    "id": case["id"],
                    "status": resp.status,
                    "tool_trace": resp.tool_trace,
                    "tool_ok": tool_ok,
                    "calc_ok": calc_ok,
                    "faithfulness": judge_res["score"],
                }
            )

        # Stability / Consistency Pass@5 across 10 core inquiries at temperature=0.3
        stability_agent = QuoteAgent(
            retriever=retriever, repo=repo, llm_client=llm_client, temperature=0.3
        )
        stability_cases = [c for c in cases if c["expected_quote"] is not None][:10]
        pass_at_5_count = 0
        stability_details: list[dict[str, Any]] = []

        for sc in stability_cases:
            totals: list[float | None] = []
            for _ in range(5):
                r = await stability_agent.run(sc["inquiry"])
                totals.append(r.quotation.total_price if r.quotation else None)
            expected_tot = sc["expected_quote"]["total_price"]
            consistent = all(t is not None and abs(t - expected_tot) < 0.01 for t in totals)
            if consistent:
                pass_at_5_count += 1
            stability_details.append(
                {
                    "id": sc["id"],
                    "expected_total": expected_tot,
                    "runs_total_prices": totals,
                    "pass_at_5": consistent,
                }
            )

    agent_report = {
        "total_cases": len(cases),
        "llm_mode": settings.llm_mode,
        "tool_trajectory_accuracy": round(tool_matches / max(1, len(cases)), 4),
        "zero_error_calc_accuracy": round(calc_exact_matches / max(1, calc_total_cases), 4),
        "clarification_guardrail_accuracy": round(clarify_correct / max(1, clarify_total), 4),
        "avg_faithfulness_score": round(
            sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 4
        ),
        "cases": case_logs,
    }
    stability_report = {
        "temperature": 0.3,
        "core_inquiries": len(stability_cases),
        "runs_per_inquiry": 5,
        "pass_at_5_rate": round(pass_at_5_count / max(1, len(stability_cases)), 4),
        "details": stability_details,
    }

    (RESULTS_DIR / "agent_eval.json").write_text(
        json.dumps(agent_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "stability_eval.json").write_text(
        json.dumps(stability_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {k: v for k, v in agent_report.items() if k != "cases"}
    print("Agent Eval:", json.dumps(summary, ensure_ascii=False, indent=2))
    stability = {k: v for k, v in stability_report.items() if k != "details"}
    print("Stability Eval:", json.dumps(stability, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-fast", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_all(offline_fast=args.offline_fast))


if __name__ == "__main__":
    main()
