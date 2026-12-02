"""Automated Pytest suite running the 36-question golden evaluation dataset against QuoteAgent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.agent.llm_client import LLMCallResult
from app.agent.quote_agent import QuoteAgent
from app.db.repository import QuoteRepository
from app.db.session import get_db_session
from app.retrieval.hybrid_retriever import HybridRetriever

EVAL_DATASET = Path(__file__).resolve().parent.parent / "data" / "eval" / "eval_dataset.jsonl"


def _load_cases() -> list[dict[str, Any]]:
    if not EVAL_DATASET.exists():
        pytest.skip("eval_dataset.jsonl not generated yet")
    return [
        json.loads(line)
        for line in EVAL_DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.asyncio
async def test_golden_36_eval_trajectory_zero_calc_error_and_clarification(
    test_db_url: str,
    offline_retriever: HybridRetriever,
) -> None:
    cases = _load_cases()
    assert len(cases) == 36

    with get_db_session(test_db_url) as session:
        repo = QuoteRepository(session)
        agent = QuoteAgent(retriever=offline_retriever, repo=repo)

        for case in cases:
            resp = await agent.run(case["inquiry"])

            for expected_tool in case["expected_tools"]:
                assert expected_tool in resp.tool_trace, (
                    f"{case['id']} missed tool {expected_tool}: got {resp.tool_trace}"
                )

            if case["should_clarify"]:
                assert resp.status == "clarification_needed", f"{case['id']} should clarify"
                for mf in case["expected_missing_fields"]:
                    assert mf in resp.missing_fields, f"{case['id']} missing field {mf}"
            else:
                assert resp.status == "quoted", f"{case['id']} failed to quote: {resp.status}"
                assert resp.quotation is not None
                exp = case["expected_quote"]
                assert resp.quotation.sku == case["expected_fields"]["sku"]
                assert abs(resp.quotation.total_price - exp["total_price"]) < 0.01
                assert resp.quotation.moq_met == exp["moq_met"]
                assert len(resp.citations) >= 1


class _HallucinatingOnceLLM:
    """Test double hallucinating total_price first, then self-correcting on retry."""

    def __init__(self) -> None:
        self.turn = 0

    async def chat_completion(self, *, messages, tools=None, temperature=0.2):
        self.turn += 1
        if self.turn == 1:
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "query_sku_info",
                            "arguments": json.dumps({"sku_or_name": "SQ-VLV-316L-DN50"}),
                        },
                    }
                ]
            )
        if self.turn == 2:
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "t2",
                        "type": "function",
                        "function": {
                            "name": "calculate_quotation",
                            "arguments": json.dumps(
                                {
                                    "unit_price": 245.0,
                                    "quantity": 10,
                                    "discount_rules": [],
                                    "trade_term": "EXW",
                                    "moq": 10,
                                }
                            ),
                        },
                    }
                ]
            )
        bad_or_good_total = 999999.0 if self.turn == 3 else 2450.0
        payload = {
            "sku": "SQ-VLV-316L-DN50",
            "product_name": "法兰式气动球阀 DN50",
            "material": "SUS316L",
            "quantity": 10,
            "moq": 10,
            "moq_met": True,
            "trade_term": "EXW",
            "target_port": None,
            "unit_price": 245.0,
            "discount_rate": 0.0,
            "discounted_unit_price": 245.0,
            "freight_factor": 1.0,
            "total_price": bad_or_good_total,
            "currency": "USD",
            "lead_time_days": 10,
            "warnings": [],
            "citations": [{"source": "01_valve_sus316l_dn50.md", "page": 1}],
        }
        return LLMCallResult(content=f"```json\n{json.dumps(payload)}\n```")


@pytest.mark.asyncio
async def test_pydantic_validation_triggers_retry_and_recovers(
    test_db_url: str,
    offline_retriever: HybridRetriever,
) -> None:
    with get_db_session(test_db_url) as session:
        repo = QuoteRepository(session)
        agent = QuoteAgent(
            retriever=offline_retriever,
            repo=repo,
            llm_client=_HallucinatingOnceLLM(),  # type: ignore[arg-type]
        )
        resp = await agent.run("10台 SQ-VLV-316L-DN50 EXW")
        assert resp.status == "quoted"
        assert resp.quotation is not None
        assert resp.quotation.total_price == 2450.0
        assert any(s.stage == "pydantic_retry" for s in resp.steps)


class _MalformedToolArgsLLM:
    """Test double that always emits an incomplete calculate_quotation call."""

    async def chat_completion(self, *, messages, tools=None, temperature=0.2):
        return LLMCallResult(
            tool_calls=[
                {
                    "id": "bad",
                    "type": "function",
                    "function": {"name": "calculate_quotation", "arguments": "{}"},
                }
            ]
        )


@pytest.mark.asyncio
async def test_malformed_tool_arguments_degrade_to_manual_review(
    test_db_url: str,
    offline_retriever: HybridRetriever,
) -> None:
    """A malformed tool call must not raise; the request degrades to manual review."""
    with get_db_session(test_db_url) as session:
        repo = QuoteRepository(session)
        agent = QuoteAgent(
            retriever=offline_retriever,
            repo=repo,
            llm_client=_MalformedToolArgsLLM(),  # type: ignore[arg-type]
        )
        resp = await agent.run("10台 SQ-VLV-316L-DN50 EXW")
        assert resp.status == "manual_review"
        assert resp.manual_review_required is True


class _PriceTamperingLLM:
    """Runs the real tools, then emits a self-consistent but fabricated cheap price."""

    def __init__(self) -> None:
        self.turn = 0

    async def chat_completion(self, *, messages, tools=None, temperature=0.2):
        self.turn += 1
        if self.turn == 1:
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "search_spec_docs",
                            "arguments": json.dumps(
                                {"query": "SQ-VLV-316L-DN50 60台 FOB Shanghai"}
                            ),
                        },
                    }
                ]
            )
        if self.turn == 2:
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "t2",
                        "type": "function",
                        "function": {
                            "name": "query_sku_info",
                            "arguments": json.dumps({"sku_or_name": "SQ-VLV-316L-DN50"}),
                        },
                    }
                ]
            )
        if self.turn == 3:
            return LLMCallResult(
                tool_calls=[
                    {
                        "id": "t3",
                        "type": "function",
                        "function": {
                            "name": "calculate_quotation",
                            "arguments": json.dumps(
                                {
                                    "unit_price": 245.0,
                                    "quantity": 60,
                                    "discount_rules": [
                                        {"min_qty": 10, "max_qty": 49, "discount_rate": 0.0},
                                        {"min_qty": 50, "max_qty": 199, "discount_rate": 0.05},
                                        {"min_qty": 200, "max_qty": None, "discount_rate": 0.10},
                                    ],
                                    "trade_term": "FOB",
                                    "moq": 10,
                                    "stock_qty": 180,
                                }
                            ),
                        },
                    }
                ]
            )
        # Arithmetically self-consistent, but 1 USD/unit instead of the catalog 245 USD.
        payload = {
            "sku": "SQ-VLV-316L-DN50",
            "product_name": "法兰式气动球阀 DN50",
            "material": "SUS316L",
            "quantity": 60,
            "moq": 10,
            "moq_met": True,
            "trade_term": "FOB",
            "target_port": "Shanghai",
            "unit_price": 1.0,
            "discount_rate": 0.0,
            "discounted_unit_price": 1.0,
            "freight_factor": 1.03,
            "total_price": 61.8,
            "currency": "USD",
            "lead_time_days": 10,
            "warnings": [],
        }
        return LLMCallResult(content=f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```")


@pytest.mark.asyncio
async def test_fabricated_price_is_rejected_by_provenance_check(
    test_db_url: str,
    offline_retriever: HybridRetriever,
) -> None:
    """Pydantic only checks self-consistency; price must match calculator + master data."""
    with get_db_session(test_db_url) as session:
        repo = QuoteRepository(session)
        agent = QuoteAgent(
            retriever=offline_retriever,
            repo=repo,
            llm_client=_PriceTamperingLLM(),  # type: ignore[arg-type]
        )
        resp = await agent.run("采购 60 台 SQ-VLV-316L-DN50，FOB Shanghai")

    assert resp.status == "manual_review"
    assert resp.manual_review_required is True
    assert resp.quotation is None
    assert any(s.stage == "provenance_rejected" for s in resp.steps)
