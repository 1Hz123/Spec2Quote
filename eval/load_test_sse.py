"""Asyncio concurrent SSE benchmark measuring TTFT, TPOT, P50/P95 latency & 429 retry resilience."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent.llm_client import CircuitBreaker, CircuitBreakerOpenError, OpenAICompatibleClient
from app.db.session import init_db
from app.main import create_app
from app.parser.pipeline import parse_directory
from app.retrieval.embedder import get_embedder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import get_reranker

RESULTS_DIR = ROOT / "eval" / "results"
SAMPLE_INQUIRIES = [
    "采购 60 台 SQ-VLV-316L-DN50 SUS316L 法兰气动球阀，FOB Shanghai 报价",
    "双相钢高压闸阀 SQ-VLV-DUP-DN100 需要 30 台，FOB Qingdao",
    "采购 40 台 Inconel-625 高温针型阀 SQ-VLV-INC-DN25，FOB Shanghai",
    "询价 300 支防爆铂电阻温度传感器 SQ-SNS-PT100-M12，CIF Rotterdam",
    "请问 SQ-VLV-316L-DN50 法兰气动球阀怎么卖？",
]


async def _single_sse_request(client: httpx.AsyncClient, inquiry: str) -> dict[str, Any]:
    t_start = time.perf_counter()
    first_event_ms: float | None = None
    first_token_ms: float | None = None
    token_times: list[float] = []
    status_ok = False

    async with client.stream(
        "POST",
        "http://testserver/api/v1/quote/stream",
        json={"inquiry": inquiry},
    ) as resp:
        resp.raise_for_status()
        current_event = ""
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
                if first_event_ms is None:
                    first_event_ms = (time.perf_counter() - t_start) * 1000.0
            elif line.startswith("data:"):
                now_ms = (time.perf_counter() - t_start) * 1000.0
                if current_event == "token":
                    if first_token_ms is None:
                        first_token_ms = now_ms
                    token_times.append(now_ms)
                elif current_event == "done":
                    status_ok = True

    total_ms = (time.perf_counter() - t_start) * 1000.0
    tpot_ms = 0.0
    if len(token_times) >= 2:
        tpot_ms = (token_times[-1] - token_times[0]) / (len(token_times) - 1)

    return {
        "ok": status_ok,
        "ttft_ms": first_token_ms or first_event_ms or total_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": total_ms,
        "token_events": len(token_times),
    }


async def _verify_429_resilience() -> dict[str, Any]:
    """Verify backoff retry succeeds on transient 429s and circuit breaker trips on outage."""
    attempts = {"count": 0}

    def _transient_429_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            return httpx.Response(429, json={"error": "rate_limit_exceeded"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "recovered ok", "tool_calls": []}}]},
        )

    cb = CircuitBreaker(failure_threshold=2, reset_timeout_seconds=30.0)
    client = OpenAICompatibleClient(
        api_key="test",
        base_url="https://mock.local/v1",
        model="mock",
        max_retries=3,
        backoff_base_seconds=0.02,
        circuit_breaker=cb,
        transport=httpx.MockTransport(_transient_429_handler),
    )
    res = await client.chat_completion(messages=[{"role": "user", "content": "hi"}])

    # Now test sustained 429 tripping circuit breaker
    def _always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate_limit_exceeded"})

    failing_client = OpenAICompatibleClient(
        api_key="test",
        base_url="https://mock.local/v1",
        model="mock",
        max_retries=1,
        backoff_base_seconds=0.01,
        circuit_breaker=CircuitBreaker(failure_threshold=2, reset_timeout_seconds=30.0),
        transport=httpx.MockTransport(_always_429),
    )
    for _ in range(2):
        with contextlib.suppress(Exception):
            await failing_client.chat_completion(messages=[{"role": "user", "content": "hi"}])

    tripped = False
    try:
        await failing_client.chat_completion(messages=[{"role": "user", "content": "hi"}])
    except CircuitBreakerOpenError:
        tripped = True

    return {
        "transient_429_attempts": attempts["count"],
        "transient_429_recovered": res.content == "recovered ok",
        "circuit_breaker_tripped_after_threshold": tripped,
        "circuit_breaker_state": failing_client.circuit_breaker.state(),
    }


async def run_benchmark() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    app = create_app()
    init_db()
    app.state.retriever = HybridRetriever.from_chunks(
        parse_directory(ROOT / "data" / "specs"),
        embedder=get_embedder(backend="hash"),
        reranker=get_reranker(backend="lexical"),
    )

    transport = httpx.ASGITransport(app=app)
    concurrency_levels = [5, 10, 20]
    level_reports: list[dict[str, Any]] = []

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        for conc in concurrency_levels:
            t0 = time.perf_counter()
            tasks = [
                _single_sse_request(client, SAMPLE_INQUIRIES[i % len(SAMPLE_INQUIRIES)])
                for i in range(conc)
            ]
            metrics = await asyncio.gather(*tasks)
            wall_s = time.perf_counter() - t0

            ttfts = [m["ttft_ms"] for m in metrics]
            tpots = [m["tpot_ms"] for m in metrics]
            e2es = [m["e2e_ms"] for m in metrics]
            ok_cnt = sum(1 for m in metrics if m["ok"])

            level_reports.append(
                {
                    "concurrency": conc,
                    "requests": len(metrics),
                    "success_rate": round(ok_cnt / len(metrics), 4),
                    "throughput_rps": round(len(metrics) / max(0.001, wall_s), 2),
                    "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
                    "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                    "tpot_avg_ms": round(float(np.mean(tpots)), 2),
                    "e2e_p50_ms": round(float(np.percentile(e2es, 50)), 2),
                    "e2e_p95_ms": round(float(np.percentile(e2es, 95)), 2),
                }
            )

    resilience = await _verify_429_resilience()
    report = {
        "sse_concurrency_benchmarks": level_reports,
        "rate_limit_429_resilience": resilience,
    }
    (RESULTS_DIR / "sse_benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(run_benchmark())
