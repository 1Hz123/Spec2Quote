"""Tests for SSE streaming, 429 backoff retry, circuit breaker and API hardening."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.agent.llm_client import CircuitBreaker, CircuitBreakerOpenError, OpenAICompatibleClient
from app.api import routes
from app.main import create_app
from app.retrieval.hybrid_retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.asyncio
async def test_sse_streaming_endpoint_emits_steps_tokens_and_quotation(
    test_db_url: str,
    offline_retriever: HybridRetriever,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", test_db_url)
    from app.config import get_settings

    get_settings.cache_clear()
    app = create_app()
    app.state.retriever = offline_retriever

    events: list[tuple[str, dict]] = []
    transport = httpx.ASGITransport(app=app)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://testserver") as client,
        client.stream(
            "POST",
            "/api/v1/quote/stream",
            json={"inquiry": "采购 60 台 SQ-VLV-316L-DN50 法兰气动球阀，FOB Shanghai"},
        ) as resp,
    ):
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            current_evt = ""
            async for line in resp.aiter_lines():
                if line.startswith("event:"):
                    current_evt = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    events.append((current_evt, json.loads(line.split(":", 1)[1].strip())))

    evt_names = [e[0] for e in events]
    assert "step" in evt_names
    assert "token" in evt_names
    assert "quotation" in evt_names
    assert evt_names[-1] == "done"

    quote_evt = next(data for name, data in events if name == "quotation")
    assert quote_evt["status"] == "quoted"
    assert quote_evt["quotation"]["total_price"] == 14383.95


@pytest.mark.asyncio
async def test_429_exponential_backoff_and_circuit_breaker_degradation(
    test_db_url: str,
    offline_retriever: HybridRetriever,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", test_db_url)
    from app.config import get_settings

    get_settings.cache_clear()

    # 1. Transient 429 recovers via retry
    calls = {"n": 0}

    def _transient(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok", "tool_calls": []}}]}
        )

    client = OpenAICompatibleClient(
        api_key="k",
        base_url="https://mock.local/v1",
        model="m",
        max_retries=3,
        backoff_base_seconds=0.01,
        transport=httpx.MockTransport(_transient),
    )
    res = await client.chat_completion(messages=[{"role": "user", "content": "hi"}])
    assert res.content == "ok"
    assert res.retries_used == 2

    # 2. Sustained 429 opens circuit breaker and degrades API to manual_review
    def _always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limit"})

    broken_llm = OpenAICompatibleClient(
        api_key="k",
        base_url="https://mock.local/v1",
        model="m",
        max_retries=1,
        backoff_base_seconds=0.005,
        circuit_breaker=CircuitBreaker(failure_threshold=1, reset_timeout_seconds=60.0),
        transport=httpx.MockTransport(_always_429),
    )
    app = create_app()
    app.state.retriever = offline_retriever
    app.state.llm_client = broken_llm

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api_client:
        r1 = await api_client.post("/api/v1/quote", json={"inquiry": "10台 SQ-VLV-316L-DN50 EXW"})
        assert r1.status_code == 200
        assert r1.json()["status"] == "manual_review"
        assert r1.json()["manual_review_required"] is True

    with pytest.raises(CircuitBreakerOpenError):
        await broken_llm.chat_completion(messages=[{"role": "user", "content": "hi"}])


async def _post_parse_preview(filename: str, payload: bytes) -> httpx.Response:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(
            "/api/v1/docs/parse-preview",
            files={"file": (filename, payload, "image/png")},
        )


@pytest.mark.asyncio
async def test_parse_preview_sanitizes_path_traversal_filename(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A multipart filename must never escape the temporary upload directory (CWE-22)."""
    # Stub the parser: this test is about filename handling, not OCR.
    monkeypatch.setattr(routes, "parse_document", lambda _path: ([], None))
    resp = await _post_parse_preview("..\\..\\pwned.png", b"\x89PNG\r\n\x1a\nfake")

    assert resp.status_code == 200
    assert resp.json()["filename"] == "pwned.png"
    assert not (ROOT / "pwned.png").exists()
    assert not (ROOT.parent / "pwned.png").exists()


def test_sanitize_upload_filename_edge_cases() -> None:
    assert routes.sanitize_upload_filename("..\\..\\pwned.png") == "pwned.png"
    assert routes.sanitize_upload_filename("C:\\Windows\\Temp\\abs.png") == "abs.png"
    assert routes.sanitize_upload_filename("/etc/cron.d/x.md") == "x.md"
    assert routes.sanitize_upload_filename("CON.png") == "_CON.png"
    assert routes.sanitize_upload_filename("..") == "upload"
    assert routes.sanitize_upload_filename(None) == "upload"


@pytest.mark.asyncio
async def test_parse_preview_rejects_corrupt_or_disguised_image() -> None:
    """Non-PNG/JPEG payloads must be a clean 422, not a 500 or a decoder crash."""
    corrupt = await _post_parse_preview("broken.png", b"not-a-real-png")
    assert corrupt.status_code == 422

    disguised_gif = await _post_parse_preview("fake.png", b"GIF89a" + b"\x00" * 256)
    assert disguised_gif.status_code == 422


@pytest.mark.asyncio
async def test_parse_preview_rejects_oversized_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 1024)
    resp = await _post_parse_preview("big.png", b"\x89PNG\r\n\x1a\n" + b"0" * 4096)
    assert resp.status_code == 413


@pytest.mark.asyncio
async def test_api_token_guard_blocks_then_allows(
    test_db_url: str,
    offline_retriever: HybridRetriever,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When API_TOKEN is configured, quotation endpoints require a bearer token."""
    from app.config import get_settings

    monkeypatch.setenv("DATABASE_URL", test_db_url)
    monkeypatch.setenv("API_TOKEN", "s3cret-token")
    get_settings.cache_clear()
    try:
        app = create_app()
        app.state.retriever = offline_retriever
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            denied = await client.post(
                "/api/v1/quote", json={"inquiry": "10台 SQ-VLV-316L-DN50 EXW"}
            )
            assert denied.status_code == 401

            allowed = await client.post(
                "/api/v1/quote",
                json={"inquiry": "10台 SQ-VLV-316L-DN50 EXW"},
                headers={"Authorization": "Bearer s3cret-token"},
            )
            assert allowed.status_code == 200
            assert allowed.json()["status"] == "quoted"
    finally:
        get_settings.cache_clear()
