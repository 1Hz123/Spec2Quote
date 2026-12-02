"""FastAPI application entrypoint and lifespan manager."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.db.session import init_db
from app.retrieval.hybrid_retriever import HybridRetriever


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize database schema/seed and load or build hybrid RAG index."""
    settings = get_settings()
    init_db(settings.database_url)
    if not hasattr(app.state, "retriever") or app.state.retriever is None:
        app.state.retriever = HybridRetriever.load_or_build(
            spec_dir=settings.spec_dir,
            index_dir=settings.index_dir,
            default_mode=settings.retrieval_mode,
        )
    yield


class SecurityHeadersMiddleware:
    """Pure ASGI middleware adding hardening headers without buffering the body.

    ``BaseHTTPMiddleware`` would wrap the response iterator, which risks delaying
    SSE events; this version only rewrites the ``http.response.start`` message.
    """

    _HEADERS = (
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"no-referrer"),
    )

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def _send(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = message.setdefault("headers", [])
                present = {name.lower() for name, _ in headers}
                for name, value in self._HEADERS:
                    if name not in present:
                        headers.append((name, value))
            await send(message)

        await self.app(scope, receive, _send)


def create_app() -> FastAPI:
    """Create configured FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="Spec2Quote: Complex Spec Hybrid RAG & Deterministic Quotation Agent",
        lifespan=lifespan,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.include_router(router)
    return app


app = create_app()


def run() -> None:
    """CLI entrypoint for `spec2quote-api`."""
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "development",
    )


if __name__ == "__main__":
    run()
