"""Pydantic request and response schemas for the FastAPI layer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.retrieval.schemas import RetrievalMode


class QuoteRequest(BaseModel):
    """Customer quotation inquiry payload."""

    inquiry: str = Field(..., min_length=2, max_length=2000)
    retrieval_mode: RetrievalMode | None = None


class RetrieveRequest(BaseModel):
    """Direct hybrid retrieval inspection request."""

    query: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode = "hybrid_rerank"
    material_filter: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class HealthResponse(BaseModel):
    """Service readiness and dependency telemetry."""

    status: str
    database: str
    index_chunks: int
    retrieval_mode: str
    llm_mode: str
    extra: dict[str, Any] = Field(default_factory=dict)
