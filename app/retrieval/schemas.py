"""Schemas for hybrid retrieval and reranking."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

RetrievalMode = Literal["bm25", "faiss", "hybrid", "hybrid_rerank"]


class SearchResult(BaseModel):
    """Single retrieved chunk with per-stage scoring telemetry."""

    chunk_id: str
    source: str
    page: int
    title: str
    chunk_type: str
    product_code: str | None = None
    material: str | None = None
    moq: int | None = None
    text: str
    score: float
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
