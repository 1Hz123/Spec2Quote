"""Cross-Encoder reranking via bge-reranker-base plus deterministic lexical fallback."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.parser.schemas import ParsedChunk
from app.retrieval.bm25_index import tokenize_technical_text


class Reranker(Protocol):
    """Protocol for query-document rerankers."""

    def score_pairs(self, query: str, chunks: list[ParsedChunk]) -> list[float]: ...


class BgeReranker:
    """Cross-Encoder reranker using BAAI/bge-reranker-base via sentence-transformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        hf_endpoint: str = "https://hf-mirror.com",
    ) -> None:
        if hf_endpoint and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = hf_endpoint
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        local_dir = Path("data/models") / model_name.replace("/", "--")
        load_target = str(local_dir) if local_dir.exists() else model_name
        self._model = CrossEncoder(load_target, device="cpu", max_length=512)

    def score_pairs(self, query: str, chunks: list[ParsedChunk]) -> list[float]:
        if not chunks:
            return []
        pairs = [(query, c.text) for c in chunks]
        scores = self._model.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]


class LexicalReranker:
    """Lightweight deterministic reranker prioritizing exact SKU/material/token overlap."""

    def score_pairs(self, query: str, chunks: list[ParsedChunk]) -> list[float]:
        q_tokens = set(tokenize_technical_text(query))
        q_lower = query.lower()
        scores: list[float] = []
        for chunk in chunks:
            c_tokens = set(tokenize_technical_text(chunk.text))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            bonus = 0.0
            if chunk.product_code and chunk.product_code.lower() in q_lower:
                bonus += 0.65
            if chunk.material and chunk.material.lower() in q_lower:
                bonus += 0.35
            if chunk.chunk_type == "table":
                bonus += 0.08
            scores.append(round(overlap + bonus, 6))
        return scores


@lru_cache(maxsize=4)
def get_reranker(
    backend: str = "bge",
    model_name: str = "BAAI/bge-reranker-base",
    hf_endpoint: str = "https://hf-mirror.com",
) -> Reranker:
    """Create or reuse a cached reranker instance."""
    if backend == "lexical":
        return LexicalReranker()
    return BgeReranker(model_name=model_name, hf_endpoint=hf_endpoint)
