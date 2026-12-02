"""BM25 sparse retrieval tailored for mixed Chinese prose and technical SKU/material codes."""

from __future__ import annotations

import re

import jieba
from rank_bm25 import BM25Okapi

from app.parser.schemas import ParsedChunk

# Suppress noisy jieba loading logs if any
jieba.setLogLevel(20)

TECH_CODE_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")


def tokenize_technical_text(text: str) -> list[str]:
    """Tokenize mixed Chinese/English technical specs while preserving SKU/material codes."""
    tokens: list[str] = []
    lower = text.lower()

    # Preserve compound technical identifiers (e.g. sq-vlv-316l-dn50, sus316l, f51-2205)
    for match in TECH_CODE_RE.findall(lower):
        tokens.append(match)
        if "-" in match or "_" in match:
            parts = [p for p in re.split(r"[-_./]+", match) if p]
            tokens.extend(parts)

    # Add jieba word segmentation for Chinese terms
    for word in jieba.cut_for_search(lower):
        w = word.strip()
        if w and not re.fullmatch(r"[\s|,:;()\[\]{}./-]+", w):
            tokens.append(w)

    return tokens


class BM25Index:
    """In-memory BM25Okapi index over ParsedChunks."""

    def __init__(self, chunks: list[ParsedChunk]) -> None:
        self.chunks = chunks
        self.corpus_tokens = [
            tokenize_technical_text(
                f"{c.title} {c.product_code or ''} {c.material or ''} {c.text}"
            )
            for c in chunks
        ]
        self._bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None

    def search(
        self,
        query: str,
        top_k: int = 20,
        material_filter: str | None = None,
    ) -> list[tuple[ParsedChunk, float]]:
        """Score all chunks with BM25 and return top-k matching optional material filter."""
        if not self._bm25 or not self.chunks:
            return []
        q_tokens = tokenize_technical_text(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)

        target_mat = material_filter.strip().lower() if material_filter else None
        results: list[tuple[ParsedChunk, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            if target_mat:
                chunk_mat = (chunk.material or "").lower()
                if target_mat not in chunk_mat and target_mat not in chunk.text.lower():
                    continue
            results.append((chunk, score))
            if len(results) >= top_k:
                break
        return results
