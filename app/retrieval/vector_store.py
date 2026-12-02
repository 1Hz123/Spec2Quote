"""FAISS vector index with persistent storage and metadata filtering."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from app.parser.schemas import ParsedChunk


class FaissVectorStore:
    """FAISS IndexFlatIP store for L2-normalized embeddings."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[ParsedChunk] = []

    def add(self, embeddings: np.ndarray, chunks: list[ParsedChunk]) -> None:
        """Add normalized embeddings and corresponding ParsedChunks."""
        if len(chunks) == 0:
            return
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vecs.shape[0] != len(chunks):
            raise ValueError("Embeddings count must match chunks count.")
        self.index.add(vecs)
        self.chunks.extend(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
        material_filter: str | None = None,
    ) -> list[tuple[ParsedChunk, float]]:
        """Search FAISS index with optional post-filter on material metadata."""
        if self.index.ntotal == 0:
            return []

        q = np.ascontiguousarray(query_embedding.reshape(1, -1), dtype=np.float32)
        # Over-fetch when filtering by material so we still return up to top_k candidates
        fetch_k = min(self.index.ntotal, top_k * 5 if material_filter else top_k)
        scores, indices = self.index.search(q, fetch_k)

        results: list[tuple[ParsedChunk, float]] = []
        target_mat = material_filter.strip().lower() if material_filter else None

        for idx, score in zip(indices[0], scores[0], strict=True):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if target_mat:
                chunk_mat = (chunk.material or "").lower()
                if target_mat not in chunk_mat and target_mat not in chunk.text.lower():
                    continue
            results.append((chunk, float(score)))
            if len(results) >= top_k:
                break
        return results

    def save(self, directory: str | Path) -> None:
        """Persist FAISS index and serialized chunks to disk."""
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(dir_path / "specs.faiss"))
        payload = [chunk.model_dump() for chunk in self.chunks]
        (dir_path / "chunks.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> FaissVectorStore:
        """Load persisted FAISS index and chunks from disk."""
        dir_path = Path(directory)
        index = faiss.read_index(str(dir_path / "specs.faiss"))
        raw_chunks = json.loads((dir_path / "chunks.json").read_text(encoding="utf-8"))
        store = cls(dimension=index.d)
        store.index = index
        store.chunks = [ParsedChunk.model_validate(item) for item in raw_chunks]
        return store
