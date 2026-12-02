"""Hybrid Retriever: BM25 + FAISS + RRF fusion + Cross-Encoder reranking with ablation switches."""

from __future__ import annotations

from pathlib import Path

from app.config import get_settings
from app.parser.pipeline import parse_directory
from app.parser.schemas import ParsedChunk
from app.retrieval.bm25_index import BM25Index
from app.retrieval.embedder import Embedder, get_embedder
from app.retrieval.reranker import Reranker, get_reranker
from app.retrieval.schemas import RetrievalMode, SearchResult
from app.retrieval.vector_store import FaissVectorStore


class HybridRetriever:
    """Two-stage hybrid retrieval engine supporting 4 ablation modes."""

    def __init__(
        self,
        *,
        vector_store: FaissVectorStore,
        bm25_index: BM25Index,
        embedder: Embedder,
        reranker: Reranker | None = None,
        default_mode: RetrievalMode = "hybrid_rerank",
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.reranker = reranker
        self.default_mode = default_mode
        self.rrf_k = rrf_k

    @classmethod
    def from_chunks(
        cls,
        chunks: list[ParsedChunk],
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        default_mode: RetrievalMode = "hybrid_rerank",
    ) -> HybridRetriever:
        """Build both FAISS and BM25 indices from parsed document chunks."""
        settings = get_settings()
        emb = embedder or get_embedder(
            backend=settings.embedding_backend,
            model_name=settings.embedding_model,
            hf_endpoint=settings.hf_endpoint,
        )
        rr = reranker or get_reranker(
            backend=settings.reranker_backend,
            model_name=settings.reranker_model,
            hf_endpoint=settings.hf_endpoint,
        )
        store = FaissVectorStore(dimension=emb.dimension)
        if chunks:
            embeddings = emb.encode([c.text for c in chunks], is_query=False)
            store.add(embeddings, chunks)
        bm25 = BM25Index(chunks)
        return cls(
            vector_store=store,
            bm25_index=bm25,
            embedder=emb,
            reranker=rr,
            default_mode=default_mode,
        )

    def save(self, directory: str | Path) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        self.vector_store.save(directory)

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        default_mode: RetrievalMode = "hybrid_rerank",
    ) -> HybridRetriever:
        """Load persisted FAISS store and rebuild fast in-memory BM25 index."""
        settings = get_settings()
        emb = embedder or get_embedder(
            backend=settings.embedding_backend,
            model_name=settings.embedding_model,
            hf_endpoint=settings.hf_endpoint,
        )
        rr = reranker or get_reranker(
            backend=settings.reranker_backend,
            model_name=settings.reranker_model,
            hf_endpoint=settings.hf_endpoint,
        )
        store = FaissVectorStore.load(directory)
        bm25 = BM25Index(store.chunks)
        return cls(
            vector_store=store,
            bm25_index=bm25,
            embedder=emb,
            reranker=rr,
            default_mode=default_mode,
        )

    @classmethod
    def load_or_build(
        cls,
        *,
        spec_dir: str | Path | None = None,
        index_dir: str | Path | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        default_mode: RetrievalMode | None = None,
    ) -> HybridRetriever:
        """Load persisted index if available; otherwise parse specs and build it."""
        settings = get_settings()
        s_dir = Path(spec_dir or settings.spec_dir)
        i_dir = Path(index_dir or settings.index_dir)
        mode = default_mode or settings.retrieval_mode

        if (i_dir / "specs.faiss").exists() and (i_dir / "chunks.json").exists():
            return cls.load(i_dir, embedder=embedder, reranker=reranker, default_mode=mode)

        chunks = parse_directory(s_dir)
        retriever = cls.from_chunks(
            chunks,
            embedder=embedder,
            reranker=reranker,
            default_mode=mode,
        )
        if chunks:
            retriever.save(i_dir)
        return retriever

    def _to_search_result(
        self,
        chunk: ParsedChunk,
        *,
        score: float,
        bm25_score: float | None = None,
        dense_score: float | None = None,
        rrf_score: float | None = None,
        rerank_score: float | None = None,
    ) -> SearchResult:
        return SearchResult(
            chunk_id=chunk.chunk_id,
            source=chunk.source,
            page=chunk.page,
            title=chunk.title,
            chunk_type=chunk.chunk_type,
            product_code=chunk.product_code,
            material=chunk.material,
            moq=chunk.moq,
            text=chunk.text,
            score=round(score, 6),
            bm25_score=round(bm25_score, 6) if bm25_score is not None else None,
            dense_score=round(dense_score, 6) if dense_score is not None else None,
            rrf_score=round(rrf_score, 6) if rrf_score is not None else None,
            rerank_score=round(rerank_score, 6) if rerank_score is not None else None,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 20,
        mode: RetrievalMode | None = None,
        material_filter: str | None = None,
    ) -> list[SearchResult]:
        """Run retrieval under the given ablation mode (bm25/faiss/hybrid/hybrid_rerank)."""
        active_mode = mode or self.default_mode

        if active_mode == "bm25":
            hits = self.bm25_index.search(query, top_k=top_k, material_filter=material_filter)
            return [
                self._to_search_result(chunk, score=sc, bm25_score=sc)
                for chunk, sc in hits
            ]

        if active_mode == "faiss":
            q_emb = self.embedder.encode([query], is_query=True)
            hits = self.vector_store.search(
                q_emb[0], top_k=top_k, material_filter=material_filter
            )
            return [
                self._to_search_result(chunk, score=sc, dense_score=sc)
                for chunk, sc in hits
            ]

        # Dual-path recall for hybrid and hybrid_rerank
        bm25_hits = self.bm25_index.search(
            query, top_k=candidate_k, material_filter=material_filter
        )
        q_emb = self.embedder.encode([query], is_query=True)
        dense_hits = self.vector_store.search(
            q_emb[0], top_k=candidate_k, material_filter=material_filter
        )

        # Reciprocal Rank Fusion (RRF)
        fused: dict[str, dict[str, object]] = {}
        for rank, (chunk, b_score) in enumerate(bm25_hits, start=1):
            entry = fused.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "bm25": None, "dense": None, "rrf": 0.0},
            )
            entry["bm25"] = b_score
            entry["rrf"] = float(entry["rrf"]) + 1.0 / (self.rrf_k + rank)

        for rank, (chunk, d_score) in enumerate(dense_hits, start=1):
            entry = fused.setdefault(
                chunk.chunk_id,
                {"chunk": chunk, "bm25": None, "dense": None, "rrf": 0.0},
            )
            entry["dense"] = d_score
            entry["rrf"] = float(entry["rrf"]) + 1.0 / (self.rrf_k + rank)

        ordered = sorted(fused.values(), key=lambda x: float(x["rrf"]), reverse=True)[
            :candidate_k
        ]

        if active_mode == "hybrid" or self.reranker is None:
            return [
                self._to_search_result(
                    item["chunk"],  # type: ignore[arg-type]
                    score=float(item["rrf"]),
                    bm25_score=item["bm25"],  # type: ignore[arg-type]
                    dense_score=item["dense"],  # type: ignore[arg-type]
                    rrf_score=float(item["rrf"]),
                )
                for item in ordered[:top_k]
            ]

        # Cross-Encoder reranking on RRF top-20 -> top_k
        cand_chunks: list[ParsedChunk] = [item["chunk"] for item in ordered]  # type: ignore[misc]
        rerank_scores = self.reranker.score_pairs(query, cand_chunks)

        reranked = sorted(
            zip(ordered, rerank_scores, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [
            self._to_search_result(
                item["chunk"],  # type: ignore[arg-type]
                score=rr_score,
                bm25_score=item["bm25"],  # type: ignore[arg-type]
                dense_score=item["dense"],  # type: ignore[arg-type]
                rrf_score=float(item["rrf"]),
                rerank_score=rr_score,
            )
            for item, rr_score in reranked[:top_k]
        ]
