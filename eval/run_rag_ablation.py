"""Run 4-mode RAG ablation experiment (BM25, FAISS, Hybrid RRF, Hybrid + Cross-Encoder Rerank)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.parser.pipeline import parse_directory
from app.retrieval.embedder import get_embedder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import get_reranker
from app.retrieval.schemas import RetrievalMode

EVAL_DATASET = ROOT / "data" / "eval" / "eval_dataset.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"


def _load_eval_cases() -> list[dict[str, Any]]:
    lines = [
        ln.strip()
        for ln in EVAL_DATASET.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    return [json.loads(ln) for ln in lines if json.loads(ln).get("expected_doc")]


def evaluate_mode(
    retriever: HybridRetriever,
    cases: list[dict[str, Any]],
    mode: RetrievalMode,
) -> dict[str, Any]:
    hits_at_1 = 0
    hits_at_5 = 0
    mrr_sum = 0.0
    page_hits_at_1 = 0
    page_hits_at_5 = 0
    page_mrr_sum = 0.0
    latencies_ms: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        results = retriever.search(case["inquiry"], top_k=5, mode=mode)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        expected_doc = case["expected_doc"]
        expected_pages = set(case.get("expected_pages") or [])

        # Document-level: is the gold spec sheet anywhere in the top-k, and at which rank?
        rank_hit: int | None = None
        for rank, res in enumerate(results, start=1):
            if res.source == expected_doc:
                rank_hit = rank
                break

        # Page-level (stricter): the gold spec sheet *and* a gold page must match.
        page_rank_hit: int | None = None
        for rank, res in enumerate(results, start=1):
            if res.source != expected_doc:
                continue
            if not expected_pages or res.page in expected_pages:
                page_rank_hit = rank
                break

        if rank_hit == 1:
            hits_at_1 += 1
        if rank_hit is not None:
            hits_at_5 += 1
            mrr_sum += 1.0 / rank_hit

        if page_rank_hit == 1:
            page_hits_at_1 += 1
        if page_rank_hit is not None:
            page_hits_at_5 += 1
            page_mrr_sum += 1.0 / page_rank_hit

    n = max(1, len(cases))
    return {
        "mode": mode,
        "queries": len(cases),
        "recall_at_1": round(hits_at_1 / n, 4),
        "recall_at_5": round(hits_at_5 / n, 4),
        "mrr_at_5": round(mrr_sum / n, 4),
        "page_recall_at_1": round(page_hits_at_1 / n, 4),
        "page_recall_at_5": round(page_hits_at_5 / n, 4),
        "page_mrr_at_5": round(page_mrr_sum / n, 4),
        "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--offline-fast", action="store_true", help="Use hash embedder + lexical reranker"
    )
    parser.add_argument(
        "--use-index",
        action="store_true",
        help="Reuse the persisted FAISS index in data/index instead of re-parsing all specs",
    )
    args = parser.parse_args()

    settings = get_settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cases = _load_eval_cases()

    if args.offline_fast:
        embedder = get_embedder(backend="hash")
        reranker = get_reranker(backend="lexical")
    else:
        embedder = get_embedder(
            backend=settings.embedding_backend,
            model_name=settings.embedding_model,
            hf_endpoint=settings.hf_endpoint,
        )
        reranker = get_reranker(
            backend=settings.reranker_backend,
            model_name=settings.reranker_model,
            hf_endpoint=settings.hf_endpoint,
        )

    index_ready = (settings.index_dir / "specs.faiss").exists()
    if args.use_index and index_ready and not args.offline_fast:
        retriever = HybridRetriever.load(
            settings.index_dir, embedder=embedder, reranker=reranker
        )
        total_chunks = len(retriever.vector_store.chunks)
    else:
        chunks = parse_directory(settings.spec_dir)
        retriever = HybridRetriever.from_chunks(chunks, embedder=embedder, reranker=reranker)
        total_chunks = len(chunks)
        if not args.offline_fast:
            retriever.save(settings.index_dir)

    modes: list[RetrievalMode] = ["bm25", "faiss", "hybrid", "hybrid_rerank"]
    ablation_rows = [evaluate_mode(retriever, cases, m) for m in modes]

    report = {
        "embedding_backend": "hash" if args.offline_fast else settings.embedding_model,
        "reranker_backend": "lexical" if args.offline_fast else settings.reranker_model,
        "total_chunks": total_chunks,
        "eval_queries": len(cases),
        "results": ablation_rows,
    }
    out_path = RESULTS_DIR / "rag_ablation.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
