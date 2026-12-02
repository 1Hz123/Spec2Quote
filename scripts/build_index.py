"""Parse all specification sheets and build persistent FAISS + BM25 index."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.db.session import init_db
from app.parser.pipeline import parse_directory
from app.retrieval.hybrid_retriever import HybridRetriever


def main() -> None:
    settings = get_settings()
    init_db(settings.database_url)
    chunks = parse_directory(settings.spec_dir)
    print(f"Parsed {len(chunks)} chunks from {settings.spec_dir}")

    retriever = HybridRetriever.from_chunks(
        chunks,
        default_mode=settings.retrieval_mode,
    )
    retriever.save(settings.index_dir)
    print(f"Saved FAISS & chunk store to {settings.index_dir}")


if __name__ == "__main__":
    main()
