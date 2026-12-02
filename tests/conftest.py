"""Shared pytest fixtures for Spec2Quote offline and integration tests."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

# Force offline deterministic test defaults before importing app modules
os.environ.setdefault("LLM_MODE", "mock")
os.environ.setdefault("EMBEDDING_BACKEND", "hash")
os.environ.setdefault("RERANKER_BACKEND", "lexical")

from app.db.session import init_db
from app.parser.pipeline import parse_directory, parse_document
from app.retrieval.embedder import get_embedder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import get_reranker

ROOT = Path(__file__).resolve().parent.parent
SPECS_DIR = ROOT / "data" / "specs"
TEXT_EXTENSIONS = {".md", ".txt", ".pdf"}


def image_component_available() -> bool:
    """Whether the optional opencv-preprocessor package is installed."""
    return importlib.util.find_spec("opencv_preprocessor") is not None


@pytest.fixture(scope="session")
def test_db_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    db_dir = tmp_path_factory.mktemp("db")
    url = f"sqlite:///{(db_dir / 'test_spec2quote.db').as_posix()}"
    init_db(url)
    return url


@pytest.fixture(scope="session")
def parsed_chunks() -> list:
    if not SPECS_DIR.exists() or not any(SPECS_DIR.iterdir()):
        pytest.skip("data/specs has not been generated yet")
    if image_component_available():
        return parse_directory(SPECS_DIR)
    # CI installs only the main package (no OpenCV): build the index from the
    # text documents and let image-specific tests skip themselves.
    chunks: list = []
    for path in sorted(SPECS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS:
            chunks.extend(parse_document(path)[0])
    return chunks


@pytest.fixture(scope="session")
def offline_retriever(parsed_chunks: list) -> HybridRetriever:
    return HybridRetriever.from_chunks(
        parsed_chunks,
        embedder=get_embedder(backend="hash"),
        reranker=get_reranker(backend="lexical"),
        default_mode="hybrid_rerank",
    )
