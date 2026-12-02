"""Embedding backends: BGE via PyTorch/sentence-transformers, plus deterministic hash fallback."""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Protocol for dense text embedders returning L2-normalized float32 matrices."""

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray: ...


class BgeEmbedder:
    """Dense embedder powered by PyTorch + sentence-transformers (e.g. BAAI/bge-small-zh-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        hf_endpoint: str = "https://hf-mirror.com",
    ) -> None:
        if hf_endpoint and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = hf_endpoint
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        local_dir = Path("data/models") / model_name.replace("/", "--")
        load_target = str(local_dir) if local_dir.exists() else model_name
        self._model = SentenceTransformer(load_target, device="cpu")
        self._dim = int(self._model.get_sentence_embedding_dimension() or 512)

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        if is_query and "bge" in self.model_name.lower():
            # BGE v1.5 recommends query instruction prefix for Chinese/English retrieval
            prompt_prefix = "为这个句子生成表示以用于检索相关文章："
            prepared = [f"{prompt_prefix}{t}" for t in texts]
        else:
            prepared = texts
        vecs = self._model.encode(
            prepared,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


class HashEmbedder:
    """Zero-dependency deterministic n-gram hash embedder for offline CI and unit tests."""

    def __init__(self, dimension: int = 384) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _tokenize(self, text: str) -> list[str]:
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]*|[\u4e00-\u9fff]", text.lower())
        bigrams = [tokens[i] + tokens[i + 1] for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for tok in self._tokenize(text):
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self._dim
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                weight = 2.0 if ("sq-" in tok or any(c.isdigit() for c in tok)) else 1.0
                mat[row_idx, bucket] += sign * weight
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms


@lru_cache(maxsize=4)
def get_embedder(
    backend: str = "bge",
    model_name: str = "BAAI/bge-small-zh-v1.5",
    hf_endpoint: str = "https://hf-mirror.com",
) -> Embedder:
    """Create or reuse a cached embedder instance."""
    if backend == "hash":
        return HashEmbedder()
    return BgeEmbedder(model_name=model_name, hf_endpoint=hf_endpoint)
