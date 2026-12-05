"""Text embedders. All return L2-normalised float32 matrices."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise
from typing import Any, Protocol

import numpy as np

from ..text import tokenize


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


@lru_cache(maxsize=200_000)
def _slot(feature: str, dim: int) -> tuple[int, float]:
    digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
    return digest % dim, 1.0 if digest >> 63 == 0 else -1.0


class HashingEmbedder:
    """Deterministic, offline embedder (signed feature hashing of words, bigrams, char n-grams).

    It is lexical, not semantic. It is used in tests and as a dependency-free fallback.
    """

    name = "hashing"

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            feats: Counter[str] = Counter(f"w:{t}" for t in tokens)
            feats.update(f"b:{a}_{b}" for a, b in pairwise(tokens))
            for tok in tokens:
                padded = f"<{tok}>"
                feats.update(f"c:{padded[i : i + 3]}" for i in range(len(padded) - 2))
            for feat, count in feats.items():
                idx, sign = _slot(feat, self.dim)
                weight = {"w": 1.0, "b": 0.6, "c": 0.2}[feat[0]]
                out[row, idx] += sign * weight * (1 + math.log(count))
        return l2_normalize(out)


class SentenceTransformerEmbedder:
    """Neural embedder; install with ``pip install 'agrag[semantic]'``."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError(
                "install the 'semantic' extra: pip install 'agrag[semantic]'"
            ) from exc
        self.name = f"st:{model_name.rsplit('/', 1)[-1]}"
        self._model: Any = SentenceTransformer(model_name)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vectors, dtype=np.float32)


class SemanticScorer:
    """Cosine similarity between a query and arbitrary texts, with an embedding cache."""

    def __init__(self, embedder: Embedder, cache_size: int = 20_000) -> None:
        self.embedder = embedder
        self.cache_size = cache_size
        self._cache: dict[str, np.ndarray] = {}

    def _vectors(self, texts: Sequence[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            if len(self._cache) + len(missing) > self.cache_size:
                self._cache.clear()
            for text, vec in zip(missing, self.embedder.embed(missing), strict=True):
                self._cache[text] = vec
        return np.stack([self._cache[t] for t in texts])

    def __call__(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        vecs = self._vectors([query, *texts])
        return [float(s) for s in vecs[1:] @ vecs[0]]


def create_embedder(kind: str, model_name: str | None = None) -> Embedder:
    if kind in {"st", "sentence-transformers"}:
        return SentenceTransformerEmbedder(model_name or "sentence-transformers/all-MiniLM-L6-v2")
    if kind == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown embedder '{kind}' (use 'st' or 'hashing')")
