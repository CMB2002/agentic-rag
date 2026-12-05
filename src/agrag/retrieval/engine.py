"""Hybrid retriever: BM25 + FAISS dense search, fused with RRF, re-ranked with MMR."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import faiss
import numpy as np

from ..corpus import Chunk
from ..text import tokenize
from .bm25 import BM25
from .embeddings import Embedder
from .fusion import mmr, reciprocal_rank_fusion

Mode = Literal["bm25", "dense", "hybrid"]


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: Chunk
    score: float
    signals: dict[str, float] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id


class HybridRetriever:
    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, *, rrf_k: int = 60) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.bm25 = BM25([tokenize(c.text) for c in self.chunks])
        self.vectors = embedder.embed([c.text for c in self.chunks])
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)
        self._position = {c.id: i for i, c in enumerate(self.chunks)}

    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.embed([query])[0]

    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:
        scores, ids = self.index.search(
            self.embed_query(query).reshape(1, -1), min(k, len(self.chunks))
        )
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]

    def rankings(self, query: str, mode: Mode, depth: int) -> list[list[int]]:
        lists = []
        if mode in ("bm25", "hybrid"):
            lists.append([i for i, _ in self.bm25.top_k(tokenize(query), depth)])
        if mode in ("dense", "hybrid"):
            lists.append([i for i, _ in self._dense(query, depth)])
        return lists

    def search(
        self, queries: Sequence[str], *, mode: Mode = "hybrid", k: int = 20, depth: int = 30
    ) -> list[Hit]:
        """Retrieve for one or more queries; all ranked lists are fused with RRF.

        With a single query and a single signal, RRF preserves the original order, so
        ``mode="bm25"`` / ``"dense"`` behave as pure baselines.
        """
        lists = [r for q in queries if q.strip() for r in self.rankings(q, mode, depth)]
        fused = reciprocal_rank_fusion(lists, self.rrf_k)
        return [
            Hit(self.chunks[i], score, {"rrf": round(score, 5)})
            for i, score in list(fused.items())[:k]
        ]

    def rerank(self, query: str, hits: Sequence[Hit], k: int, *, lam: float = 0.7) -> list[Hit]:
        """MMR: keep relevance high while removing near-duplicate chunks."""
        if not hits:
            return []
        idx = [self._position[h.chunk.id] for h in hits]
        order = mmr(
            self.embed_query(query),
            self.vectors[idx],
            np.array([h.score for h in hits], dtype=np.float32),
            k,
            lam,
        )
        return [
            replace(hits[p], signals={**hits[p].signals, "mmr_rank": float(r)})
            for r, p in enumerate(order, start=1)
        ]
