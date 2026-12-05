"""Rank fusion and Maximal Marginal Relevance."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import TypeVar

import numpy as np

T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(rankings: Sequence[Sequence[T]], k: int = 60) -> dict[T, float]:
    """RRF (Cormack et al., 2009): score(d) = sum over rankings of 1 / (k + rank(d)).

    Uses ranks only, so BM25 and cosine scores never need to be calibrated against each other.
    """
    fused: dict[T, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] += 1.0 / (k + rank)
    return dict(sorted(fused.items(), key=lambda kv: -kv[1]))


def mmr(
    query_vec: np.ndarray,
    candidate_vecs: np.ndarray,
    relevance: np.ndarray,
    k: int,
    lam: float = 0.7,
) -> list[int]:
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998).

    Greedily picks ``argmax lam * rel(d) - (1 - lam) * max_sim(d, selected)``.
    ``relevance`` is the min-max normalised retrieval score, so the hybrid signal is kept,
    while ``candidate_vecs`` drive the redundancy penalty. Returns positions into the
    candidate arrays.
    """
    n = len(relevance)
    if n == 0 or k <= 0:
        return []
    rel = relevance.astype(np.float32)
    low, high = float(np.min(rel)), float(np.max(rel))
    rel = (rel - low) / (high - low) if high > low else np.ones_like(rel)
    sims = candidate_vecs @ candidate_vecs.T
    selected: list[int] = []
    remaining = list(range(n))
    while remaining and len(selected) < k:
        if selected:
            redundancy = sims[np.ix_(remaining, selected)].max(axis=1)
        else:
            redundancy = np.zeros(len(remaining), dtype=np.float32)
        scores = lam * rel[remaining] - (1 - lam) * redundancy
        best = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining.remove(best)
    return selected
