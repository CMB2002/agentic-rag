from __future__ import annotations

import math

import numpy as np
import pytest

from agrag.retrieval.bm25 import BM25
from agrag.retrieval.embeddings import HashingEmbedder, SemanticScorer
from agrag.retrieval.engine import HybridRetriever
from agrag.retrieval.fusion import mmr, reciprocal_rank_fusion

DOCS = [
    ["payments", "gateway", "retry", "pg-503"],
    ["risk", "engine", "fraud", "score"],
    ["payments", "payments", "payments", "refund"],
    ["kafka", "consumer", "lag", "partition", "partition", "skew", "hot", "key", "slow"],
]


# --- BM25 --------------------------------------------------------------------------------


def test_bm25_ranks_exact_terms_and_codes() -> None:
    bm25 = BM25(DOCS)
    assert bm25.top_k(["pg-503"], 3) == [(0, pytest.approx(bm25.scores(["pg-503"])[0]))]
    assert bm25.top_k(["fraud", "score"], 1)[0][0] == 1
    assert bm25.top_k(["unknown"], 3) == []


def test_bm25_idf_is_positive_and_rarer_terms_weigh_more() -> None:
    bm25 = BM25(DOCS)
    assert all(v > 0 for v in bm25.idf.values())
    assert bm25.idf["fraud"] > bm25.idf["payments"]


def test_bm25_term_frequency_saturates_and_length_normalises() -> None:
    bm25 = BM25(DOCS)
    scores = bm25.scores(["payments"])
    assert scores[2] > scores[0]  # more occurrences, higher score...
    assert scores[2] < 3 * scores[0]  # ...but sub-linearly (k1 saturation)


def test_bm25_matches_reference_formula() -> None:
    bm25 = BM25(DOCS, k1=1.5, b=0.75)
    n, df, tf, dl = 4, 1, 1, 4
    avgdl = sum(len(d) for d in DOCS) / 4
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expected = idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert bm25.scores(["fraud"])[1] == pytest.approx(expected, rel=1e-5)


def test_bm25_requires_documents() -> None:
    with pytest.raises(ValueError):
        BM25([])


# --- fusion & MMR ------------------------------------------------------------------------


def test_rrf_rewards_agreement_between_rankers() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert next(iter(fused)) == "b"
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_single_list_preserves_order() -> None:
    assert list(reciprocal_rank_fusion([[3, 1, 2]])) == [3, 1, 2]


def test_mmr_skips_near_duplicates() -> None:
    v = np.array([[1, 0, 0], [0.99, 0.141, 0], [0, 1, 0]], dtype=np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    relevance = np.array([1.0, 0.95, 0.6], dtype=np.float32)
    assert mmr(v[0], v, relevance, k=2, lam=0.5) == [0, 2]  # diverse
    assert mmr(v[0], v, relevance, k=2, lam=1.0) == [0, 1]  # pure relevance
    assert mmr(v[0], v, relevance, k=0) == [] and mmr(v[0], v[:0], relevance[:0], k=3) == []


# --- embeddings & retriever --------------------------------------------------------------


def test_hashing_embeddings_are_normalised_and_deterministic() -> None:
    emb = HashingEmbedder(dim=64)
    a, b, empty = emb.embed(["refund policy", "refund policy", ""])
    assert np.isclose(np.linalg.norm(a), 1.0) and np.array_equal(a, b) and not empty.any()


def test_semantic_scorer_caches_embeddings() -> None:
    calls = []

    class Counting(HashingEmbedder):
        def embed(self, texts):  # type: ignore[no-untyped-def]
            calls.append(len(texts))
            return super().embed(texts)

    scorer = SemanticScorer(Counting())
    first = scorer("refund", ["refund issued", "kafka lag"])
    second = scorer("refund", ["refund issued", "kafka lag"])
    assert first == second and first[0] > first[1]
    assert calls == [3]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_mode_finds_the_obvious_document(retriever: HybridRetriever, mode: str) -> None:
    hits = retriever.search(["What does INV-409 mean?"], mode=mode, k=5)  # type: ignore[arg-type]
    assert hits[0].doc_id == "services/inventory-service"


def test_multi_query_search_fuses_rankings(retriever: HybridRetriever) -> None:
    hits = retriever.search(["Risk Engine latency SLO", "Team Directory pager rotation"], k=10)
    docs = {h.doc_id for h in hits}
    assert {"services/risk-engine", "teams/team-directory"} <= docs
    assert all("rrf" in h.signals for h in hits)


def test_rerank_returns_k_with_mmr_ranks(retriever: HybridRetriever) -> None:
    hits = retriever.search(["payments processor outage failover"], k=15)
    reranked = retriever.rerank("payments processor outage failover", hits, 5)
    assert len(reranked) == 5 and len({h.chunk.id for h in reranked}) == 5
    assert [h.signals["mmr_rank"] for h in reranked] == [1, 2, 3, 4, 5]
    assert retriever.rerank("x", [], 5) == []
