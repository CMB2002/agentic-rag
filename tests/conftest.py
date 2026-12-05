from __future__ import annotations

from pathlib import Path

import pytest

from agrag.corpus import Chunk, extract_entities, load_corpus
from agrag.reasoning import OfflineReasoner
from agrag.retrieval.embeddings import HashingEmbedder, SemanticScorer
from agrag.retrieval.engine import HybridRetriever

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "data" / "corpus"
EVAL_FILE = REPO / "data" / "eval" / "questions.jsonl"


@pytest.fixture(scope="session")
def chunks() -> list[Chunk]:
    return load_corpus(CORPUS)


@pytest.fixture(scope="session")
def retriever(chunks: list[Chunk]) -> HybridRetriever:
    return HybridRetriever(chunks, HashingEmbedder())


@pytest.fixture(scope="session")
def reasoner(chunks: list[Chunk], retriever: HybridRetriever) -> OfflineReasoner:
    return OfflineReasoner(extract_entities(chunks), similarity=SemanticScorer(retriever.embedder))
