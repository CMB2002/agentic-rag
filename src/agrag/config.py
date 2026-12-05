"""Runtime settings (``AGRAG_*`` environment variables) and component factory."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from .corpus import extract_entities, load_corpus
from .reasoning import ChatClient, LLMReasoner, OfflineReasoner, Reasoner
from .retrieval.embeddings import SemanticScorer, create_embedder
from .retrieval.engine import HybridRetriever


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGRAG_", extra="ignore")

    corpus_dir: Path = Path("data/corpus")
    eval_file: Path = Path("data/eval/questions.jsonl")
    embedder: Literal["st", "hashing"] = "st"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_chars: int = 700

    reasoner: Literal["offline", "llm"] = "offline"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr | None = None
    llm_model: str = "gpt-4o-mini"


def build_components(settings: Settings) -> tuple[HybridRetriever, Reasoner]:
    chunks = load_corpus(settings.corpus_dir, max_chars=settings.chunk_chars)
    retriever = HybridRetriever(
        chunks, create_embedder(settings.embedder, settings.embedding_model)
    )
    offline = OfflineReasoner(
        extract_entities(chunks), similarity=SemanticScorer(retriever.embedder)
    )
    if settings.reasoner == "llm":
        if settings.llm_api_key is None:
            raise SystemExit("AGRAG_REASONER=llm requires AGRAG_LLM_API_KEY")
        client = ChatClient(
            settings.llm_base_url, settings.llm_api_key.get_secret_value(), settings.llm_model
        )
        return retriever, LLMReasoner(client, offline)
    return retriever, offline
