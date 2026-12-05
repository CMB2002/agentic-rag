from __future__ import annotations

from collections.abc import Sequence

import pytest

from agrag.graph import DIRECT_REPLY, AgenticRAG, PipelineConfig, build_graph
from agrag.reasoning import Answer, Critique, OfflineReasoner
from agrag.retrieval.engine import Hit, HybridRetriever


def _nodes(state) -> list[str]:  # type: ignore[no-untyped-def]
    return [step["node"] for step in state["trace"]]


def test_graph_has_all_agents(retriever: HybridRetriever, reasoner: OfflineReasoner) -> None:
    graph = build_graph(retriever, reasoner, PipelineConfig())
    assert set(graph.get_graph().nodes) >= {
        "router",
        "direct",
        "retriever",
        "bridge",
        "reranker",
        "generator",
        "critic",
        "rewriter",
    }


def test_direct_route_skips_retrieval(
    retriever: HybridRetriever, reasoner: OfflineReasoner
) -> None:
    state = AgenticRAG(retriever, reasoner).ask("hello")
    assert _nodes(state) == ["router", "direct"]
    assert state["answer"].text == DIRECT_REPLY and state["contexts"] == []


def test_single_hop_path(retriever: HybridRetriever, reasoner: OfflineReasoner) -> None:
    state = AgenticRAG(retriever, reasoner).ask("What is the TTL for cached prices?")
    assert _nodes(state) == ["router", "retriever", "bridge", "reranker", "generator", "critic"]
    assert state["trace"][2]["skipped"] is True
    assert "60 seconds" in state["answer"].text
    assert state["critique"].verdict == "accept"
    assert len(state["contexts"]) == 5


def test_multi_hop_path_uses_bridge(retriever: HybridRetriever, reasoner: OfflineReasoner) -> None:
    state = AgenticRAG(retriever, reasoner).ask("Who leads the team that owns the Risk Engine?")
    bridge = next(s for s in state["trace"] if s["node"] == "bridge")
    assert bridge["follow_ups"][0].startswith("Trust & Safety")
    docs = {h.doc_id for h in state["contexts"]}
    assert {"services/risk-engine", "teams/team-directory"} <= docs
    assert len(state["contexts"]) == 7  # k + 2 for multi-hop
    assert "Priya Raman" in state["answer"].text


class AlwaysRetry(OfflineReasoner):
    """Critic that always wants another try; answers get worse on each attempt."""

    def __init__(self, base: OfflineReasoner) -> None:
        super().__init__(base.entities, similarity=base.similarity)
        self.calls = 0

    def critique(self, question: str, answer: Answer, contexts: Sequence[Hit]) -> Critique:
        self.calls += 1
        quality = 1.0 / self.calls  # first attempt is the best one
        return Critique(
            coverage=quality, groundedness=quality, verdict="retry", reason=f"attempt {self.calls}"
        )

    def generate(self, question: str, contexts: Sequence[Hit], focus: Sequence[str] = ()) -> Answer:
        return Answer(text=f"answer #{self.calls + 1}", citations=["x"])


def test_retry_loop_is_bounded_and_keeps_the_best_attempt(
    retriever: HybridRetriever, reasoner: OfflineReasoner
) -> None:
    agent = AlwaysRetry(reasoner)
    state = AgenticRAG(retriever, agent, PipelineConfig(max_retries=2)).ask(
        "What is the TTL for cached prices?"
    )
    assert _nodes(state).count("rewriter") == 2
    assert _nodes(state).count("critic") == 3
    assert state["attempts"] == 2
    assert state["answer"].text == "answer #1"  # retries never make the final answer worse
    assert state["best"]["attempt"] == 0


def test_rewriter_feeds_new_query_back_into_retrieval(
    retriever: HybridRetriever, reasoner: OfflineReasoner
) -> None:
    state = AgenticRAG(retriever, AlwaysRetry(reasoner), PipelineConfig(max_retries=1)).ask(
        "Can we ship during the holidays?"
    )
    rewrite = next(s for s in state["trace"] if s["node"] == "rewriter")
    retrievals = [s for s in state["trace"] if s["node"] == "retriever"]
    assert len(retrievals) == 2 and rewrite["query"] in retrievals[1]["queries"]


def test_disabled_components_give_plain_rag(
    retriever: HybridRetriever, reasoner: OfflineReasoner
) -> None:
    config = PipelineConfig(mode="dense", use_mmr=False, use_router=False, use_critic=False)
    state = AgenticRAG(retriever, reasoner, config).ask(
        "Who leads the team that owns the Risk Engine?"
    )
    assert state["decision"].route == "single_hop"
    assert next(s for s in state["trace"] if s["node"] == "bridge")["skipped"] is True
    assert state["critique"].reason == "critic disabled"
    assert len(state["contexts"]) == 5


def test_empty_question_is_rejected(retriever: HybridRetriever, reasoner: OfflineReasoner) -> None:
    with pytest.raises(ValueError):
        AgenticRAG(retriever, reasoner).ask("   ")
