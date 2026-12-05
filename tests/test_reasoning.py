from __future__ import annotations

import json

import httpx
import pytest

from agrag.reasoning import Answer, ChatClient, Critique, LLMReasoner, OfflineReasoner
from agrag.retrieval.engine import HybridRetriever


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("hi there!", "direct"),
        ("thanks", "direct"),
        ("What does PG-409 mean?", "single_hop"),
        ("Who leads the team that owns the Risk Engine?", "multi_hop"),
        ("Which pager rotation covers the Auth Service?", "multi_hop"),
        ("What is the canary duration, and who approves freeze deploys?", "multi_hop"),
    ],
)
def test_router(reasoner: OfflineReasoner, question: str, route: str) -> None:
    assert reasoner.route(question).route == route


def test_router_splits_sub_questions(reasoner: OfflineReasoner) -> None:
    decision = reasoner.route(
        "PG-503 errors are spiking. Which feature flag do I enable, and what severity is it?"
    )
    assert decision.sub_questions == [
        "PG-503 errors are spiking",
        "Which feature flag do I enable",
        "what severity is it",
    ]


def test_bridge_follows_owner_entity_from_anchored_passage(
    reasoner: OfflineReasoner, retriever: HybridRetriever
) -> None:
    question = "Who leads the team that owns the Risk Engine?"
    hits = retriever.search([question], k=10)
    follow_ups = reasoner.bridge_queries(question, hits)
    assert follow_ups and follow_ups[0].startswith("Trust & Safety")


def test_bridge_resolves_anaphora(reasoner: OfflineReasoner, retriever: HybridRetriever) -> None:
    question = (
        "Checkout is slow. Which dependency should I check first, and what is its latency SLO?"
    )
    follow_ups = reasoner.bridge_queries(question, retriever.search([question], k=10))
    assert follow_ups[0] == "Risk Engine what is latency SLO"


def test_no_bridge_for_independent_questions(
    reasoner: OfflineReasoner, retriever: HybridRetriever
) -> None:
    question = "How long must a canary run before full rollout?"
    assert reasoner.bridge_queries(question, retriever.search([question], k=10)) == []


def test_generate_cites_sources_and_covers_each_hop(
    reasoner: OfflineReasoner, retriever: HybridRetriever
) -> None:
    question = "Who leads the team that owns the Risk Engine?"
    hits = retriever.search([question, "Trust & Safety team lead"], k=8)
    answer = reasoner.generate(question, hits, focus=["Trust & Safety team lead"])
    assert "Priya Raman" in answer.text
    assert {"teams/team-directory"} <= set(answer.citations)
    assert all(f"[{c}]" in answer.text for c in answer.citations)


def test_generate_without_context(reasoner: OfflineReasoner) -> None:
    answer = reasoner.generate("anything", [])
    assert answer.citations == [] and "could not find" in answer.text


def test_critique_accepts_grounded_answers_and_rejects_empty_ones(
    reasoner: OfflineReasoner, retriever: HybridRetriever
) -> None:
    question = "What is the TTL for cached prices?"
    hits = retriever.search([question], k=5)
    good = reasoner.critique(question, reasoner.generate(question, hits), hits)
    assert good.verdict == "accept" and good.groundedness == 1.0
    bad = reasoner.critique(question, Answer(text="I could not find this."), hits)
    assert bad.verdict == "retry"


def test_rewrite_adds_synonyms_and_feedback_terms(
    reasoner: OfflineReasoner, retriever: HybridRetriever
) -> None:
    question = "Can we ship code during the holidays?"
    hits = retriever.search([question], k=5)
    critique = Critique(coverage=0.2, groundedness=0, verdict="retry", missing_terms=["ship"])
    rewritten = reasoner.rewrite(question, critique, hits)
    assert rewritten.startswith(question) and "deploy" in rewritten
    assert len(rewritten.split()) > len(question.split())


# --- LLM backend (mocked HTTP, no key needed) ----------------------------------------------


def _client(handler) -> ChatClient:  # type: ignore[no-untyped-def]
    return ChatClient(
        "https://llm.example/v1", "test-key", "test-model", transport=httpx.MockTransport(handler)
    )


def test_llm_reasoner_uses_model_json(reasoner: OfflineReasoner) -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        content = {"route": "multi_hop", "sub_questions": ["a", "b"], "reason": "model says so"}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(content)}}]}
        )

    llm = LLMReasoner(_client(handler), reasoner)
    decision = llm.route("Who owns X and what is its SLO?")
    assert decision.route == "multi_hop" and decision.reason == "model says so"
    assert seen[0]["model"] == "test-model" and seen[0]["response_format"] == {
        "type": "json_object"
    }
    assert seen[0]["temperature"] == 0 and llm.fallbacks == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500),
        httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": '{"route": "teleport"}'}}]}),
        httpx.Response(200, json={"unexpected": True}),
    ],
)
def test_llm_reasoner_falls_back_per_step(
    reasoner: OfflineReasoner, response: httpx.Response
) -> None:
    llm = LLMReasoner(_client(lambda r: response), reasoner)
    assert llm.route("What does PG-409 mean?").route == "single_hop"  # offline answer
    assert len(llm.fallbacks) == 1 and llm.fallbacks[0].startswith("route:")


def test_llm_auth_header(reasoner: OfflineReasoner) -> None:
    headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        headers.update(request.headers)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"query": "q2"}'}}]})

    llm = LLMReasoner(_client(handler), reasoner)
    assert llm.rewrite("q", Critique(coverage=0, groundedness=0, verdict="retry"), []) == "q2"
    assert headers["authorization"] == "Bearer test-key"
