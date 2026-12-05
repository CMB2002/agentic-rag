"""The agent graph, built with LangGraph.

    START → router ─┬─ direct ─────────────────────────────────────────────→ END
                    └─ retriever → bridge → reranker → generator → critic ─┬→ END
                          ↑                                                │
                          └──────────────── rewriter ←──── (retry) ────────┘

* router    : classifies the question (direct / single-hop / multi-hop) and splits sub-questions
* retriever : hybrid BM25 + dense search per query, fused with Reciprocal Rank Fusion
* bridge    : multi-hop only, follows entities found in hop 1 into a second retrieval
* reranker  : Maximal Marginal Relevance for relevance and diversity
* generator : grounded answer with [doc_id] citations
* critic    : checks coverage and groundedness, then accepts or asks for a rewrite (bounded loop)
* rewriter  : query expansion (synonyms + pseudo-relevance feedback)
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .reasoning import Answer, Critique, Reasoner, RouteDecision
from .retrieval.engine import Hit, HybridRetriever, Mode
from .retrieval.fusion import reciprocal_rank_fusion

DIRECT_REPLY = (
    "Hi! Ask me about the Northwind platform: services, runbooks, incident and deployment "
    "policies, or who owns what."
)


@dataclass(frozen=True)
class PipelineConfig:
    """Feature switches. Turning them off yields the ablation baselines used in evaluation."""

    name: str = "agentic"
    mode: Mode = "hybrid"
    use_mmr: bool = True
    use_router: bool = True
    use_critic: bool = True
    k: int = 5
    depth: int = 30
    candidates: int = 20
    mmr_lambda: float = 0.7
    max_retries: int = 2


class RAGState(TypedDict, total=False):
    question: str
    decision: RouteDecision
    queries: list[str]
    candidates: list[Hit]
    contexts: list[Hit]
    answer: Answer
    critique: Critique
    attempts: int
    best: dict[str, Any]
    trace: Annotated[list[dict[str, Any]], operator.add]


def _step(node: str, started: float, **details: Any) -> list[dict[str, Any]]:
    return [{"node": node, "ms": round((time.perf_counter() - started) * 1000, 2), **details}]


def build_graph(retriever: HybridRetriever, reasoner: Reasoner, config: PipelineConfig) -> Any:
    def router(state: RAGState) -> RAGState:
        t = time.perf_counter()
        q = state["question"]
        if config.use_router:
            decision = reasoner.route(q)
        else:
            decision = RouteDecision(
                route="single_hop", sub_questions=[q], reason="router disabled"
            )
        queries = list(dict.fromkeys([q, *decision.sub_questions]))
        return {
            "decision": decision,
            "queries": queries,
            "attempts": 0,
            "trace": _step(
                "router",
                t,
                route=decision.route,
                sub_questions=decision.sub_questions,
                reason=decision.reason,
            ),
        }

    def direct(state: RAGState) -> RAGState:
        t = time.perf_counter()
        return {"answer": Answer(text=DIRECT_REPLY), "contexts": [], "trace": _step("direct", t)}

    def retrieve(state: RAGState) -> RAGState:
        t = time.perf_counter()
        hits = retriever.search(
            state["queries"], mode=config.mode, k=config.candidates, depth=config.depth
        )
        return {
            "candidates": hits,
            "trace": _step(
                "retriever",
                t,
                mode=config.mode,
                queries=state["queries"],
                top_docs=list(dict.fromkeys(h.doc_id for h in hits))[:5],
            ),
        }

    def bridge(state: RAGState) -> RAGState:
        t = time.perf_counter()
        if not (config.use_router and state["decision"].route == "multi_hop"):
            return {"trace": _step("bridge", t, skipped=True)}
        follow_ups = reasoner.bridge_queries(state["question"], state["candidates"])
        if not follow_ups:
            return {"trace": _step("bridge", t, follow_ups=[])}
        second = retriever.search(
            follow_ups, mode=config.mode, k=config.candidates, depth=config.depth
        )
        by_id = {h.chunk.id: h for h in [*state["candidates"], *second]}
        fused = reciprocal_rank_fusion(
            [[h.chunk.id for h in state["candidates"]], [h.chunk.id for h in second]]
        )
        merged = [
            Hit(by_id[cid].chunk, score, {"rrf": round(score, 5)})
            for cid, score in list(fused.items())[: config.candidates]
        ]
        return {
            "candidates": merged,
            "queries": list(dict.fromkeys([*state["queries"], *follow_ups])),
            "trace": _step(
                "bridge",
                t,
                follow_ups=follow_ups,
                top_docs=list(dict.fromkeys(h.doc_id for h in merged))[:5],
            ),
        }

    def rerank(state: RAGState) -> RAGState:
        t = time.perf_counter()
        cands = state["candidates"]
        # Multi-part questions need room for one passage per hop.
        multi = config.use_router and state["decision"].route == "multi_hop"
        k = config.k + 2 if multi else config.k
        if config.use_mmr:
            contexts = retriever.rerank(state["question"], cands, k, lam=config.mmr_lambda)
        else:
            contexts = cands[:k]
        return {
            "contexts": contexts,
            "trace": _step("reranker", t, mmr=config.use_mmr, docs=[h.doc_id for h in contexts]),
        }

    def generate(state: RAGState) -> RAGState:
        t = time.perf_counter()
        focus = [q for q in state["queries"] if q != state["question"]]
        answer = reasoner.generate(state["question"], state["contexts"], focus)
        return {"answer": answer, "trace": _step("generator", t, citations=answer.citations)}

    def critic(state: RAGState) -> RAGState:
        """Grade the attempt, remember the best one, and on the final pass return the best
        answer, so a retry can improve the result but never make it worse."""
        t = time.perf_counter()
        if not config.use_critic:
            verdict = Critique(
                coverage=1, groundedness=1, verdict="accept", reason="critic disabled"
            )
        else:
            verdict = reasoner.critique(state["question"], state["answer"], state["contexts"])
        quality = verdict.coverage + verdict.groundedness
        best = state.get("best")
        if best is None or quality > best["quality"]:
            best = {
                "quality": quality,
                "answer": state["answer"],
                "contexts": state["contexts"],
                "attempt": state["attempts"],
            }
        update: RAGState = {
            "critique": verdict,
            "best": best,
            "trace": _step("critic", t, **verdict.model_dump()),
        }
        if not _will_retry(verdict, state["attempts"]):
            update["answer"], update["contexts"] = best["answer"], best["contexts"]
        return update

    def rewrite(state: RAGState) -> RAGState:
        t = time.perf_counter()
        query = reasoner.rewrite(state["question"], state["critique"], state["contexts"])
        return {
            "queries": list(dict.fromkeys([*state["queries"], query])),
            "attempts": state["attempts"] + 1,
            "trace": _step("rewriter", t, query=query),
        }

    def after_router(state: RAGState) -> str:
        return "direct" if state["decision"].route == "direct" else "retriever"

    def _will_retry(verdict: Critique, attempts: int) -> bool:
        return verdict.verdict == "retry" and attempts < config.max_retries

    def after_critic(state: RAGState) -> str:
        return "rewriter" if _will_retry(state["critique"], state["attempts"]) else END

    graph = StateGraph(RAGState)
    nodes: dict[str, Any] = {  # LangGraph's add_node overloads are stricter than needed
        "router": router,
        "direct": direct,
        "retriever": retrieve,
        "bridge": bridge,
        "reranker": rerank,
        "generator": generate,
        "critic": critic,
        "rewriter": rewrite,
    }
    for name, fn in nodes.items():
        graph.add_node(name, fn)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router", after_router, {"direct": "direct", "retriever": "retriever"}
    )
    graph.add_edge("direct", END)
    graph.add_edge("retriever", "bridge")
    graph.add_edge("bridge", "reranker")
    graph.add_edge("reranker", "generator")
    graph.add_edge("generator", "critic")
    graph.add_conditional_edges("critic", after_critic, {"rewriter": "rewriter", END: END})
    graph.add_edge("rewriter", "retriever")
    return graph.compile()


class AgenticRAG:
    """Convenience wrapper: ``rag.ask(question)`` returns the final graph state."""

    def __init__(
        self, retriever: HybridRetriever, reasoner: Reasoner, config: PipelineConfig | None = None
    ) -> None:
        self.config = config or PipelineConfig()
        self.graph = build_graph(retriever, reasoner, self.config)

    def ask(self, question: str) -> RAGState:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        state: RAGState = self.graph.invoke({"question": question.strip(), "trace": []})
        return state
