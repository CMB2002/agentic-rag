"""Evaluation harness: retrieval metrics and answer accuracy across pipeline ablations."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .graph import AgenticRAG, PipelineConfig
from .reasoning import Reasoner
from .retrieval.engine import HybridRetriever

# The ablation ladder: each row adds one component to the one above it.
PIPELINES: tuple[PipelineConfig, ...] = (
    PipelineConfig("bm25", mode="bm25", use_mmr=False, use_router=False, use_critic=False),
    PipelineConfig("dense", mode="dense", use_mmr=False, use_router=False, use_critic=False),
    PipelineConfig("hybrid", mode="hybrid", use_mmr=False, use_router=False, use_critic=False),
    PipelineConfig("hybrid+mmr", mode="hybrid", use_mmr=True, use_router=False, use_critic=False),
    PipelineConfig(
        "hybrid+mmr+router", mode="hybrid", use_mmr=True, use_router=True, use_critic=False
    ),
    PipelineConfig("agentic (full)", mode="hybrid", use_mmr=True, use_router=True, use_critic=True),
)


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    kind: str
    question: str
    relevant: frozenset[str]
    facts: tuple[str, ...]


def load_questions(path: Path) -> list[EvalQuestion]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out.append(
                EvalQuestion(
                    row["id"],
                    row["kind"],
                    row["question"],
                    frozenset(row["relevant"]),
                    tuple(row["facts"]),
                )
            )
    return out


# --- metrics (document level; chunks are de-duplicated to their documents) ----------------


def recall_at_k(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def full_recall_at_k(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    """1.0 only if every relevant document is in the top k (what multi-hop answers need)."""
    return float(relevant <= set(ranked[:k]))


def mrr(ranked: Sequence[str], relevant: frozenset[str]) -> float:
    return next((1.0 / i for i, d in enumerate(ranked, start=1) if d in relevant), 0.0)


def ndcg_at_k(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def answer_correct(answer: str, facts: Sequence[str]) -> float:
    lowered = answer.lower()
    return float(all(f.lower() in lowered for f in facts))


@dataclass
class PipelineScore:
    name: str
    n: int = 0
    totals: dict[str, float] = field(default_factory=dict)
    by_kind: dict[str, dict[str, float]] = field(default_factory=dict)
    kind_counts: dict[str, int] = field(default_factory=dict)
    retries: int = 0

    def add(self, kind: str, metrics: dict[str, float]) -> None:
        self.n += 1
        self.kind_counts[kind] = self.kind_counts.get(kind, 0) + 1
        bucket = self.by_kind.setdefault(kind, {})
        for key, value in metrics.items():
            self.totals[key] = self.totals.get(key, 0.0) + value
            bucket[key] = bucket.get(key, 0.0) + value

    def mean(self, key: str, kind: str | None = None) -> float:
        if kind is None:
            return self.totals.get(key, 0.0) / self.n if self.n else 0.0
        count = self.kind_counts.get(kind, 0)
        return self.by_kind.get(kind, {}).get(key, 0.0) / count if count else 0.0


METRICS = ("recall@5", "full_recall@5", "mrr", "ndcg@5", "answer_acc")


def evaluate(
    retriever: HybridRetriever,
    reasoner: Reasoner,
    questions: Sequence[EvalQuestion],
    pipelines: Sequence[PipelineConfig] = PIPELINES,
) -> list[PipelineScore]:
    scores = []
    for config in pipelines:
        rag = AgenticRAG(retriever, reasoner, config)
        score = PipelineScore(config.name)
        for q in questions:
            state = rag.ask(q.question)
            docs = list(dict.fromkeys(h.doc_id for h in state.get("contexts", [])))
            score.retries += state.get("attempts", 0)
            score.add(
                q.kind,
                {
                    "recall@5": recall_at_k(docs, q.relevant, 5),
                    "full_recall@5": full_recall_at_k(docs, q.relevant, 5),
                    "mrr": mrr(docs, q.relevant),
                    "ndcg@5": ndcg_at_k(docs, q.relevant, 5),
                    "answer_acc": answer_correct(state["answer"].text, q.facts),
                },
            )
        scores.append(score)
    return scores


def format_report(scores: Sequence[PipelineScore], *, embedder: str, reasoner: str) -> str:
    baseline = scores[0]
    lines = [
        f"Embedder: `{embedder}` · Reasoner: `{reasoner}` · Questions: {baseline.n}",
        "",
        "| Pipeline | " + " | ".join(METRICS) + " | retries |",
        "|---|" + "---|" * (len(METRICS) + 1),
    ]
    for s in scores:
        lines.append(
            f"| {s.name} | " + " | ".join(f"{s.mean(m):.3f}" for m in METRICS) + f" | {s.retries} |"
        )
    kinds = sorted(baseline.kind_counts)
    lines += [
        "",
        "**By question type** (answer accuracy / full recall@5)",
        "",
        "| Pipeline | " + " | ".join(f"{k} ({baseline.kind_counts[k]})" for k in kinds) + " |",
        "|---|" + "---|" * len(kinds),
    ]
    for s in scores:
        cells = [f"{s.mean('answer_acc', k):.2f} / {s.mean('full_recall@5', k):.2f}" for k in kinds]
        lines.append(f"| {s.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def relative_gain(scores: Sequence[PipelineScore], metric: str, base: str, best: str) -> float:
    by_name = {s.name: s for s in scores}
    b, t = by_name[base].mean(metric), by_name[best].mean(metric)
    return (t - b) / b if b else math.inf
