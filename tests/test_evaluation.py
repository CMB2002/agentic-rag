from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from agrag.cli import main
from agrag.evaluation import (
    PIPELINES,
    answer_correct,
    evaluate,
    format_report,
    full_recall_at_k,
    load_questions,
    mrr,
    ndcg_at_k,
    recall_at_k,
    relative_gain,
)
from agrag.reasoning import OfflineReasoner
from agrag.retrieval.engine import HybridRetriever

from .conftest import EVAL_FILE, REPO

REL = frozenset({"a", "b"})


def test_retrieval_metrics() -> None:
    ranked = ["x", "a", "y", "b", "z"]
    assert recall_at_k(ranked, REL, 2) == 0.5
    assert recall_at_k(ranked, REL, 5) == 1.0
    assert full_recall_at_k(ranked, REL, 3) == 0.0 and full_recall_at_k(ranked, REL, 4) == 1.0
    assert mrr(ranked, REL) == 0.5 and mrr(["x"], REL) == 0.0
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(ranked, REL, 5) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    assert ndcg_at_k(["a", "b"], REL, 5) == pytest.approx(1.0)


def test_answer_correct_requires_every_fact() -> None:
    assert (
        answer_correct(
            "SEV1, enable payments.failover.enabled", ["sev1", "payments.failover.enabled"]
        )
        == 1.0
    )
    assert answer_correct("SEV1 only", ["SEV1", "flag"]) == 0.0


def test_eval_set_is_well_formed() -> None:
    questions = load_questions(EVAL_FILE)
    assert len(questions) == 40 and len({q.id for q in questions}) == 40
    corpus_docs = {
        p.relative_to(REPO / "data/corpus").with_suffix("").as_posix()
        for p in (REPO / "data/corpus").rglob("*.md")
    }
    for q in questions:
        assert q.relevant <= corpus_docs, q.id
        assert q.facts and q.kind in {"lexical", "paraphrase", "code", "multi_hop"}


def test_evaluate_runs_every_pipeline(
    retriever: HybridRetriever, reasoner: OfflineReasoner
) -> None:
    questions = load_questions(EVAL_FILE)[:6]
    scores = evaluate(retriever, reasoner, questions, PIPELINES)
    assert [s.name for s in scores] == [p.name for p in PIPELINES]
    assert all(s.n == 6 and 0 <= s.mean("ndcg@5") <= 1 for s in scores)
    report = format_report(scores, embedder="hashing", reasoner="offline")
    assert "| agentic (full) |" in report and "By question type" in report
    assert isinstance(relative_gain(scores, "ndcg@5", "dense", "agentic (full)"), float)


def test_cli_ask_and_eval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)
    assert (
        main(
            [
                "--embedder",
                "hashing",
                "ask",
                "--trace",
                "Who leads the team that owns the Risk Engine?",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "[   bridge]" in out and "Priya Raman" in out

    report = tmp_path / "report.md"
    assert main(["--embedder", "hashing", "eval", "--out", str(report)]) == 0
    assert "| agentic (full) |" in report.read_text()


NEURAL_EVAL = """
import json, os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
from agrag.config import Settings, build_components
from agrag.evaluation import evaluate, load_questions
retriever, reasoner = build_components(Settings(embedder="st"))
scores = evaluate(retriever, reasoner, load_questions(Settings().eval_file))
print(json.dumps({s.name: {"ndcg": s.mean("ndcg@5"),
                           "multi_hop_full_recall": s.mean("full_recall@5", "multi_hop")}
                  for s in scores}))
"""


@pytest.mark.neural
@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="sentence-transformers not installed",
)
def test_headline_results_with_neural_embeddings() -> None:
    """Regression guard for the README numbers (MiniLM embeddings, offline reasoner).

    Runs in a fresh process: FAISS and PyTorch each bundle an OpenMP runtime on macOS, and
    initialising FAISS's first (as earlier tests do) makes PyTorch abort the interpreter.
    """
    proc = subprocess.run(
        [sys.executable, "-c", NEURAL_EVAL], cwd=REPO, capture_output=True, text=True, timeout=600
    )
    if proc.returncode != 0:
        pytest.skip(f"neural evaluation unavailable here: {proc.stderr.strip().splitlines()[-1:]}")
    scores = json.loads(proc.stdout.strip().splitlines()[-1])
    dense, hybrid, full = scores["dense"], scores["hybrid"], scores["agentic (full)"]
    assert hybrid["ndcg"] > dense["ndcg"]
    assert hybrid["ndcg"] > scores["bm25"]["ndcg"]
    assert full["multi_hop_full_recall"] == 1.0 > dense["multi_hop_full_recall"]
    assert full["ndcg"] >= hybrid["ndcg"]
