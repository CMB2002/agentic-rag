"""Web console API (TestClient runs the app lifespan; components use the fast hashing embedder)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from starlette.testclient import TestClient

from agrag.config import Settings
from agrag.reasoning import OfflineReasoner
from agrag.retrieval.engine import HybridRetriever
from agrag.ui import create_app

from .conftest import EVAL_FILE, REPO


@pytest.fixture
def ui(retriever: HybridRetriever, reasoner: OfflineReasoner) -> Iterator[TestClient]:
    settings = Settings(corpus_dir=REPO / "data/corpus", eval_file=EVAL_FILE)
    with TestClient(create_app(settings, components=(retriever, reasoner))) as client:
        yield client


def test_serves_page_and_assets(ui: TestClient) -> None:
    assert "<title>Agentic RAG Console</title>" in ui.get("/").text
    assert "renderFlow" in ui.get("/static/app.js").text
    assert "--primary" in ui.get("/static/app.css").text


def test_meta(ui: TestClient) -> None:
    meta = ui.get("/api/meta").json()
    assert meta["embedder"] == "hashing" and meta["reasoner"] == "offline"
    assert len(meta["docs"]) == 22 and meta["chunks"] == 74
    assert len(meta["examples"]) == 8 and len(meta["pipelines"]) == 6


def test_ask_returns_trace_contexts_and_cited_answer(ui: TestClient) -> None:
    r = ui.post(
        "/api/ask", json={"question": "Who leads the team that owns the Risk Engine?"}
    ).json()
    assert r["route"] == "multi_hop" and "Priya Raman" in r["answer"]
    nodes = [s["node"] for s in r["trace"]]
    assert nodes[:3] == ["router", "retriever", "bridge"] and nodes[-1] == "critic"
    assert {"services/risk-engine", "teams/team-directory"} <= {c["doc_id"] for c in r["contexts"]}
    assert set(r["citations"]) <= {c["doc_id"] for c in r["contexts"]}
    assert r["config"] == {"mode": "hybrid", "mmr": True, "router": True, "critic": True}


def test_ask_honours_pipeline_toggles(ui: TestClient) -> None:
    r = ui.post(
        "/api/ask",
        json={
            "question": "Who leads the team that owns the Risk Engine?",
            "mode": "bm25",
            "mmr": False,
            "router": False,
            "critic": False,
        },
    ).json()
    assert r["route"] == "single_hop" and r["pipeline"] == "custom"
    assert r["config"] == {"mode": "bm25", "mmr": False, "router": False, "critic": False}
    assert len(r["contexts"]) == 5


def test_direct_route(ui: TestClient) -> None:
    r = ui.post("/api/ask", json={"question": "hello"}).json()
    assert r["route"] == "direct" and r["contexts"] == []


def test_compare_runs_every_pipeline(ui: TestClient) -> None:
    results = ui.post("/api/compare", json={"question": "What does PG-409 mean?"}).json()["results"]
    assert [r["pipeline"] for r in results] == [
        "bm25",
        "dense",
        "hybrid",
        "hybrid+mmr",
        "hybrid+mmr+router",
        "agentic (full)",
    ]
    assert all("duplicate" in r["answer"] for r in results)


def test_docs_endpoint(ui: TestClient) -> None:
    d = ui.get("/api/docs/teams/team-directory").json()
    assert d["title"] == "Team Directory" and "Priya Raman" in d["sections"][0]["text"]
    assert ui.get("/api/docs/../../etc/passwd").status_code == 404
    assert ui.get("/api/docs/nope").status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "   "},
        {"question": "x" * 501},
        {"question": "q", "mode": "magic"},
        {"question": "q", "mmr": "yes"},
        ["not", "an", "object"],
    ],
)
def test_bad_requests(ui: TestClient, body: object) -> None:
    response = ui.post("/api/ask", json=body)
    assert response.status_code == 400 and "error" in response.json()


def test_invalid_json(ui: TestClient) -> None:
    response = ui.post("/api/ask", content=b"{nope", headers={"content-type": "application/json"})
    assert response.status_code == 400


def test_eval_endpoint_is_cached(ui: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import agrag.ui as ui_module

    calls = []
    real = ui_module.evaluate

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(ui_module, "evaluate", counting)
    first = ui.post("/api/eval").json()
    second = ui.post("/api/eval").json()
    assert first == second and len(calls) == 1
    assert first["questions"] == 40 and len(first["rows"]) == 6
    assert {"recall@5", "ndcg@5", "answer_acc"} <= set(first["metrics"])
