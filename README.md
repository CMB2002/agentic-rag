# Agentic RAG with Multi-Step Reasoning

> A **LangGraph** multi-agent retrieval-augmented generation pipeline. A router, a hybrid retriever (BM25 + dense embeddings), a multi-hop bridge agent, an MMR re-ranker, a grounded generator and a self-critique loop work together. It ships with an **evaluation harness** that measures what each component actually contributes.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-6d8cff)
![Retrieval](https://img.shields.io/badge/retrieval-BM25%20%2B%20FAISS-orange)
![Tests](https://img.shields.io/badge/tests-72%20passing-brightgreen)
![Types](https://img.shields.io/badge/mypy-clean-informational)

```text
$ agrag ask --trace "Who leads the team that owns the Risk Engine?"
  [   router]   multi_hop: "relation question: the answer lives in a second document"
  [retriever]   hybrid BM25 + dense → services/risk-engine, teams/team-directory, ...
  [   bridge]   follow-up: "Trust & Safety Who leads team that"
  [ reranker]   MMR → 7 diverse passages
  [generator]   citations: services/risk-engine, teams/team-directory
  [   critic]   coverage 0.8 · groundedness 1.0 → accept

It is owned by the **Trust & Safety** team. [services/risk-engine]
Team: Trust & Safety; Lead: Priya Raman; Slack channel: #trust-safety; ... [teams/team-directory]
```

**No API key is required.** Reasoning runs on a deterministic offline backend by default. Point it at any OpenAI-compatible model with three environment variables if you want LLM reasoning.

---

## Contents

1. [Architecture](#architecture)
2. [Results](#results)
3. [Quick start](#quick-start)
4. [How each agent works](#how-each-agent-works)
5. [Reasoning backends](#reasoning-backends)
6. [Evaluation methodology](#evaluation-methodology)
7. [Testing](#testing)
8. [Project layout](#project-layout)
9. [Design notes & limitations](#design-notes--limitations)

---

## Architecture

```mermaid
flowchart LR
    S([question]) --> R[Router]
    R -- chit-chat --> D[Direct reply] --> E([answer])
    R -- single / multi-hop --> RT[Retriever<br/>BM25 + dense → RRF]
    RT --> B[Bridge<br/>multi-hop follow-up]
    B --> RR[Re-ranker<br/>MMR]
    RR --> G[Generator<br/>grounded + citations]
    G --> C{Critic<br/>coverage · groundedness}
    C -- accept / budget spent --> E
    C -- retry --> W[Rewriter<br/>synonyms + PRF] --> RT
```

| Agent | Role |
|---|---|
| **Router** | Classifies the question as direct, single-hop or multi-hop, and splits compound questions into sub-questions |
| **Retriever** | Runs BM25 (implemented from scratch) and FAISS dense search for every query, then fuses all ranked lists with **Reciprocal Rank Fusion** |
| **Bridge** | For questions that depend on a second document ("the team that owns X", "what is *its* SLO"), finds the bridge entity in the first-hop passages and retrieves again |
| **Re-ranker** | **Maximal Marginal Relevance** keeps passages relevant and drops near-duplicates, so every hop gets a slot |
| **Generator** | Answers with inline `[doc_id]` citations, with one supporting sentence per sub-question |
| **Critic** | Scores coverage (lexical + semantic) and groundedness, then accepts or asks for a rewrite. The loop is bounded, and the **best attempt is kept**, so a retry can never make the answer worse |
| **Rewriter** | Expands the query with domain synonyms plus pseudo-relevance-feedback terms |

Every node writes to a `trace` (node, latency, decisions), so each answer can be explained step by step.

---

## Results

Run with `agrag eval`. The set has 40 labelled questions over a 22-document engineering wiki, using MiniLM embeddings and the offline reasoner. Each row adds one component to the row above it (an ablation):

| Pipeline | recall@5 | full recall@5 | MRR | nDCG@5 | answer acc. |
|---|---|---|---|---|---|
| BM25 only | 0.975 | 0.950 | 0.896 | 0.906 | **0.850** |
| Dense only (classic RAG) | 0.938 | 0.900 | 0.900 | 0.897 | **0.850** |
| Hybrid (BM25 + dense, RRF) | 0.963 | 0.950 | 0.925 | 0.930 | 0.825 |
| + MMR re-ranking | 0.975 | 0.950 | 0.922 | 0.929 | 0.825 |
| + Router & multi-hop bridge | **0.988** | **0.975** | **0.934** | **0.944** | **0.850** |
| + Critic loop (full agentic) | **0.988** | **0.975** | **0.934** | **0.944** | **0.850** |

**Multi-hop questions** (answers spread over two documents), full recall@5 = both documents retrieved:

| | Dense only | Hybrid | Hybrid + MMR | Full agentic |
|---|---|---|---|---|
| Both docs retrieved (full recall@5) | 0.78 | 0.89 | 0.89 | **1.00** |
| Answer correct | 0.56 | 0.56 | 0.56 | **0.67** |

**What the numbers say:**
- **Hybrid beats either retriever alone** on ranking quality: nDCG +3.7% over dense, +2.6% over BM25. BM25 wins on exact identifiers (`PG-503`, `INV-409`); dense wins on paraphrases. RRF gets both.
- **The router and bridge make multi-hop questions work.** Every multi-hop question gets both of its documents into the top results (0.78 → 1.00, a **+28% relative** gain over dense-only RAG).
- **The full pipeline vs dense-only RAG:** nDCG +5%, full recall +8%, and multi-hop answers 0.56 → 0.67. Overall answer accuracy is a tie (0.850).
- **Answer accuracy is limited by the offline generator, not by retrieval.** In every remaining miss, the right passage *was* retrieved, but the extractive generator picked a neighbouring sentence. This is the step an LLM backend improves. Hybrid without the router scores slightly lower on answers (0.825) than either single retriever. Its passages are better ranked, but the extractive generator is sensitive to which neighbouring sentences come along.
- **The critic barely triggers here** (4 retries in 40 questions), because retrieval is already strong on this corpus. Its value is as a safety net. Thanks to best-attempt tracking it never lowers a score.

> These are measured numbers on a small, clean corpus where single-retriever baselines are already strong, so relative gains are modest. Reproduce them with `make eval`; a regression test guards the key claims.

---

## Quick start

```bash
make install      # venv + deps (incl. sentence-transformers for MiniLM embeddings)
make ui           # web console → http://localhost:8095
make eval         # ablation table → eval/results.md
make ask Q="Which pager rotation covers the team that owns the Auth Service?"
make check        # ruff + mypy + 72 tests
```

Without PyTorch, use the dependency-free hashing embedder:

```bash
agrag --embedder hashing ask --trace "What does PG-409 mean?"
```

---

## Web console

```bash
make ui           # http://localhost:8095 (loads the embedding model, then serves)
```

| Tab | What it shows |
|---|---|
| **Ask** | Type a question or click an example. The **agent graph** lights up the nodes each question passes through; the **trace** shows every decision (route, sub-questions, follow-up queries, critic scores); **citations** are clickable and jump to the source passage. Toggles for BM25 / Dense / Hybrid, MMR, router and critic let you switch components off live and watch the answer change. |
| **Compare pipelines** | One question through all six pipelines side by side: route, top documents (green = also found by the full pipeline), answer and latency. |
| **Evaluation** | Runs the full 40-question ablation in the browser (about 10 s) with metric bars and a per-question-type breakdown. The result is cached. |
| **Knowledge base** | Browse the 22 source documents. |

The console calls the same `AgenticRAG` graph as the CLI and evaluation harness, so what you see is exactly what gets measured. It binds to `127.0.0.1` with no authentication; it is a local developer tool.

---

## How each agent works

<details>
<summary><b>Hybrid retrieval</b>: BM25 + dense, fused with RRF</summary>

- **BM25** (`retrieval/bm25.py`): Okapi BM25 (k1 = 1.5, b = 0.75) over an inverted index, with smoothed IDF. It is tested against the reference formula.
- **Tokenizer:** keeps identifiers with digits (`pg-503`) whole, and splits other compounds (`per-tenant` → `per-tenant`, `tenant`).
- **Dense:** FAISS `IndexFlatIP` over L2-normalised MiniLM embeddings (cosine similarity).
- **RRF:** `score(d) = Σ 1 / (60 + rank)` across all ranked lists. It uses ranks only, so BM25 scores and cosine similarities never need calibrating. Multi-query retrieval (sub-questions, follow-ups, rewrites) uses the same fusion.
</details>

<details>
<summary><b>Multi-hop bridge</b></summary>

1. Find the dependent part of the question: a relation ("the team that owns…") or a clause with an anaphor ("what is *its* latency SLO").
2. Find the bridge entity in first-hop passages, preferring passages that mention the question's own entity (the Risk Engine doc names its owning team).
3. Retrieve `"<entity> <dependent part>"` and fuse it with the first hop using RRF.

Entities (services, teams, error codes) are extracted from the corpus automatically: bold terms, error-code patterns, and table keys.
</details>

<details>
<summary><b>MMR re-ranking</b></summary>

Greedily picks `argmax λ·rel(d) − (1−λ)·max sim(d, selected)` with λ = 0.7. Relevance is the normalised fused score; redundancy is the embedding cosine. Multi-hop questions get k + 2 slots so every hop is represented.
</details>

<details>
<summary><b>Chunking</b></summary>

Documents are chunked by heading, and every chunk is prefixed with `Title — Section` for context. Markdown tables are **linearised** into self-describing rows (`Team: Identity; Lead: Sofia Alvarez; Pager rotation: identity-primary.`). A bare `| Identity | Sofia Alvarez |` row is useless out of context.
</details>

---

## Reasoning backends

| Backend | When | How |
|---|---|---|
| `offline` (default) | Tests, evaluation, no API key | Deterministic heuristics: rule-based routing, entity bridging, extractive answers scored by word overlap + embedding similarity, coverage/groundedness critique, synonym + PRF rewriting |
| `llm` | Better answers | Any OpenAI-compatible chat model in JSON mode. **Each step falls back to the offline heuristic** if the call fails or returns invalid JSON, and the fallback is recorded |

```bash
export AGRAG_REASONER=llm
export AGRAG_LLM_BASE_URL=https://your-openai-compatible-endpoint/v1
export AGRAG_LLM_API_KEY=...            # never committed; read from the environment
export AGRAG_LLM_MODEL=gpt-4o-mini
agrag ask "Checkout is slow. Which dependency should I check first, and what is its latency SLO?"
```

The LLM path is tested against a mocked HTTP endpoint (request shape, JSON parsing, auth header, and fallback on HTTP 500, invalid JSON and schema violations). It has not been run against a live model here.

---

## Evaluation methodology

- **Corpus:** `data/corpus/`, a fictional platform-engineering wiki (services, runbooks, policies, architecture, team directory). 22 documents, 74 chunks.
- **Questions:** `data/eval/questions.jsonl`, 40 questions, each labelled with its relevant documents and the facts a correct answer must contain:
  - 9 **lexical** (wording matches the docs)
  - 19 **paraphrase** (wording deliberately avoids the docs' terms, e.g. "push code during Thanksgiving week" → change freeze)
  - 3 **error-code** lookups
  - 9 **multi-hop** (need two documents)
- **Metrics:** computed at document level (chunks de-duplicated to documents):
  - **recall@5**
  - **full recall@5** (all relevant documents present, which is what multi-hop answers need)
  - **MRR**
  - **nDCG@5**
  - **answer accuracy** (all required facts appear in the answer)

---

## Testing

```bash
make check               # ruff, ruff format --check, mypy, pytest
pytest -m "not neural"   # skip the neural regression test (no PyTorch needed)
```

| Suite | Covers |
|---|---|
| `test_text_and_corpus.py` | Tokenizer (codes vs compounds), sentence splitting, table linearisation, heading chunking, entity extraction |
| `test_retrieval.py` | BM25 against the reference formula, IDF and saturation, RRF maths, MMR diversity, embedding cache, every retrieval mode, multi-query fusion |
| `test_reasoning.py` | Routing (direct/single/multi), sub-question splitting, bridge entity selection and anaphora, cited generation, critique, rewriting, LLM backend with mocked HTTP and per-step fallback |
| `test_graph.py` | Graph topology, each path through it, bounded retry loop with best-attempt retention, rewrite feedback, disabled-component baselines |
| `test_evaluation.py` | Metric maths, eval-set integrity, harness and report, CLI `ask`/`eval`, plus a **neural regression test** guarding the headline results |
| `test_ui.py` | Console pages and assets, `ask` with trace/contexts/citations, pipeline toggles, direct route, compare, document endpoint (incl. traversal attempt), input validation, cached evaluation |

> **macOS note:** FAISS and PyTorch each bundle an OpenMP runtime. If FAISS initialises its copy first, PyTorch aborts the process. The neural test therefore runs in its own process, mirroring the CLI, which always loads the model first.

---

## Project layout

```text
agentic-rag/
├── src/agrag/
│   ├── graph.py           LangGraph StateGraph: agents, edges, retry loop, trace
│   ├── reasoning.py       Reasoner protocol · OfflineReasoner · LLMReasoner (+ fallback)
│   ├── retrieval/
│   │   ├── bm25.py        Okapi BM25 from scratch
│   │   ├── embeddings.py  MiniLM / hashing embedders · cached semantic scorer
│   │   ├── fusion.py      Reciprocal Rank Fusion · MMR
│   │   └── engine.py      HybridRetriever (BM25 + FAISS, multi-query, rerank)
│   ├── corpus.py          heading chunking · table linearisation · entity extraction
│   ├── evaluation.py      metrics, ablation ladder, report
│   ├── config.py          AGRAG_* settings and component factory
│   ├── ui.py, ui_static/  web console (Starlette + vanilla JS, no build step)
│   └── cli.py             `agrag ask` / `agrag eval` / `agrag ui`
├── data/corpus/           knowledge base (22 Markdown docs)
├── data/eval/             labelled questions
├── eval/results.md        latest evaluation report
└── tests/                 72 tests
```

---

## Design notes & limitations

- **Why an offline reasoner?** It makes the pipeline runnable, testable and reproducible without API keys, and it isolates retrieval quality from LLM variance in the evaluation. The `Reasoner` protocol makes swapping in an LLM a configuration change.
- **The extractive generator is the bottleneck.** Retrieval reaches 0.988 recall@5, but answers top out at 0.85 because sentence selection is heuristic. An LLM generator is the natural next step.
- **Small corpus:** 22 documents makes the baselines strong. Gains from hybrid search and MMR grow with larger, noisier corpora.
- **The thesaurus in the rewriter is hand-written** for this domain; pseudo-relevance feedback handles the general case.
- **Possible next steps:** a cross-encoder re-ranker, LLM-as-judge answer grading, and persisting the FAISS index for large corpora.

Licensed under MIT.
