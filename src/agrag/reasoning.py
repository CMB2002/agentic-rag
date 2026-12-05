"""Decision-making for the agents: routing, multi-hop bridging, answering, critique, rewriting.

Two interchangeable backends implement the same ``Reasoner`` protocol:

* ``OfflineReasoner``: deterministic, explainable heuristics (no API key, used in tests
  and the evaluation harness so results are reproducible).
* ``LLMReasoner``: any OpenAI-compatible chat model returning JSON. Each step falls back
  to the offline heuristic if the model call or its JSON fails, and the fallback is
  recorded in the trace.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from .retrieval.engine import Hit
from .text import sentences, tokenize

Route = Literal["direct", "single_hop", "multi_hop"]
# similarity(query, texts) -> cosine score per text
Similarity = Callable[[str, Sequence[str]], Sequence[float]]

_GREETING = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|cheers|good (morning|afternoon|evening))"
    r"(\s+(there|all|team|everyone|so much|a lot))?[\s!.,?]*$",
    re.I,
)
_RELATION = re.compile(
    r"\b(who (leads|owns|manages|runs)|which team|what team|team (that|responsible)|"
    r"slack channel|which channel|pager rotation|who should i contact|on-call for)\b",
    re.I,
)
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:,\s*)?\band\b\s+(?=(?:what|which|who|how|when|where|is|are|can|does|do|should)\b)", re.I
)
_QUESTION_SPLIT = re.compile(r"(?<=[.?!])\s+(?=[A-Z])")
# Words that make a clause depend on an entity introduced elsewhere ("what is *its* SLO").
_ANAPHOR = re.compile(r"\b(its|it|their|they|that service|this service|that team|the team)\b", re.I)

# Small domain thesaurus used for query rewriting (pseudo-relevance feedback does the rest).
SYNONYMS: dict[str, list[str]] = {
    "fraud": ["risk", "score"],
    "ship": ["deploy", "deployment"],
    "release": ["deploy", "deployment"],
    "revert": ["rollback"],
    "outage": ["unavailable", "incident"],
    "login": ["auth", "token"],
    "session": ["token", "access"],
    "logs": ["log", "retention"],
    "write-up": ["postmortem"],
    "backlog": ["lag", "consumer"],
    "throttle": ["rate", "limit"],
    "text": ["sms"],
}


class RouteDecision(BaseModel):
    route: Route
    sub_questions: list[str] = Field(default_factory=list)
    reason: str = ""


class Answer(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)


class Critique(BaseModel):
    coverage: float = Field(ge=0, le=1, description="Share of question terms found in the context.")
    groundedness: float = Field(
        ge=0, le=1, description="Share of answer sentences supported by context."
    )
    verdict: Literal["accept", "retry"]
    missing_terms: list[str] = Field(default_factory=list)
    reason: str = ""


class Reasoner(Protocol):
    name: str

    def route(self, question: str) -> RouteDecision: ...

    def bridge_queries(self, question: str, contexts: Sequence[Hit]) -> list[str]: ...

    def generate(
        self, question: str, contexts: Sequence[Hit], focus: Sequence[str] = ()
    ) -> Answer: ...

    def critique(self, question: str, answer: Answer, contexts: Sequence[Hit]) -> Critique: ...

    def rewrite(self, question: str, critique: Critique, contexts: Sequence[Hit]) -> str: ...


def _terms(text: str) -> set[str]:
    return set(tokenize(text))


class OfflineReasoner:
    """Deterministic heuristics that mirror what an LLM would do at each step."""

    name = "offline"

    def __init__(
        self,
        entities: Sequence[str] = (),
        *,
        similarity: Similarity | None = None,
        coverage_threshold: float = 0.7,
        semantic_threshold: float = 0.35,
        max_sentences: int = 3,
    ) -> None:
        self.entities = sorted(set(entities), key=len, reverse=True)
        self.similarity = similarity
        self.coverage_threshold = coverage_threshold
        self.semantic_threshold = semantic_threshold
        self.max_sentences = max_sentences

    # --- routing ---------------------------------------------------------------------

    def route(self, question: str) -> RouteDecision:
        if _GREETING.match(question) or not _terms(question):
            return RouteDecision(route="direct", reason="greeting or no searchable terms")
        parts = [p.strip(" ?.") for p in _QUESTION_SPLIT.split(question.strip()) if p.strip()]
        clauses = [c.strip(" ?.,") for p in parts for c in _CLAUSE_SPLIT.split(p) if c.strip()]
        clauses = [c for c in clauses if _terms(c)]
        if len(clauses) > 1:
            return RouteDecision(
                route="multi_hop",
                sub_questions=clauses,
                reason="question has several sub-questions",
            )
        if _RELATION.search(question):
            return RouteDecision(
                route="multi_hop",
                sub_questions=[question],
                reason="relation question: the answer lives in a second document",
            )
        return RouteDecision(
            route="single_hop", sub_questions=[question], reason="single fact lookup"
        )

    # --- multi-hop -------------------------------------------------------------------

    def _entities_in(self, text: str) -> list[str]:
        """Entities mentioned in ``text``, in order of first appearance (longest match wins)."""
        lowered = text.lower()
        found: list[tuple[int, str]] = []
        taken: list[range] = []
        for entity in self.entities:  # longest first, so "Payments Gateway" beats "Payments"
            start = lowered.find(entity.lower())
            span = range(start, start + len(entity))
            if start >= 0 and not any(start in t or span.stop - 1 in t for t in taken):
                found.append((start, entity))
                taken.append(span)
        return [entity for _, entity in sorted(found)]

    def bridge_queries(self, question: str, contexts: Sequence[Hit]) -> list[str]:
        """Second hop: resolve the part of the question that depends on another document.

        1. Find the *dependent* part: a relation ("the team that owns X") or a clause with an
           anaphor ("what is *its* latency SLO"). Nothing dependent means no second hop.
        2. Find the bridge entity in first-hop passages, preferring passages that mention an
           entity from the question (the Risk Engine doc names its owning team) and skipping
           hub passages that list many entities (a directory is the destination of the hop).
        3. The follow-up query is ``<bridge entity> <dependent part>``.
        """
        clauses = [c for p in _QUESTION_SPLIT.split(question) for c in _CLAUSE_SPLIT.split(p)]
        dependent = [c.strip(" ?.,") for c in clauses if _ANAPHOR.search(c)]
        relations = [m.group(0) for m in _RELATION.finditer(question)]
        if relations:
            target = " ".join(relations)
        elif dependent:
            target = _ANAPHOR.sub(" ", dependent[-1])
        else:
            return []
        asked = self._entities_in(question)
        asked_lower = {e.lower() for e in asked}
        anchored = [h for h in contexts if any(a.lower() in h.chunk.text.lower() for a in asked)]
        bridges: list[str] = []
        for hit in (anchored or list(contexts))[:4]:
            found = self._entities_in(hit.chunk.text)
            if len(found) > 3:  # a hub such as a directory is where the hop lands, not its source
                continue
            for entity in found:
                if entity.lower() not in asked_lower and entity not in bridges:
                    bridges.append(entity)
        return [" ".join(f"{entity} {target}".split()) for entity in bridges[:2]]

    # --- answering -------------------------------------------------------------------

    def _score_sentences(self, query: str, cands: list[tuple[int, int, str, str]]) -> list[float]:
        """Lexical overlap (normalised) plus semantic similarity, minus a small rank penalty."""
        q_terms = _terms(query)
        semantic = (
            self.similarity(query, [c[2] for c in cands]) if self.similarity else [0.0] * len(cands)
        )
        scores = []
        for (rank, _, sent, _), sem in zip(cands, semantic, strict=True):
            overlap = len(q_terms & _terms(sent)) / len(q_terms) if q_terms else 0.0
            scores.append(overlap + 1.5 * float(sem) - 0.05 * rank)
        return scores

    def generate(self, question: str, contexts: Sequence[Hit], focus: Sequence[str] = ()) -> Answer:
        """Extractive answer: the best supporting sentence for the question and for each
        sub-question / multi-hop follow-up, so every hop is represented in the answer."""
        cands = [
            (rank, pos, sent, hit.doc_id)
            for rank, hit in enumerate(contexts[:5])
            for pos, sent in enumerate(sentences(hit.chunk.text.split("\n", 1)[-1]))
        ]
        if not cands:
            return Answer(text="I could not find this in the knowledge base.", citations=[])
        queries = list(dict.fromkeys([question, *focus]))
        per_query = [self._score_sentences(q, cands) for q in queries]
        if len(per_query) > 1:
            # A sentence that also matches a follow-up (e.g. the Identity row for "pager rotation"
            # once the bridge resolved the team) beats one that only matches the generic wording.
            per_query[0] = [
                q + 0.5 * max(f[i] for f in per_query[1:]) for i, q in enumerate(per_query[0])
            ]
        chosen: list[int] = []
        for scores in per_query:  # one best sentence per query; shared bests count once
            best = max(range(len(cands)), key=scores.__getitem__)
            if scores[best] > 0 and best not in chosen:
                chosen.append(best)
        overall = per_query[0]
        floor = 0.5 * overall[chosen[0]] if chosen else 0.0
        limit = max(self.max_sentences, len(queries))
        term_sets = [_terms(c[2]) for c in cands]

        def redundant(i: int) -> bool:
            """Mostly the same words as a chosen sentence from the same document
            (e.g. sibling table rows). Similar wording across documents is not redundancy."""
            return any(
                cands[i][3] == cands[j][3]
                and len(term_sets[i] & term_sets[j]) / max(1, len(term_sets[i] | term_sets[j]))
                > 0.35
                for j in chosen
            )

        for i in sorted(range(len(cands)), key=lambda i: -overall[i]):
            if len(chosen) >= limit:
                break
            if i not in chosen and overall[i] > floor and not redundant(i):
                chosen.append(i)
        if not chosen:
            return Answer(text="I could not find this in the knowledge base.", citations=[])
        picked = sorted((cands[i] for i in chosen), key=lambda c: (c[0], c[1]))
        citations = list(dict.fromkeys(c[3] for c in picked))
        text = " ".join(f"{c[2].rstrip('.')}. [{c[3]}]" for c in picked)
        return Answer(text=text, citations=citations)

    # --- self-critique ---------------------------------------------------------------

    def critique(self, question: str, answer: Answer, contexts: Sequence[Hit]) -> Critique:
        q_terms = _terms(question)
        ctx_terms = set().union(*(_terms(h.chunk.text) for h in contexts)) if contexts else set()
        coverage = len(q_terms & ctx_terms) / len(q_terms) if q_terms else 1.0
        answer_sents = [re.sub(r"\[[^\]]+\]", "", s) for s in sentences(answer.text)]
        supported = sum(
            1 for s in answer_sents if (st := _terms(s)) and len(st & ctx_terms) / len(st) >= 0.6
        )
        groundedness = supported / len(answer_sents) if answer_sents else 0.0
        missing = sorted(q_terms - ctx_terms)
        # Paraphrased questions share few words with the docs, so a confident semantic
        # match also counts as coverage.
        semantic = (
            float(max(self.similarity(question, [h.chunk.text for h in contexts]), default=0.0))
            if self.similarity and contexts
            else 0.0
        )
        covered = coverage >= self.coverage_threshold or semantic >= self.semantic_threshold
        retry = not answer.citations or not covered
        coverage = max(coverage, semantic)
        reason = (
            "no supporting context"
            if not answer.citations
            else f"context misses {', '.join(missing)}"
            if retry
            else "answer is grounded and covers the question"
        )
        return Critique(
            coverage=round(coverage, 3),
            groundedness=round(groundedness, 3),
            verdict="retry" if retry else "accept",
            missing_terms=missing,
            reason=reason,
        )

    def rewrite(self, question: str, critique: Critique, contexts: Sequence[Hit]) -> str:
        """Expand with synonyms for missing terms plus pseudo-relevance-feedback terms."""
        expansion: list[str] = []
        for word in re.findall(r"[a-z-]+", question.lower()):
            expansion += SYNONYMS.get(word, [])
        q_terms = _terms(question)
        feedback = Counter(
            t for h in contexts[:2] for t in tokenize(h.chunk.text) if t not in q_terms
        )
        expansion += [t for t, _ in feedback.most_common(4)]
        return f"{question} {' '.join(dict.fromkeys(expansion))}".strip()


# --- LLM backend --------------------------------------------------------------------------


class ChatClient:
    """Minimal OpenAI-compatible chat-completions client (JSON mode)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    def json(self, system: str, user: str) -> dict:
        response = self._http.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        return json.loads(response.json()["choices"][0]["message"]["content"])


def _context_block(contexts: Sequence[Hit]) -> str:
    return "\n\n".join(f"[{h.doc_id}]\n{h.chunk.text}" for h in contexts[:6])


class LLMReasoner:
    """LLM-backed reasoning with per-step fallback to the offline heuristics."""

    name = "llm"

    def __init__(self, client: ChatClient, fallback: OfflineReasoner) -> None:
        self.client = client
        self.fallback = fallback
        self.fallbacks: list[str] = []

    def _ask(self, step: str, model: type[BaseModel], system: str, user: str) -> BaseModel | None:
        try:
            return model.model_validate(self.client.json(system, user))
        except (httpx.HTTPError, ValueError, KeyError, ValidationError) as exc:
            self.fallbacks.append(f"{step}: {type(exc).__name__}")
            return None

    def route(self, question: str) -> RouteDecision:
        result = self._ask(
            "route",
            RouteDecision,
            "Classify the question for a retrieval system. Reply as JSON with keys "
            '"route" ("direct" for chit-chat, "single_hop" for one fact, "multi_hop" when the '
            'answer needs facts from several documents), "sub_questions" (list of strings) '
            'and "reason".',
            question,
        )
        return result if isinstance(result, RouteDecision) else self.fallback.route(question)

    def bridge_queries(self, question: str, contexts: Sequence[Hit]) -> list[str]:
        class _Bridge(BaseModel):
            queries: list[str]

        result = self._ask(
            "bridge",
            _Bridge,
            "You are doing multi-hop retrieval. Given the question and first-hop passages, reply "
            'as JSON {"queries": [...]} with at most two follow-up search queries for the '
            "missing facts.",
            f"Question: {question}\n\nPassages:\n{_context_block(contexts)}",
        )
        return (
            result.queries[:2]
            if isinstance(result, _Bridge)
            else self.fallback.bridge_queries(question, contexts)
        )

    def generate(self, question: str, contexts: Sequence[Hit], focus: Sequence[str] = ()) -> Answer:
        result = self._ask(
            "generate",
            Answer,
            "Answer only from the passages. Cite sources inline as [doc_id]. If the passages do "
            "not contain the answer, say so. Reply as JSON "
            '{"text": ..., "citations": [doc_id, ...]}.',
            f"Question: {question}\n\nPassages:\n{_context_block(contexts)}",
        )
        return (
            result
            if isinstance(result, Answer)
            else self.fallback.generate(question, contexts, focus)
        )

    def critique(self, question: str, answer: Answer, contexts: Sequence[Hit]) -> Critique:
        result = self._ask(
            "critique",
            Critique,
            "Grade the answer. Reply as JSON with coverage (0-1, does the context cover the "
            "question), groundedness (0-1, is every claim supported), verdict ('accept' or "
            "'retry'), missing_terms (list) and reason.",
            f"Question: {question}\n\nAnswer: {answer.text}\n\n"
            f"Passages:\n{_context_block(contexts)}",
        )
        return (
            result
            if isinstance(result, Critique)
            else self.fallback.critique(question, answer, contexts)
        )

    def rewrite(self, question: str, critique: Critique, contexts: Sequence[Hit]) -> str:
        class _Rewrite(BaseModel):
            query: str

        result = self._ask(
            "rewrite",
            _Rewrite,
            "Rewrite the search query to find the missing information. "
            'Reply as JSON {"query": ...}.',
            f"Question: {question}\nMissing: {', '.join(critique.missing_terms)}\n"
            f"Reason: {critique.reason}",
        )
        return (
            result.query
            if isinstance(result, _Rewrite)
            else self.fallback.rewrite(question, critique, contexts)
        )
