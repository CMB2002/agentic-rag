from __future__ import annotations

from pathlib import Path

import pytest

from agrag.corpus import Chunk, extract_entities, linearize_tables, load_corpus
from agrag.text import sentences, stem, tokenize


def test_tokenize_keeps_codes_and_splits_compounds() -> None:
    assert "pg-503" in tokenize("PG-503 errors")
    assert "pg" not in tokenize("PG-503 errors")  # codes are never split
    tokens = tokenize("per-tenant limit on inventory.reserved")
    assert {"per-tenant", "tenant", "inventory.reserved", "inventory", "reserv"} <= set(tokens)


def test_tokenize_drops_stopwords_and_stems() -> None:
    assert tokenize("What is the retry policy for the gateways?") == ["retry", "policy", "gateway"]
    assert (
        stem("deployments") == "deployment" and stem("class") == "class" and stem("sev1") == "sev1"
    )


def test_sentences_split_prose_and_lines() -> None:
    text = "First sentence. Second one here!\nTeam: Payments; Lead: Marcus Chen.\n|---|---|"
    assert sentences(text) == [
        "First sentence.",
        "Second one here!",
        "Team: Payments; Lead: Marcus Chen.",
    ]


def test_linearize_tables_keeps_headers_with_values() -> None:
    table = "| Team | Lead |\n|---|---|\n| Identity | Sofia Alvarez |\n\nAfter."
    assert linearize_tables(table) == "Team: Identity; Lead: Sofia Alvarez.\n\nAfter."


def test_load_corpus_chunks_by_heading(chunks: list[Chunk]) -> None:
    doc_ids = {c.doc_id for c in chunks}
    assert len(doc_ids) == 22
    assert "teams/team-directory" in doc_ids
    risk = [c for c in chunks if c.doc_id == "services/risk-engine"]
    assert [c.section for c in risk] == ["", "Scoring", "Degraded mode", "Service level objectives"]
    assert risk[1].text.startswith("Risk Engine — Scoring\n")
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_sections_are_packed_under_the_limit(tmp_path: Path) -> None:
    body = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(10))
    (tmp_path / "doc.md").write_text(f"# Doc\n\n## Long\n\n{body}")
    chunks = load_corpus(tmp_path, max_chars=400)
    assert len(chunks) > 3
    assert all(len(c.text.split("\n", 1)[1]) <= 400 for c in chunks)


def test_empty_corpus_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no Markdown"):
        load_corpus(tmp_path)


def test_entities_cover_services_teams_and_codes(chunks: list[Chunk]) -> None:
    entities = set(extract_entities(chunks))
    assert {"Risk Engine", "Trust & Safety", "Identity", "INV-409", "PG-503"} <= entities
    assert "Team" not in entities
