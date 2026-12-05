"""Load a Markdown knowledge base into heading-aware chunks and extract entities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"\b[A-Z]{2,4}-\d{3}\b")
_TABLE_KEY = re.compile(r"^[^:;\n]+: ([^;\n]+);", re.M)


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str


def _split_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    title, current = "", ""
    buf: list[str] = []
    sections: list[tuple[str, str]] = []
    for line in markdown.splitlines():
        match = _HEADING.match(line)
        if match:
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            buf = []
            if len(match.group(1)) == 1 and not title:
                title = match.group(2)
                current = ""
            else:
                current = match.group(2)
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    return title, sections


def linearize_tables(body: str) -> str:
    """Turn each Markdown table row into one ``Header: value; Header: value.`` sentence.

    A bare row such as ``| Identity | Sofia Alvarez | ... |`` is meaningless out of context;
    a linearised row keeps the column names next to its values for retrieval and answering.
    """
    lines, out, header = body.splitlines(), [], None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if header is None:
                header = cells
                continue
            out.append(
                "; ".join(f"{h}: {v}" for h, v in zip(header, cells, strict=False) if v) + "."
            )
        else:
            header = None
            out.append(line)
    return "\n".join(out)


def _pack(body: str, max_chars: int) -> list[str]:
    pieces, current = [], ""
    for para in (p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()):
        if current and len(current) + len(para) + 2 > max_chars:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}".strip()
    if current:
        pieces.append(current)
    return pieces


def load_corpus(root: Path, *, max_chars: int = 700) -> list[Chunk]:
    """Read every ``*.md`` under ``root``; the doc id is its path without the suffix."""
    root = Path(root)
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*.md")):
        doc_id = path.relative_to(root).with_suffix("").as_posix()
        title, sections = _split_sections(path.read_text(encoding="utf-8"))
        title = title or path.stem.replace("-", " ").title()
        for section, body in sections:
            for piece in _pack(linearize_tables(body), max_chars):
                heading = f"{title} — {section}" if section else title
                chunks.append(
                    Chunk(
                        id=f"{doc_id}#{len(chunks)}",
                        doc_id=doc_id,
                        title=title,
                        section=section,
                        text=f"{heading}\n{piece}",
                    )
                )
    if not chunks:
        raise ValueError(f"no Markdown documents found under {root}")
    return chunks


def extract_entities(chunks: list[Chunk]) -> list[str]:
    """Named things worth following across documents: bold terms, table keys, error codes."""
    found: dict[str, None] = {}
    for chunk in chunks:
        for term in _BOLD.findall(chunk.text):
            found.setdefault(term.strip(), None)
        for code in _CODE.findall(chunk.text):
            found.setdefault(code, None)
        for key in _TABLE_KEY.findall(chunk.text):
            found.setdefault(key.strip(), None)
    return list(found)
