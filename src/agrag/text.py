"""Shared text utilities: tokenisation, light stemming, sentence splitting."""

from __future__ import annotations

import re

# Keeps hyphenated identifiers such as error codes ("pg-503") and topic names intact.
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9#`*])|\n+")
STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could do does did for from has have how i if in into
    is it its me my of on or our should so than that the their them then there these they this
    to was we were what when where which who whom why will with would you your about after
    before during over under up down out off again also just only very any all each other such
    """.split()
)
_SUFFIXES = ("ing", "ed", "es", "s")


def stem(token: str) -> str:
    if any(ch.isdigit() for ch in token) or "-" in token or "." in token:
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4 and not token.endswith("ss"):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercased, stop-word-free, lightly stemmed tokens.

    Identifiers with digits (``pg-503``) stay whole; other compounds (``per-tenant``,
    ``inventory.reserved``) yield the compound plus its parts so both forms match.
    """
    out: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        if token in STOPWORDS:
            continue
        out.append(stem(token))
        if ("-" in token or "." in token) and not any(ch.isdigit() for ch in token):
            out.extend(stem(p) for p in re.split(r"[-.]", token) if p and p not in STOPWORDS)
    return out


def sentences(text: str) -> list[str]:
    """Split prose into sentences and Markdown tables/lists into lines."""
    parts = (p.strip(" -*\t") for p in _SENTENCE.split(text))
    return [p for p in parts if len(p) > 2 and not set(p) <= set("|-: ")]
