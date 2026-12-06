"""Shared text helpers: whitespace cleanup, token estimates, sentence splitting,
and the normalisation used by the quote check."""
from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def clean_ws(text: str) -> str:
    """Collapse runs of whitespace (incl. non-breaking spaces) to one space."""
    return _WS.sub(" ", text.replace(" ", " ")).strip()


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token). Good enough for budgets."""
    return max(1, (len(text) + 3) // 4) if text else 0


# Abbreviations that end in a period but do not end a sentence.
_ABBREV = {
    "e.g", "i.e", "et al", "etc", "vs", "fig", "figs", "eq", "eqs", "ref", "refs",
    "sec", "tab", "approx", "dr", "mr", "ms", "no", "vol", "cf", "resp", "al", "ca",
}
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9(\[\"'])")


def split_sentences(text: str) -> list[str]:
    """Split at sentence ends, avoiding common abbreviations and decimals."""
    parts: list[str] = []
    start = 0
    for m in _SENT_END.finditer(text):
        candidate = text[start : m.start()].rstrip()
        last_word = re.search(r"([A-Za-z][A-Za-z.]*)\.$", candidate)
        if last_word and last_word.group(1).lower().rstrip(".") in _ABBREV:
            continue
        if re.search(r"\b[A-Z]\.$", candidate):  # initials such as "J."
            continue
        parts.append(text[start : m.end()].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−﹣－"), "-")
_QUOTES = {
    **dict.fromkeys(map(ord, "‘’‚‛′´`"), "'"),
    **dict.fromkeys(map(ord, "“”„‟″"), '"'),
}
_ZERO_WIDTH = dict.fromkeys(map(ord, "­​‌‍⁠﻿"), None)


def normalize_for_match(text: str) -> str:
    """Normalise text so that formatting differences do not break quote matching.

    Handles: ligatures and full-width forms (NFKC), curly quotes, dash variants,
    soft hyphens and zero-width characters, line-break hyphenation
    ("regener- ation" -> "regeneration"), spacing around punctuation and
    brackets, and case. Words themselves must still match exactly.
    """
    t = unicodedata.normalize("NFKC", text)
    t = t.translate(_ZERO_WIDTH).translate(_DASHES).translate(_QUOTES)
    t = clean_ws(t).lower()
    t = re.sub(r"\s*-\s*", "-", t)  # "5 - 10" -> "5-10", "regener- ation" -> "regener-ation"
    # Drop hyphens between letters on both sides of the comparison, so that
    # "regener-ation" matches "regeneration" and "well-known" matches "well- known".
    t = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", "", t)
    t = re.sub(r"\s+([.,;:!?%)\]}])", r"\1", t)  # "word ." -> "word."
    t = re.sub(r"([(\[{])\s+", r"\1", t)  # "( word" -> "(word"
    return t
