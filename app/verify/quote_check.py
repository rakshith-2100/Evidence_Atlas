"""Code checks on evidence (principle 2): does the quote really exist in the
cited node, and does a table value match its cell?

Matching ignores formatting only (spacing, case, hyphenation, curly quotes,
dash variants, ligatures). Words must match. An ellipsis ("..." or "…") in a
quote is allowed: each part must appear, in order.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.schemas import Evidence, Node
from app.text import normalize_for_match

QUOTABLE_TYPES = {"abstract", "paragraph", "table", "figure", "caption"}
MIN_QUOTE_CHARS = 8
_ELLIPSIS = re.compile(r"\s*(?:\.\s*\.\s*\.|…|\[\s*\.\.\.\s*\])\s*")


@dataclass
class CheckResult:
    ok: bool
    reason: str = ""


def _contains_in_order(haystack: str, parts: list[str]) -> bool:
    pos = 0
    for part in parts:
        idx = haystack.find(part, pos)
        if idx == -1:
            return False
        pos = idx + len(part)
    return True


def _squash(text: str) -> str:
    """Normalised text with all whitespace removed, so "n=48" matches "n = 48"."""
    return normalize_for_match(text).replace(" ", "")


def quote_in_text(quote: str, text: str) -> bool:
    parts = [_squash(p) for p in _ELLIPSIS.split(quote)]
    parts = [p for p in parts if p]
    if not parts:
        return False
    return _contains_in_order(_squash(text), parts)


def _table_candidates(node: Node) -> list[str]:
    t = node.table
    if t is None:
        return [node.text]
    cands = [node.text, t.caption, *t.footnotes]
    for row in t.rows:
        cands.extend(row)
        cands.append(" ".join(row))
    for i, h in enumerate(t.headers):  # "Header value" pairs, e.g. "MMLU 60.1%"
        for row in t.rows:
            if i < len(row):
                cands.append(f"{h} {row[i]}")
    return cands


def check_evidence(ev: Evidence, nodes_by_id: dict[str, Node]) -> CheckResult:
    node = nodes_by_id.get(ev.node_id)
    if node is None:
        return CheckResult(False, f"node {ev.node_id} does not exist")
    if node.type not in QUOTABLE_TYPES:
        return CheckResult(False, f"node {ev.node_id} is a {node.type}, which cannot be quoted")
    if len(ev.quote.strip()) < MIN_QUOTE_CHARS and ev.table_cell is None:
        return CheckResult(False, "quote too short to be checkable")

    if ev.table_cell is not None:
        if node.table is None:
            return CheckResult(False, f"table_cell given but {ev.node_id} is not a table")
        r, c = ev.table_cell.row, ev.table_cell.col
        if r >= len(node.table.rows) or c >= len(node.table.rows[r]):
            return CheckResult(False, f"cell ({r}, {c}) is outside the table")
        cell = _squash(node.table.rows[r][c])
        quote = _squash(ev.quote)
        if not cell or not quote or quote not in cell:
            return CheckResult(False, f"value {ev.quote!r} does not match cell ({r}, {c}) = {node.table.rows[r][c]!r}")
        return CheckResult(True)

    candidates = _table_candidates(node) if node.type == "table" else [node.text]
    if any(quote_in_text(ev.quote, c) for c in candidates if c):
        return CheckResult(True)
    return CheckResult(False, f"quote not found in {ev.node_id}")
