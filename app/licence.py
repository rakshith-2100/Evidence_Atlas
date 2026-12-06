"""May a paper's figures be shown on the page? (phase 6)

The user's rule (2026-12-05): embed a figure only when the paper's licence allows reuse: CC BY, CC BY-SA,
CC0 or public domain. Otherwise the page shows the paper's caption and links to the figure.
arXiv's default licence (non-exclusive distribution) does not grant reuse, so many arXiv figures are
linked, not shown. The licence comes from arXiv's OAI-PMH metadata (cached), or from the PMC XML.
"""
from __future__ import annotations

import re
from pathlib import Path

from app.parse.fetch import get_retry, normalize_arxiv_id
from app.schemas import Paper

_ALLOWED = re.compile(r"creativecommons\.org/(licenses/(by|by-sa)/|publicdomain/(zero|mark))|"
                      r"\bcc[ -]?(by|by-sa|0)\b(?![ -]?(nc|nd))|public domain", re.I)
_NOT = re.compile(r"\b(nc|nd)\b|-nc|-nd|noncommercial|noderiv", re.I)


def reuse_allowed(licence: str | None) -> bool:
    if not licence:
        return False
    return bool(_ALLOWED.search(licence)) and not _NOT.search(licence)


def arxiv_licence(arxiv_id: str, raw_dir: Path) -> str:
    """The licence URL arXiv records for the paper ('' if none, i.e. arXiv's default licence)."""
    aid = normalize_arxiv_id(arxiv_id)
    path = raw_dir / f"arxiv_{aid.replace('/', '_')}.licence.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    resp = get_retry("https://export.arxiv.org/oai2", "arxiv",
                     params={"verb": "GetRecord", "identifier": f"oai:arXiv.org:{aid}", "metadataPrefix": "arXiv"})
    if resp.status_code != 200:
        return ""  # not cached: a failed lookup must not become a permanent "no reuse"
    m = re.search(r"<license>\s*([^<]+?)\s*</license>", resp.text)
    licence = m.group(1) if m else ""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(licence, encoding="utf-8")
    return licence


def paper_licence(p: Paper, raw_dir: Path) -> str:
    if p.license:
        return p.license
    if p.arxiv_id:
        try:
            return arxiv_licence(p.arxiv_id, raw_dir)
        except Exception:
            return ""
    return ""


def licence_label(licence: str) -> str:
    m = re.search(r"licenses/([a-z-]+)/([\d.]+)", licence or "")
    if m:
        return f"CC {m.group(1).upper()} {m.group(2)}"
    if re.search(r"publicdomain/zero", licence or ""):
        return "CC0"
    return licence or "arXiv licence (no reuse granted)"
