"""Renderer: Article JSON + records -> one self-contained HTML page.

A fixed template (architecture section 7): the writer never produces HTML.
Phase 2 page: three depths, claim chips with the exact passage in the margin,
debate cards, gaps, cutting room floor and research receipt.
Phase 5 adds (when an EvidenceView is given): evidence balance dots, gap map
grids, study badges, removed judgements, and the traceability result.
Phase 6 adds: numbered reference chips (ordered by first citation, still opening the passages),
concept cards (quoted from a paper), figures (embedded only when the licence allows, else caption and
link), comparison tables, key numbers, a numbered reference list and a source map at the end.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote as urlquote

from jinja2 import Environment, FileSystemLoader, select_autoescape

from app.licence import licence_label
from app.schemas import (Article, Claim, ClaimGroup, Concept, ConceptsBlock, DebateBlock, EvidenceView, FigureBlock,
                         Gap, HeadingBlock, KeyNumberBlock, Node, Paper, ParagraphBlock, ShortAnswerBlock, TableBlock)

STANCE_ORDER = [("supports", "Supports"), ("mixed", "Mixed"), ("against", "Against or no effect")]

TEMPLATES = Path(__file__).parent / "templates"


def short_name(p: Paper) -> str:
    title = p.title.split(":")[0].strip()
    return title if len(title) <= 50 else title[:47] + "..."


def evidence_link(paper: Paper, quote: str, evidence_type: str) -> str | None:
    """Link to the source, with a text fragment that highlights the quote where browsers support it."""
    if paper.arxiv_id:
        base = f"https://arxiv.org/html/{paper.arxiv_id}"
    else:
        base = paper.url
    if not base:
        return None
    if evidence_type != "text":
        return base
    words = quote.split()
    if len(words) < 4:
        return base
    start = " ".join(words[:6])
    end = " ".join(words[-4:]) if len(words) > 10 else ""
    frag = urlquote(start, safe="") + (f",{urlquote(end, safe='')}" if end else "")
    return f"{base}#:~:text={frag}"


def claim_view(c: Claim, paper: Paper, nodes: dict[str, Node], study_type: str = "") -> dict:
    return {
        "id": c.claim_id,
        "question_id": c.question_id,
        "paper_id": c.paper_id,
        "paper": short_name(paper),
        "year": paper.year,
        "preprint": paper.publication_status == "preprint",
        "study_type": study_type or paper.study_type or "",
        "pub_status": paper.publication_status.replace("_", " "),
        "claim": c.claim,
        "status": c.status,
        "verdict": c.verdict,
        "note": c.verifier_note,
        "reason": c.rejection_reason,
        "own_finding": c.own_finding,
        "fields": {k: v for k, v in (("Population", c.dataset_or_population), ("Sample size", c.sample_size),
                                      ("Metric", c.metric), ("Compared with", c.comparison),
                                      ("Conditions", c.conditions)) if v not in ("", None)},
        "evidence": [{
            "quote": e.quote,
            "type": e.evidence_type,
            "where": (nodes[e.node_id].path if e.node_id in nodes else "") or e.node_id,
            "cell": f"row {e.table_cell.row}, column {e.table_cell.col}" if e.table_cell else "",
            "checked": e.quote_checked,
            "reading": e.figure_reading,
            "link": evidence_link(paper, e.quote, e.evidence_type),
        } for e in c.evidence],
    }


def _dots(claim_ids: list[str], views: dict[str, dict]) -> list[dict]:
    """One dot per study: group the claim IDs by paper."""
    by_paper: dict[str, dict] = {}
    for cid in claim_ids:
        v = views.get(cid)
        if v is None:
            continue
        d = by_paper.setdefault(v["paper_id"], {"paper": v["paper"], "year": v["year"], "ids": []})
        d["ids"].append(cid)
    return list(by_paper.values())


def balance_views(ev: EvidenceView, views: dict[str, dict], kept: list[dict], questions: list) -> list[dict]:
    qtext = {q.question_id: q.text for q in questions}
    out = []
    for b in ev.balances:
        rows = []
        for key, label in STANCE_ORDER:
            dots = []
            for s in b.stances:
                if s.stance == key:
                    for d in _dots(s.claim_ids, views):
                        dots.append({**d, "reason": s.reason})
            rows.append({"key": key, "label": label, "dots": dots})
        placed = {s.paper_id for s in b.stances}
        unplaced = sorted({v["paper"] for v in kept if v["question_id"] == b.question_id and v["paper_id"] not in placed})
        out.append({"question_id": b.question_id, "question": qtext.get(b.question_id, ""),
                    "position": b.position, "rows": rows, "unplaced": unplaced})
    return out


def map_views(ev: EvidenceView, views: dict[str, dict], questions: list) -> list[dict]:
    qtext = {q.question_id: q.text for q in questions}
    out = []
    for m in ev.maps:
        by_key = {(c.row, c.col): c for c in m.cells}

        def cell(r: str, c: str) -> dict:
            mc = by_key.get((r, c))
            return {"dots": _dots(mc.claim_ids, views) if mc else [], "unplaced": mc.unplaced if mc else 0}

        rows = [{"label": r, "cells": [cell(r, c) for c in m.cols]} for r in m.rows]
        empty = sum(1 for r in rows for x in r["cells"] if not x["dots"] and not x["unplaced"])
        out.append({"question_id": m.question_id, "question": qtext.get(m.question_id, ""),
                    "row_label": m.row_label, "col_label": m.col_label, "cols": m.cols, "rows": rows,
                    "empty": empty, "total": len(m.rows) * len(m.cols)})
    return out


def paper_link(p: Paper) -> str | None:
    if p.doi:
        return f"https://doi.org/{p.doi}"
    if p.arxiv_id:
        return f"https://arxiv.org/abs/{p.arxiv_id}"
    return p.url


def author_line(p: Paper) -> str:
    if not p.authors:
        return ""
    return ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")


def _block_claims(b) -> list[str]:
    """Claim IDs a block cites, in reading order."""
    if isinstance(b, ShortAnswerBlock):
        return list(b.claim_ids)
    if isinstance(b, (ParagraphBlock, FigureBlock)):
        return [c for s in b.sentences for c in s.claim_ids]
    if isinstance(b, DebateBlock):
        return [b.left, b.right]
    if isinstance(b, TableBlock):
        return [c for r in b.rows for cell in r.cells for c in cell.claim_ids]
    if isinstance(b, KeyNumberBlock):
        return list(b.claim_ids)
    return []


def reference_numbers(article: Article, claim_paper: dict[str, str], concepts: dict[str, Concept],
                      figure_paper: dict[str, str]) -> dict[str, int]:
    """paper_id -> reference number, in order of first citation in the story (then the summary).
    Concepts and figures count as citations of their paper where they appear."""
    order: list[str] = []

    def add(pid: str | None) -> None:
        if pid and pid not in order:
            order.append(pid)

    for b in article.blocks:
        if isinstance(b, ConceptsBlock):
            for d in b.concept_ids:
                add(concepts[d].paper_id if d in concepts else None)
        if isinstance(b, FigureBlock):
            add(figure_paper.get(b.node_id))
        for cid in _block_claims(b):
            add(claim_paper.get(cid))
    for s in article.summary:
        for cid in s.claim_ids:
            add(claim_paper.get(cid))
    return {pid: i + 1 for i, pid in enumerate(order)}


def source_map(article: Article, claim_paper: dict[str, str], concepts: dict[str, Concept],
               refnum: dict[str, int], node_index: dict[str, Node]) -> list[dict]:
    """Left side of the source map: each concept explanation (one passage, one paper) and each section of
    the story (the papers its findings come from). The template draws a line to each reference number."""
    left: list[dict] = []
    shown = [d for b in article.blocks if isinstance(b, ConceptsBlock) for d in b.concept_ids if d in concepts]
    for d in dict.fromkeys(shown):
        c = concepts[d]
        n = node_index.get(c.evidence[0].node_id)
        left.append({"kind": "concept", "label": c.term, "refs": [refnum[c.paper_id]] if c.paper_id in refnum else [],
                     "detail": f"explained from {(n.path if n else '') or c.evidence[0].node_id}"})
    section, refs = "Opening", []

    def close() -> None:
        if refs:
            left.append({"kind": "section", "label": section, "refs": sorted(set(refs)),
                         "detail": f"{len(set(refs))} source{'s' if len(set(refs)) != 1 else ''}"})

    for b in article.blocks:
        if isinstance(b, HeadingBlock):
            close()
            section, refs = b.text, []
            continue
        refs += [refnum[claim_paper[c]] for c in _block_claims(b) if claim_paper.get(c) in refnum]
    close()
    return left


def render_page(article: Article, claims: list[Claim], papers: list[Paper], nodes_by_paper: dict[str, list[Node]],
                groups: list[ClaimGroup], gaps: list[Gap], coverage: dict, receipt: dict,
                cut_sentences: list[dict], topic: str, questions: list,
                evidence: EvidenceView | None = None, trace: dict | None = None,
                concepts: list[Concept] | None = None, figures: list | None = None, chat: bool = False) -> str:
    paper_by_id = {p.paper_id: p for p in papers}
    node_index = {n.node_id: n for ns in nodes_by_paper.values() for n in ns}
    types = evidence.study_types if evidence else {}
    views = {c.claim_id: claim_view(c, paper_by_id[c.paper_id], node_index, types.get(c.paper_id, ""))
             for c in claims if c.paper_id in paper_by_id}
    concept_by_id = {c.concept_id: c for c in (concepts or [])}
    figure_by_id = {f.node_id: f for f in (figures or [])}
    claim_paper = {c.claim_id: c.paper_id for c in claims}
    refnum = reference_numbers(article, claim_paper, concept_by_id, {k: f.paper_id for k, f in figure_by_id.items()})
    for v in views.values():
        v["ref"] = refnum.get(v["paper_id"])
    references = [{"n": n, "id": pid, "authors": author_line(paper_by_id[pid]), "year": paper_by_id[pid].year,
                   "title": paper_by_id[pid].title, "short": short_name(paper_by_id[pid]), "venue": paper_by_id[pid].venue or "",
                   "status": paper_by_id[pid].publication_status.replace("_", " "),
                   "link": paper_link(paper_by_id[pid])}
                  for pid, n in sorted(refnum.items(), key=lambda x: x[1]) if pid in paper_by_id]
    concept_views = {}
    for d, c in concept_by_id.items():
        p = paper_by_id.get(c.paper_id)
        n = node_index.get(c.evidence[0].node_id)
        concept_views[d] = {"term": c.term, "explanation": c.explanation, "quote": c.evidence[0].quote,
                            "where": (n.path if n else "") or c.evidence[0].node_id,
                            "paper": short_name(p) if p else c.paper_id, "ref": refnum.get(c.paper_id),
                            "link": evidence_link(p, c.evidence[0].quote, "text") if p else None}
    figure_views = {}
    for k, f in figure_by_id.items():
        p = paper_by_id.get(f.paper_id)
        figure_views[k] = {"img": f.image_url if f.may_show else None, "caption": f.caption,
                           "licence": licence_label(f.licence), "may_show": f.may_show,
                           "paper": short_name(p) if p else f.paper_id, "ref": refnum.get(f.paper_id),
                           "link": evidence_link(p, f.caption, "text") if p else None}

    def chip_groups(ids: list[str]) -> list[dict]:
        """Citation chips: one per reference, numbered; clicking still opens the claims and passages."""
        out: dict = {}
        for cid in ids:
            v = views.get(cid)
            key = v["ref"] if v and v["ref"] else cid
            g = out.setdefault(key, {"label": f"{v['ref']}" if v and v["ref"] else cid, "ids": [], "partial": False})
            g["ids"].append(cid)
            g["partial"] = g["partial"] or bool(v and v["verdict"] == "partial")
        return list(out.values())
    kept = [views[c.claim_id] for c in claims if c.status == "kept" and c.claim_id in views]
    rejected = [views[c.claim_id] for c in claims if c.status == "rejected" and c.claim_id in views]
    unverified = [views[c.claim_id] for c in claims if c.status == "pending" and c.claim_id in views]

    paper_rows = []
    for p in papers:
        cov = coverage.get(p.paper_id, {})
        paper_rows.append({
            "id": p.paper_id, "name": short_name(p), "title": p.title, "year": p.year,
            "url": p.url, "status": p.publication_status.replace("_", " "),
            "parse": p.parse_quality, "read": cov.get("read", "not_read"),
            "share": cov.get("share_read"),
            "kept": sum(1 for c in kept if c["paper_id"] == p.paper_id),
            "study_type": types.get(p.paper_id) or p.study_type or "",
        })

    balances = balance_views(evidence, views, kept, questions) if evidence else []
    maps = map_views(evidence, views, questions) if evidence else []
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]),
                      trim_blocks=True, lstrip_blocks=True)
    env.globals["chip_groups"] = chip_groups
    return env.get_template("article.html").render(
        concepts=concept_views, figures=figure_views, references=references, chat=chat,
        source_map=source_map(article, claim_paper, concept_by_id, refnum, node_index),
        a=article.model_dump(), topic=topic, questions=questions, claims=views, kept=kept,
        rejected=rejected, unverified=unverified, papers=paper_rows,
        groups={g.group_id: g.model_dump() for g in groups}, gaps={g.gap_id: g.model_dump() for g in gaps},
        receipt=receipt, cut=cut_sentences, balances=balances, maps=maps,
        # Gap maps sit at the first gaps block of the story; without one, before the cutting room floor.
        maps_at=next((i for i, b in enumerate(article.blocks) if b.type == "gaps"), -1),
        removed=[r.model_dump() for r in evidence.removed] if evidence else [], trace=trace,
        full=evidence is not None,
    )
