"""Evidence page aids (architecture section 7, phase 5): evidence balance and gap map.

One call per sub-question proposes a position, each paper's stance toward it, and a
two-dimension grid with claims placed in cells. Code drops any claim ID that is not a
kept claim of that question (and, for stances, of that paper). Then every stance and
every cell placement is checked by the sentence verifier against the claims it cites,
like an article sentence. Unsupported ones are removed and listed on the cutting room
floor. Empty cells are shown as "no study found in this search", which is true by
construction: nothing in this run was placed there.

Study types for papers that have none (hand-picked papers; phase 3 screening sets one)
come from the title and abstract, with the cheap screening model, labelled as such.
"""
from __future__ import annotations

import re

from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace

from pydantic import BaseModel

from app.compare import claim_line, paper_label
from app.llm import LLM
from app.prompts import load_prompt
from app.schemas import (Balance, Claim, EvidenceView, Gap, GapMap, MapCell, Paper, Removed, Stance,
                         StanceLabel, SubQuestion)
from app.verify.sentence_verifier import check_units
from app.write import Unit

SYSTEM = load_prompt("evidence")
STUDY_TYPE_SYSTEM = load_prompt("study_type")
MAX_ROWS, MAX_COLS = 6, 4

STANCE_WORDS = {"supports": "support it", "mixed": "give a mixed picture", "against": "go against it"}


class ProposedStance(BaseModel):
    paper_id: str
    stance: StanceLabel
    claim_ids: list[str] = []
    reason: str = ""


class ProposedCell(BaseModel):
    row: str
    col: str
    claim_ids: list[str] = []


class ProposedMap(BaseModel):
    row_label: str
    col_label: str
    rows: list[str]
    cols: list[str]
    cells: list[ProposedCell] = []


class Proposal(BaseModel):
    position: str = ""
    stances: list[ProposedStance] = []
    gap_map: ProposedMap | None = None


def build_prompt(q: SubQuestion, claims: list[Claim], papers: dict[str, Paper], gaps: list[Gap]) -> str:
    used = sorted({c.paper_id for c in claims})
    gap_text = "\n".join(f"- {g.description}" for g in gaps) or "(none)"
    return (f"Question {q.question_id}: {q.text}\n\nPapers:\n"
            + "\n".join(paper_label(papers[p]) for p in used if p in papers)
            + "\n\nClaims:\n" + "\n".join(claim_line(c) for c in claims)
            + f"\n\nGaps found so far:\n{gap_text}\n\nPrepare the balance and the map now.")


def _clean_label(s: str) -> str:
    return " ".join(s.split())[:60]


def _named_in(label: str, text: str) -> bool:
    words = [w for w in re.findall(r"[a-z0-9]+", label.lower()) if len(w) > 1 or w.isdigit()]
    t = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return bool(words) and f" {' '.join(words)} " in f" {t} "


def clean_proposal(p: Proposal, q: SubQuestion, claims: list[Claim],
                   gaps: list[Gap] | None = None) -> tuple[Balance | None, GapMap | None]:
    """Code checks: only kept claims of this question; stances only cite their own paper's claims;
    an empty row or column survives only if the question or an open gap names it (otherwise its
    "no study found" cells would be the map's own invention)."""
    by_id = {c.claim_id: c for c in claims}
    balance = None
    position = " ".join(p.position.split())
    if position:
        stances, seen = [], set()
        for s in p.stances:
            ids = list(dict.fromkeys(i.strip() for i in s.claim_ids
                                     if i.strip() in by_id and by_id[i.strip()].paper_id == s.paper_id))
            if not ids or s.paper_id in seen:
                continue
            seen.add(s.paper_id)
            stances.append(Stance(question_id=q.question_id, paper_id=s.paper_id, stance=s.stance,
                                  claim_ids=ids, reason=" ".join(s.reason.split())))
        if stances:
            balance = Balance(question_id=q.question_id, position=position, stances=stances)

    gap_map = None
    m = p.gap_map
    if m is not None:
        rows = list(dict.fromkeys(_clean_label(r) for r in m.rows if r.strip()))[:MAX_ROWS]
        cols = list(dict.fromkeys(_clean_label(c) for c in m.cols if c.strip()))[:MAX_COLS]
        if len(rows) >= 2 and len(cols) >= 1 and m.row_label.strip() and m.col_label.strip():
            cells: dict[tuple[str, str], list[str]] = {}
            placed: set[str] = set()
            for cell in m.cells:
                key = (_clean_label(cell.row), _clean_label(cell.col))
                if key[0] not in rows or key[1] not in cols:
                    continue
                for cid in (i.strip() for i in cell.claim_ids):
                    if cid in by_id and cid not in placed:  # one cell per claim
                        placed.add(cid)
                        cells.setdefault(key, []).append(cid)
            named = q.text + " " + " ".join(g.description for g in gaps or [])
            rows = [r for r in rows if any(k[0] == r for k in cells) or _named_in(r, named)]
            cols = [c for c in cols if any(k[1] == c for k in cells) or _named_in(c, named)]
            if len(rows) < 2 or not cols or not cells:
                return balance, None
            gap_map = GapMap(question_id=q.question_id, row_label=_clean_label(m.row_label),
                             col_label=_clean_label(m.col_label), rows=rows, cols=cols,
                             cells=[MapCell(row=r, col=c, claim_ids=ids) for (r, c), ids in cells.items()])
    return balance, gap_map


def short_paper(p: Paper | None, pid: str) -> str:
    if p is None:
        return pid
    title = p.title.split(":")[0].strip()
    return title if len(title) <= 60 else title[:57] + "..."


def judgement_units(balances: list[Balance], maps: list[GapMap], papers: dict[str, Paper]) -> list[Unit]:
    """Each stance and each claim placement as a sentence the verifier can check."""
    out: list[Unit] = []
    for b in balances:
        for s in b.stances:
            text = (f"Read against the position \"{b.position}\", the findings of {short_paper(papers.get(s.paper_id), s.paper_id)} "
                    f"{STANCE_WORDS[s.stance]}" + (f": {s.reason}" if s.reason else "."))
            out.append(Unit(f"stance:{b.question_id}:{s.paper_id}", "interpretation", text, list(s.claim_ids)))
    for m in maps:
        for cell in m.cells:
            for cid in cell.claim_ids:
                text = f"This finding is about {m.row_label} \"{cell.row}\" and {m.col_label} \"{cell.col}\"."
                out.append(Unit(f"cell:{m.question_id}:{cid}", "evidence", text, [cid]))
    return out


def apply_checks(balances: list[Balance], maps: list[GapMap], checks: list, units_by_ref: dict[str, Unit]
                 ) -> tuple[list[Balance], list[GapMap], list[Removed]]:
    bad = {c.ref: c.problem for c in checks if c.verdict == "unsupported"}
    removed = [Removed(what="stance" if ref.startswith("stance:") else "gap map placement",
                       text=units_by_ref[ref].text, problem=problem) for ref, problem in bad.items()]
    new_balances = []
    for b in balances:
        stances = [s for s in b.stances if f"stance:{b.question_id}:{s.paper_id}" not in bad]
        if stances:
            new_balances.append(b.model_copy(update={"stances": stances}))
    new_maps = []
    for m in maps:
        cells = []
        for c in m.cells:
            ok = [i for i in c.claim_ids if f"cell:{m.question_id}:{i}" not in bad]
            cells.append(MapCell(row=c.row, col=c.col, claim_ids=ok, unplaced=len(c.claim_ids) - len(ok)))
        total = sum(len(c.claim_ids) for c in m.cells)
        lost = sum(c.unplaced for c in cells)
        if not total or lost * 3 > total:
            # The dimensions do not fit the findings; its empty cells would claim "no study found" falsely.
            removed.append(Removed(what="gap map", text=f"{m.question_id}: {m.row_label} × {m.col_label}",
                                   problem=f"{lost} of {total} placements were not supported, so the dimensions "
                                           "do not fit the findings"))
            continue
        new_maps.append(m.model_copy(update={"cells": [c for c in cells if c.claim_ids or c.unplaced]}))
    return new_balances, new_maps, removed


class StudyType(BaseModel):
    study_type: str


def study_types(llm: LLM, papers: list[Paper]) -> dict[str, str]:
    out = {p.paper_id: p.study_type for p in papers if p.study_type}
    todo = [p for p in papers if not p.study_type and p.abstract.strip()]

    def one(p: Paper) -> tuple[str, str]:
        r = llm.call_json("screen", STUDY_TYPE_SYSTEM, f"Title: {p.title}\n\nAbstract: {p.abstract[:3000]}",
                          StudyType, step="study_type", max_tokens=50)
        label = " ".join(r.study_type.split())[:40].strip(" .").lower()
        return p.paper_id, label

    with ThreadPoolExecutor(max_workers=4) as pool:
        for pid, label in pool.map(one, todo):
            if label and label != "unclear":
                out[pid] = label + " (from the abstract)"
    return out


def build_evidence(llm: LLM, questions: list[SubQuestion], claims: list[Claim], papers: dict[str, Paper],
                   gaps: list[Gap], log=print) -> EvidenceView:
    kept = {c.claim_id: c for c in claims if c.status == "kept"}
    balances: list[Balance] = []
    maps: list[GapMap] = []

    def propose(q: SubQuestion) -> tuple[Balance | None, GapMap | None]:
        qc = [c for c in kept.values() if c.question_id == q.question_id]
        if not qc:
            return None, None
        qg = [g for g in gaps if g.question_id == q.question_id and g.status == "open"]
        p = llm.call_json("agent", SYSTEM, build_prompt(q, qc, papers, qg), Proposal,
                          step="evidence", max_tokens=3_000)
        return clean_proposal(p, q, qc, qg)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for q, (b, m) in zip(questions, pool.map(propose, questions)):
            balances += [b] if b else []
            maps += [m] if m else []
            log(f"{q.question_id}: " + (f"position + {len(b.stances)} stances" if b else "no position")
                + (f", map {len(m.rows)}x{len(m.cols)} with {sum(len(c.claim_ids) for c in m.cells)} placements"
                   if m else ", no map"))

    items = judgement_units(balances, maps, papers)
    checks = check_units(llm, items, kept, round_no=0) if items else []
    balances, maps, removed = apply_checks(balances, maps, checks, {u.ref: u for u in items})
    log(f"verifier: {len(items) - len(removed)}/{len(items)} judgements supported")
    types = study_types(llm, list(papers.values()))
    return EvidenceView(balances=balances, maps=maps, study_types=types, removed=removed)
