"""Comparer (architecture section 6): groups verified claims and finds gaps.

One call per sub-question, using the main reasoning model. Code then checks
every claim ID and drops anything that does not refer to a kept claim of that
question. Gaps are recorded; searching again for them arrives with paper
search in phase 3.
"""
from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from app.llm import LLM
from app.schemas import Claim, ClaimGroup, Gap, Node, Paper, SubQuestion
from app.prompts import load_prompt

SYSTEM = load_prompt("compare")

GAP_SYSTEM = load_prompt("gap_check")


class GapVerdict(BaseModel):
    gap_id: str
    status: Literal["open", "possibly_covered"]
    where: str = ""


class GapVerdicts(BaseModel):
    verdicts: list[GapVerdict]


def paper_outline(p: Paper, nodes: list[Node], max_chars: int = 6_000) -> str:
    """Headings, captions and table row labels: enough to tell what a paper covers, cheaply."""
    lines = [f"== {p.paper_id}: {p.title}"]
    seen: set[str] = set()
    for n in nodes:
        if n.type == "section" and n.text not in seen:
            seen.add(n.text)
            lines.append(f"section: {n.path or n.text}")
        elif n.type in ("table", "figure"):
            caption = (n.table.caption if n.table else n.text)[:200]
            lines.append(f"{n.type}: {caption}")
            if n.table and n.table.rows:
                labels = [r[0] for r in n.table.rows if r and r[0]][:15]
                if labels:
                    lines.append("  rows: " + "; ".join(labels))
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[:max_chars] + "\n[...]"


def check_gaps(llm: LLM, gaps: list[Gap], papers: dict[str, Paper], nodes_by_paper: dict[str, list[Node]],
               log=print) -> list[Gap]:
    if not gaps:
        return gaps
    ids = {g.gap_id for g in gaps}

    class Checked(GapVerdicts):
        @model_validator(mode="after")
        def _all(self) -> Self:
            missing = ids - {v.gap_id for v in self.verdicts}
            if missing:
                raise ValueError(f"missing verdicts for {sorted(missing)}")
            return self

    outlines = "\n\n".join(paper_outline(p, nodes_by_paper.get(pid, [])) for pid, p in papers.items())
    prompt = (f"Paper outlines:\n{outlines}\n\nGaps:\n"
              + "\n".join(f"[{g.gap_id}] {g.description}" for g in gaps) + "\n\nCheck every gap.")
    result = llm.call_json("verify", GAP_SYSTEM, prompt, Checked, step="check_gaps", max_tokens=2_000)
    by_id = {v.gap_id: v for v in result.verdicts}
    out = []
    for g in gaps:
        v = by_id[g.gap_id]
        if v.status == "possibly_covered":
            log(f"  {g.gap_id} possibly covered ({v.where[:80]}): {g.description[:70]}")
            g = g.model_copy(update={"status": "possibly_covered",
                                     "note": f"May be covered in {v.where.strip() or 'a paper'}, but no claim was extracted."})
        out.append(g)
    return out


class ProposedGroup(BaseModel):
    claim_ids: list[str] = Field(min_length=2)
    label: Literal["agree", "conflict", "not_comparable"]
    differences: list[str] = []
    interpretation: str = ""


class CompareResult(BaseModel):
    groups: list[ProposedGroup] = []
    gaps: list[str] = []


def paper_label(p: Paper) -> str:
    year = f", {p.year}" if p.year else ""
    status = ", preprint" if p.publication_status == "preprint" else ""
    return f"{p.paper_id} \"{p.title[:80]}\"{year}{status}"


def claim_line(c: Claim) -> str:
    fields = [("population", c.dataset_or_population), ("n", c.sample_size), ("metric", c.metric),
              ("compared with", c.comparison), ("conditions", c.conditions)]
    extra = "; ".join(f"{k}: {v}" for k, v in fields if v not in ("", None))
    line = f"[{c.claim_id}] ({c.paper_id}) {c.claim}"
    if extra:
        line += f" | {extra}"
    if not c.own_finding:
        line += " | reported from another study"
    if c.verdict == "partial":
        line += f" | PARTLY SUPPORTED: {c.verifier_note}"
    return line


def build_prompt(q: SubQuestion, claims: list[Claim], papers: dict[str, Paper],
                 not_addressed_by: list[str]) -> str:
    used = sorted({c.paper_id for c in claims})
    paper_text = "\n".join(paper_label(papers[pid]) for pid in used if pid in papers)
    na = f"\nPapers that say they do not address this question: {', '.join(not_addressed_by)}" if not_addressed_by else ""
    return (
        f"Question {q.question_id}: {q.text}\n\nPapers:\n{paper_text}{na}\n\n"
        f"Claims:\n" + "\n".join(claim_line(c) for c in claims) + "\n\nCompare them now."
    )


def clean_groups(proposed: list[ProposedGroup], allowed: set[str], question_id: str,
                 start: int) -> list[ClaimGroup]:
    """Keep only known claim IDs of this question; drop groups left with fewer than two; dedupe."""
    groups: list[ClaimGroup] = []
    seen: set[tuple] = set()
    for g in proposed:
        ids = list(dict.fromkeys(i.strip() for i in g.claim_ids if i.strip() in allowed))
        key = (g.label, tuple(sorted(ids)))
        if len(ids) < 2 or key in seen:
            continue
        seen.add(key)
        groups.append(ClaimGroup(group_id=f"K{start + len(groups):02d}", question_id=question_id,
                                 claim_ids=ids, label=g.label,
                                 differences=[d.strip() for d in g.differences if d.strip()],
                                 interpretation=g.interpretation.strip()))
    return groups


def compare_basis(claims: list[Claim]) -> dict[str, list[str]]:
    """Kept claim IDs per question: what a comparison was made from."""
    out: dict[str, list[str]] = {}
    for c in claims:
        if c.status == "kept":
            out.setdefault(c.question_id, []).append(c.claim_id)
    return {q: sorted(ids) for q, ids in out.items()}


def compare_all(llm: LLM, questions: list[SubQuestion], claims: list[Claim], papers: dict[str, Paper],
                coverage: dict, log=print,
                previous: tuple[list[ClaimGroup], list[Gap], dict[str, list[str]]] | None = None,
                ) -> tuple[list[ClaimGroup], list[Gap]]:
    """`previous` = (groups, gaps, basis) of an earlier comparison: a question whose kept claims are
    unchanged keeps its groups and gaps (with their gap-check status) instead of being asked again,
    so re-comparing after new papers only changes what the new claims touch."""
    kept = [c for c in claims if c.status == "kept"]
    basis = compare_basis(claims)
    groups: list[ClaimGroup] = []
    gaps: list[Gap] = []
    for q in questions:
        qc = [c for c in kept if c.question_id == q.question_id]
        if previous and q.question_id in basis and previous[2].get(q.question_id) == basis[q.question_id]:
            for g in [g for g in previous[0] if g.question_id == q.question_id]:
                groups.append(g.model_copy(update={"group_id": f"K{len(groups) + 1:02d}"}))
            for g in [g for g in previous[1] if g.question_id == q.question_id]:
                gaps.append(g.model_copy(update={"gap_id": f"G{len(gaps) + 1:02d}"}))
            log(f"{q.question_id}: claims unchanged, earlier comparison kept")
            continue
        na = [pid for pid, cov in coverage.items() if q.question_id in cov.get("not_addressed", [])]
        if not qc:
            gaps.append(Gap(gap_id=f"G{len(gaps) + 1:02d}", question_id=q.question_id,
                            description="No verified claim in this set of papers answers this question."))
            log(f"{q.question_id}: no kept claims")
            continue
        result = llm.call_json("agent", SYSTEM, build_prompt(q, qc, papers, na), CompareResult,
                               step="compare", max_tokens=4_000)
        new = clean_groups(result.groups, {c.claim_id for c in qc}, q.question_id, len(groups) + 1)
        groups.extend(new)
        for text in result.gaps[:3]:
            if text.strip():
                gaps.append(Gap(gap_id=f"G{len(gaps) + 1:02d}", question_id=q.question_id,
                                description=text.strip()))
        labels = [g.label for g in new]
        log(f"{q.question_id}: {len(qc)} claims -> {labels.count('agree')} agree, "
            f"{labels.count('conflict')} conflict, {labels.count('not_comparable')} not comparable, "
            f"{sum(g.question_id == q.question_id for g in gaps)} gaps")
    return groups, gaps
