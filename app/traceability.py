"""Phase 5 done-when: "a new reader can trace any sentence".

Walks every path a reader can click on the page and checks, in code, that it ends at a
passage really in the paper:

  sentence / short answer / table cell / key number / figure sentence / debate side / stance dot / gap map dot
    -> claim IDs (each must be a kept claim)
    -> the claim's evidence (each node must exist in the claim's paper)
    -> the quote, re-checked against the node text now (not trusting the stored flag)

Phase 6 adds: each concept card -> a kept concept whose quote checks out against its passage; each
figure -> a figure node of the paper, embedded only if the licence allows; each cited paper -> a
reference entry.

Transitions cite nothing by design; they are counted separately. The result goes into
the receipt; problems are listed so they can be fixed, not hidden.
"""
from __future__ import annotations

from app.licence import reuse_allowed
from app.schemas import Article, Claim, Concept, ConceptsBlock, DebateBlock, EvidenceView, FigureBlock, Node, Paper
from app.verify.quote_check import check_evidence
from app.write import units


def claim_trace(c: Claim | None, nodes_by_id: dict[str, Node]) -> str:
    """'' if the claim leads to at least one checked passage, else the problem."""
    if c is None:
        return "not a claim in this run"
    if c.status != "kept":
        return f"claim is {c.status}, not kept"
    reasons = []
    for ev in c.evidence:
        r = check_evidence(ev, nodes_by_id)
        if r.ok:
            return ""
        reasons.append(r.reason)
    return "no evidence passage checks out: " + "; ".join(reasons)


def trace_page(article: Article, claims: list[Claim], nodes_by_paper: dict[str, list[Node]],
               evidence: EvidenceView | None = None, concepts: list[Concept] | None = None,
               figures: list | None = None, papers: dict[str, Paper] | None = None) -> dict:
    by_id = {c.claim_id: c for c in claims}
    nodes_by_id = {n.node_id: n for ns in nodes_by_paper.values() for n in ns}
    claim_problem: dict[str, str] = {}

    def problem_for(cid: str) -> str:
        if cid not in claim_problem:
            claim_problem[cid] = claim_trace(by_id.get(cid), nodes_by_id)
        return claim_problem[cid]

    items: list[tuple[str, str, list[str]]] = []  # (where, text, claim ids)
    transitions = 0
    for u in units(article):
        if u.kind == "transition":
            transitions += 1
            if u.claim_ids:
                items.append((u.ref, u.text, u.claim_ids))
            continue
        items.append((u.ref, u.text, u.claim_ids))
    for i, b in enumerate(article.blocks):
        if isinstance(b, DebateBlock):
            items.append((f"B{i} debate", f"{b.left} vs {b.right}", [b.left, b.right]))
    concept_by_id = {c.concept_id: c for c in (concepts or [])}
    figure_by_id = {f.node_id: f for f in (figures or [])}
    extra: list[dict] = []  # concepts, figures and references are checked directly, not through claims
    for i, b in enumerate(article.blocks):
        if isinstance(b, ConceptsBlock):
            for d in b.concept_ids:
                c = concept_by_id.get(d)
                if c is None:
                    why = "not a concept in this run"
                elif c.status != "kept":
                    why = f"concept is {c.status}, not kept"
                else:
                    checks = [check_evidence(ev, nodes_by_id) for ev in c.evidence]
                    why = "" if any(r.ok for r in checks) else "passage does not check out: " + "; ".join(
                        r.reason for r in checks)
                extra.append({"where": f"B{i} concept {d}", "text": c.term if c else d, "problem": why})
        elif isinstance(b, FigureBlock):
            f = figure_by_id.get(b.node_id)
            n = nodes_by_id.get(b.node_id)
            why = ("not an offered figure" if f is None else "figure is not in the paper's parsed text" if n is None
                   else "image shown but the licence does not allow reuse" if f.may_show and not reuse_allowed(f.licence)
                   else "")
            extra.append({"where": f"B{i} figure", "text": b.node_id, "problem": why})
    if papers is not None:
        cited = {by_id[c].paper_id for c in article.cited_claim_ids() if c in by_id}
        cited |= {concept_by_id[d].paper_id for b in article.blocks if isinstance(b, ConceptsBlock)
                  for d in b.concept_ids if d in concept_by_id}
        for pid in sorted(cited - set(papers)):
            extra.append({"where": "references", "text": pid, "problem": "cited paper has no reference entry"})
    if evidence:
        for bal in evidence.balances:
            for s in bal.stances:
                items.append((f"balance {bal.question_id} {s.paper_id}", s.reason or s.stance, s.claim_ids))
        for m in evidence.maps:
            for cell in m.cells:
                if not cell.claim_ids:  # "finding not placed": no dot, nothing to click
                    continue
                items.append((f"map {m.question_id} {cell.row} / {cell.col}", "", cell.claim_ids))

    problems = []
    traced = 0
    for where, text, ids in items:
        bad = {cid: problem_for(cid) for cid in ids if problem_for(cid)}
        if not ids:
            problems.append({"where": where, "text": text, "problem": "cites no claim"})
        elif bad:
            problems.append({"where": where, "text": text,
                             "problem": "; ".join(f"{k}: {v}" for k, v in bad.items())})
        else:
            traced += 1
    for e in extra:
        if e["problem"]:
            problems.append(e)
        else:
            traced += 1
    return {
        "items": len(items) + len(extra), "traced": traced, "transitions": transitions,
        "claims_checked": len(claim_problem),
        "passages_ok": sum(1 for v in claim_problem.values() if not v),
        "problems": problems,
    }
