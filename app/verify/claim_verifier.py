"""Claim verifier (architecture section 6).

A model from a different family than the extractor checks each claim that
passed the code quote check. It sees the claim, its recorded fields, the
quoted passages and the text around them, plus the abstract for the study
setup. It never sees the extractor's prompt or reasoning, and cannot create
claims.

  supported   -> status "kept"
  partial     -> status "kept", verdict "partial"; the writer may use only the
                 supported part, and the page marks it
  unsupported -> status "rejected", shown on the cutting room floor
"""
from __future__ import annotations

from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace
from typing import Literal

from pydantic import BaseModel

from app.llm import LLM
from app.read_whole import render_node
from app.schemas import Claim, Node, Paper
from app.prompts import load_prompt

MAX_NODE_CHARS = 4_000
MAX_ABSTRACT_CHARS = 1_500

SYSTEM = load_prompt("claim_verifier")


class ClaimVerdict(BaseModel):
    verdict: Literal["supported", "partial", "unsupported"]
    note: str = ""
    field_issues: list[str] = []


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " [...]"


def _context(node_id: str, by_id: dict[str, Node]) -> str:
    """The evidence node with its neighbours in reading order."""
    node = by_id.get(node_id)
    if node is None:
        return f"[{node_id}] (missing)"
    parts = []
    for nid, label in ((node.prev, "BEFORE"), (node_id, "EVIDENCE BLOCK"), (node.next, "AFTER")):
        n = by_id.get(nid) if nid else None
        if n is None or n.type == "section":
            continue
        parts.append(f"--- {label} ---\n{_clip(render_node(n), MAX_NODE_CHARS)}")
    return "\n".join(parts)


def build_prompt(claim: Claim, paper: Paper, by_id: dict[str, Node]) -> str:
    fields = {
        "population": claim.dataset_or_population, "sample size": claim.sample_size,
        "metric": claim.metric, "comparison": claim.comparison, "conditions": claim.conditions,
        "own finding": claim.own_finding,
    }
    field_text = "\n".join(f"- {k}: {v}" for k, v in fields.items() if v not in ("", None))
    evidence = []
    for i, ev in enumerate(claim.evidence, start=1):
        cell = f" (table row {ev.table_cell.row}, column {ev.table_cell.col})" if ev.table_cell else ""
        reading = (f"\nESTIMATED figure reading by a vision model (not the authors' words, may be wrong): "
                   f"{ev.figure_reading}") if ev.figure_reading else ""
        evidence.append(f"Evidence {i}: quote{cell}: \"{ev.quote}\"{reading}\n{_context(ev.node_id, by_id)}")
    abstract = _clip(paper.abstract, MAX_ABSTRACT_CHARS)
    return (
        f"Paper: {paper.title}\nAbstract (for the study setup only): {abstract}\n\n"
        f"CLAIM: {claim.claim}\nRecorded fields:\n{field_text or '- (none)'}\n\n"
        + "\n\n".join(evidence)
        + "\n\nGive your verdict."
    )


def apply_verdict(claim: Claim, v: ClaimVerdict) -> Claim:
    notes = list(claim.check_notes) + [f"verifier field issue: {f}" for f in v.field_issues]
    update: dict = {"verdict": v.verdict, "verifier_note": v.note.strip(), "check_notes": notes}
    if v.verdict == "unsupported":
        update.update(status="rejected", rejection_reason=f"verifier: {v.note.strip() or 'evidence does not support the claim'}")
    else:
        update["status"] = "kept"
    return claim.model_copy(update=update)


def verify_claims(llm: LLM, claims: list[Claim], papers: dict[str, Paper],
                  nodes_by_paper: dict[str, list[Node]], workers: int = 6, log=print) -> list[Claim]:
    """Verify every pending claim. Claims already rejected by code checks are left as they are.
    If the verifier call fails, the claim stays "pending" and is not used by the writer."""
    by_paper = {pid: {n.node_id: n for n in ns} for pid, ns in nodes_by_paper.items()}

    def work(c: Claim) -> Claim:
        if c.status != "pending":
            return c
        try:
            prompt = build_prompt(c, papers[c.paper_id], by_paper.get(c.paper_id, {}))
            v = llm.call_json("verify", SYSTEM, prompt, ClaimVerdict, step="verify_claims", max_tokens=1_500)
            return apply_verdict(c, v)
        except Exception as e:  # report, keep going
            log(f"{c.claim_id}: verifier failed: {e}")
            return c.model_copy(update={"check_notes": c.check_notes + [f"verifier failed: {str(e)[:200]}"]})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, claims))
