"""Whole-paper reader: the phase 1 baseline (architecture section 2, routing rule).

Each paper is shown to the extraction model in full (split by top-level
sections only if it is too long), as numbered blocks. The model returns
claims with node IDs and exact quotes; code then checks every quote.
Produces the same Claim records the agentic RAG path will produce later.
"""
from __future__ import annotations

import json
import re
from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.llm import LLM
from app.schemas import Claim, Evidence, Node, Paper, SubQuestion, TableCell
from app.verify.quote_check import check_evidence
from app.prompts import load_prompt

_LABEL_PREFIX = re.compile(r"^\s*(?:R\d+\s*:\s*)?(?:C\d+\s+)")  # "C2 69.9%" -> "69.9%" (our table labels)

MAX_INPUT_TOKENS = 60_000  # per call; longer papers are read in section groups
MAX_OUTPUT_TOKENS = 8_000

SYSTEM = load_prompt("read_whole")


class ExtractedEvidence(BaseModel):
    node_id: str
    quote: str
    evidence_type: Literal["text", "table", "figure"] = "text"
    table_cell: TableCell | None = None


class ExtractedClaim(BaseModel):
    question_id: str
    claim: str
    evidence: list[ExtractedEvidence] = Field(min_length=1)
    dataset_or_population: str = ""
    sample_size: int | None = None
    metric: str = ""
    comparison: str = ""
    conditions: str = ""
    own_finding: bool = True


class ExtractionResult(BaseModel):
    claims: list[ExtractedClaim] = []
    not_addressed: list[str] = []


# ------------------------------------------------------------------ prompt

def render_node(node: Node) -> str:
    head = f"[{node.node_id}] {node.type.upper()} ({node.path})"
    if node.type == "table" and node.table is not None:
        t = node.table
        lines = [head, t.caption]
        if t.headers:
            lines.append("columns: " + " | ".join(f"C{i} {h}" for i, h in enumerate(t.headers)))
        for r, row in enumerate(t.rows):
            lines.append(f"R{r}: " + " | ".join(f"C{c} {v}" for c, v in enumerate(row)))
        lines.extend(t.footnotes)
        return "\n".join(l for l in lines if l)
    return f"{head}\n{node.text}"


def _section_groups(nodes: list[Node], budget: int) -> list[list[Node]]:
    """Split a long paper into groups of whole top-level sections; each group gets the abstract."""
    content = [n for n in nodes if n.type != "section"]
    abstract = [n for n in content if n.type == "abstract"]
    by_top: dict[str, list[Node]] = {}
    for n in content:
        if n.type == "abstract":
            continue
        top = n.node_id.split("/")[1].split(".")[0]  # "s3.2" -> "s3", "table2" -> "table2"
        by_top.setdefault(top, []).append(n)

    groups: list[list[Node]] = []
    current: list[Node] = []
    used = sum(n.token_count for n in abstract)
    for chunk in by_top.values():
        size = sum(n.token_count for n in chunk)
        if current and used + size > budget:
            groups.append(abstract + current)
            current, used = [], sum(n.token_count for n in abstract)
        current.extend(chunk)
        used += size
    if current or not groups:
        groups.append(abstract + current)
    return groups


def build_prompt(paper: Paper, nodes: list[Node], questions: list[SubQuestion], part: str = "") -> str:
    qs = "\n".join(
        f"{q.question_id}: {q.text}" + (f" (useful fields: {', '.join(q.needed_fields)})" if q.needed_fields else "")
        for q in questions
    )
    year = f" ({paper.year})" if paper.year else ""
    blocks = "\n\n".join(render_node(n) for n in nodes)
    return (
        f"Research questions:\n{qs}\n\n"
        f"Paper {paper.paper_id}: {paper.title}{year}{part}\n\n"
        f"=== PAPER BLOCKS START ===\n{blocks}\n=== PAPER BLOCKS END ===\n\n"
        "Extract the claims now."
    )


# ------------------------------------------------------------------ checks

def finalize(extracted: list[ExtractedClaim], paper_id: str, nodes: list[Node],
             question_ids: set[str], next_id) -> list[Claim]:
    """Turn model output into Claim records and run the code checks."""
    by_id = {n.node_id: n for n in nodes}
    claims: list[Claim] = []
    for ex in extracted:
        evidence: list[Evidence] = []
        notes: list[str] = []
        for ev in ex.evidence:
            node_id = ev.node_id.strip().strip("[]")
            if not node_id.startswith(paper_id + "/"):
                node_id = f"{paper_id}/{node_id.lstrip('/')}"
            cell = ev.table_cell if ev.evidence_type == "table" else None
            quote = _LABEL_PREFIX.sub("", ev.quote or "").strip() or "(empty)"
            item = Evidence(node_id=node_id, quote=quote, evidence_type=ev.evidence_type,
                            table_cell=cell)
            result = check_evidence(item, by_id)
            item.quote_checked = result.ok
            evidence.append(item)
            if not result.ok:
                notes.append(result.reason)

        passed = [e for e in evidence if e.quote_checked]
        status, reason = "pending", ""
        if ex.question_id not in question_ids:
            status, reason = "rejected", f"unknown question_id {ex.question_id!r}"
        elif not passed:
            status, reason = "rejected", "; ".join(notes) or "no checkable evidence"
        elif notes:
            notes = [f"dropped evidence: {n}" for n in notes]
            evidence = passed

        claims.append(Claim(
            claim_id=next_id(), question_id=ex.question_id, paper_id=paper_id, claim=ex.claim,
            evidence=evidence, dataset_or_population=ex.dataset_or_population,
            sample_size=ex.sample_size if (ex.sample_size or 0) >= 0 else None,
            metric=ex.metric, comparison=ex.comparison, conditions=ex.conditions,
            own_finding=ex.own_finding, status=status, rejection_reason=reason, check_notes=notes,
        ))
    return claims


# ------------------------------------------------------------------ run

class _Counter:
    def __init__(self, start: int = 1):
        self.n = start - 1

    def __call__(self) -> str:
        self.n += 1
        return f"C{self.n:03d}"


def read_paper(llm: LLM, paper: Paper, nodes: list[Node], questions: list[SubQuestion]) -> tuple[list[ExtractedClaim], list[str], int]:
    groups = _section_groups(nodes, MAX_INPUT_TOKENS)
    extracted: list[ExtractedClaim] = []
    not_addressed: set[str] | None = None
    for i, group in enumerate(groups, start=1):
        part = f" [part {i} of {len(groups)}]" if len(groups) > 1 else ""
        result = llm.call_json("agent", SYSTEM, build_prompt(paper, group, questions, part),
                               ExtractionResult, step="extract", max_tokens=MAX_OUTPUT_TOKENS)
        extracted.extend(result.claims)
        na = set(result.not_addressed)
        not_addressed = na if not_addressed is None else not_addressed & na  # unaddressed in every part
    return extracted, sorted(not_addressed or []), len(groups)


def read_all(llm: LLM, papers: list[Paper], nodes_by_paper: dict[str, list[Node]],
             questions: list[SubQuestion], workers: int = 2, log=print,
             first_id: int = 1, cache_dir: Path | None = None) -> tuple[list[Claim], dict]:
    """workers: parallel papers. 4 parallel long DeepSeek streams were seen to stall on Bedrock; 2 work.
    cache_dir: each paper's raw extraction is saved there as soon as it finishes and reused on a rerun,
    so a crash or hang does not lose papers that were already read."""
    readable = [p for p in papers if nodes_by_paper.get(p.paper_id)]
    question_ids = {q.question_id for q in questions}

    def work(p: Paper):
        path = cache_dir / f"{p.paper_id}.json" if cache_dir else None
        try:
            if path and path.exists():
                raw = json.loads(path.read_text(encoding="utf-8"))
                out = ([ExtractedClaim.model_validate(c) for c in raw["claims"]], raw["not_addressed"], raw["parts"])
                log(f"{p.paper_id}: using the saved extraction")
                return p, out, None
            out = read_paper(llm, p, nodes_by_paper[p.paper_id], questions)
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"claims": [c.model_dump() for c in out[0]], "not_addressed": out[1],
                                            "parts": out[2]}, ensure_ascii=False), encoding="utf-8")
            return p, out, None
        except Exception as e:  # report, do not hide
            return p, None, e

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(work, readable))

    counter = _Counter(first_id)
    claims: list[Claim] = []
    coverage: dict[str, dict] = {}
    for p in papers:
        if p not in readable:
            coverage[p.paper_id] = {"read": "not_read", "reason": p.screen_reason or "not parsed"}
    for p, out, err in results:  # paper order, so claim IDs are stable
        if err is not None or out is None:
            coverage[p.paper_id] = {"read": "failed", "reason": str(err)[:300]}
            log(f"{p.paper_id}: FAILED {err}")
            continue
        extracted, not_addressed, parts = out
        paper_claims = finalize(extracted, p.paper_id, nodes_by_paper[p.paper_id], question_ids, counter)
        claims.extend(paper_claims)
        rejected = sum(c.status == "rejected" for c in paper_claims)
        coverage[p.paper_id] = {
            "read": "full", "parts": parts, "claims": len(paper_claims), "rejected_by_checks": rejected,
            "not_addressed": not_addressed,
        }
        log(f"{p.paper_id}: {len(paper_claims)} claims, {rejected} failed the quote check"
            + (f" (read in {parts} parts)" if parts > 1 else ""))
    return claims, coverage
