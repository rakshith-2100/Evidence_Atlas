"""Scoring against a hand-labelled set (architecture section 10).

eval/topics/<name>/gold.json   claims a person listed by hand from the papers:
  [{"gold_id": "L1", "paper_id": "P01", "question_id": "Q1",
    "claim": "...", "quote": "key words copied from the paper", "caveat": false}]

- Recall: share of gold claims that the run found. A gold claim is found when a
  passing claim from the same paper quotes overlapping text. Optionally, a
  judge model (the verifier, a different family from the extractor) decides
  the remaining ones.
- Precision: needs a person. score writes a review sheet (CSV); mark the
  `correct` column y or n, then run score again.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from app.llm import LLM
from app.schemas import Claim, Record
from app.text import normalize_for_match


class GoldClaim(Record):
    gold_id: str
    paper_id: str
    question_id: str | None = None
    claim: str
    quote: str = Field(min_length=1)
    caveat: bool = False


def load_gold(path: Path) -> list[GoldClaim]:
    if not path.exists():
        return []
    return [GoldClaim.model_validate(g) for g in json.loads(path.read_text(encoding="utf-8"))]


def _words(text: str) -> list[str]:
    return [w.strip(".,;:()[]\"'") for w in normalize_for_match(text).split() if w.strip(".,;:()[]\"'")]


def quote_overlap(gold_quote: str, quote: str) -> float:
    """Share of the gold quote's words covered by the claim's quote (0..1)."""
    g, q = normalize_for_match(gold_quote), normalize_for_match(quote)
    if not g or not q:
        return 0.0
    if g in q:
        return 1.0
    if q in g:
        return len(q) / len(g)
    gw, qw = _words(gold_quote), set(_words(quote))
    return sum(w in qw for w in gw) / len(gw) if gw else 0.0


@dataclass
class Match:
    gold_id: str
    claim_id: str | None
    method: str  # "quote", "judge" or "none"
    overlap: float = 0.0


def match_by_quote(gold: list[GoldClaim], claims: list[Claim], threshold: float = 0.6) -> dict[str, Match]:
    out: dict[str, Match] = {}
    for g in gold:
        best = Match(g.gold_id, None, "none", 0.0)
        for c in claims:
            if c.paper_id != g.paper_id or c.status == "rejected":
                continue
            score = max(quote_overlap(g.quote, e.quote) for e in c.evidence)
            if score > best.overlap:
                best = Match(g.gold_id, c.claim_id, "quote" if score >= threshold else "none", score)
        if best.method == "none":
            best.claim_id = None
        out[g.gold_id] = best
    return out


class _JudgeAnswer(BaseModel):
    claim_id: str | None = None


def match_by_judge(llm: LLM, gold: GoldClaim, claims: list[Claim]) -> str | None:
    candidates = [c for c in claims if c.paper_id == gold.paper_id and c.status != "rejected"]
    if not candidates:
        return None
    listing = "\n".join(f"{c.claim_id}: {c.claim}" for c in candidates)
    prompt = (f"Reference finding: {gold.claim}\n\nCandidate claims:\n{listing}\n\n"
              "Which candidate states the same finding (same direction and substance; wording may differ)? "
              'Answer {"claim_id": "<id>"} or {"claim_id": null} if none does.')
    ans = llm.call_json("verify", "You compare research findings strictly.", prompt, _JudgeAnswer,
                        step="eval_judge", max_tokens=200)
    ids = {c.claim_id for c in candidates}
    return ans.claim_id if ans.claim_id in ids else None


# ------------------------------------------------------------------ review sheet

REVIEW_FIELDS = ["claim_id", "paper_id", "question_id", "status", "claim", "quotes", "matched_gold",
                 "correct", "note"]


def write_review_sheet(path: Path, claims: list[Claim], matches: dict[str, Match]) -> None:
    """Create or update the sheet, keeping any `correct`/`note` a person already filled in."""
    existing: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            existing = {row["claim_id"]: row for row in csv.DictReader(f)}
    by_claim: dict[str, list[str]] = {}
    for m in matches.values():
        if m.claim_id:
            by_claim.setdefault(m.claim_id, []).append(m.gold_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        for c in claims:
            if c.status == "rejected":
                continue
            prev = existing.get(c.claim_id, {})
            w.writerow({
                "claim_id": c.claim_id, "paper_id": c.paper_id, "question_id": c.question_id,
                "status": c.status, "claim": c.claim,
                "quotes": " || ".join(f"[{e.node_id}] {e.quote}" for e in c.evidence),
                "matched_gold": ",".join(by_claim.get(c.claim_id, [])),
                "correct": prev.get("correct", ""), "note": prev.get("note", ""),
            })


def read_review_marks(path: Path) -> dict[str, bool]:
    if not path.exists():
        return {}
    marks = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            v = (row.get("correct") or "").strip().lower()
            if v in ("y", "yes", "1", "true"):
                marks[row["claim_id"]] = True
            elif v in ("n", "no", "0", "false"):
                marks[row["claim_id"]] = False
    return marks


# ------------------------------------------------------------------ report

@dataclass
class Report:
    per_paper: dict[str, dict] = field(default_factory=dict)
    overall: dict = field(default_factory=dict)
    missed: list[dict] = field(default_factory=list)


def score(gold: list[GoldClaim], claims: list[Claim], matches: dict[str, Match],
          marks: dict[str, bool]) -> Report:
    report = Report()
    papers = sorted({g.paper_id for g in gold} | {c.paper_id for c in claims})
    for pid in papers:
        g = [x for x in gold if x.paper_id == pid]
        c = [x for x in claims if x.paper_id == pid]
        found = [x for x in g if matches[x.gold_id].claim_id]
        caveats = [x for x in g if x.caveat]
        passed = [x for x in c if x.status != "rejected"]
        marked = [marks[x.claim_id] for x in passed if x.claim_id in marks]
        report.per_paper[pid] = {
            "gold": len(g), "found": len(found),
            "recall": round(len(found) / len(g), 3) if g else None,
            "caveats": len(caveats),
            "missed_caveats": sum(1 for x in caveats if not matches[x.gold_id].claim_id),
            "extracted": len(c), "failed_quote_check": len(c) - len(passed),
            "reviewed": len(marked),
            "precision": round(sum(marked) / len(marked), 3) if marked else None,
        }
    all_found = sum(1 for g in gold if matches[g.gold_id].claim_id)
    passed = [c for c in claims if c.status != "rejected"]
    marked = [marks[c.claim_id] for c in passed if c.claim_id in marks]
    report.overall = {
        "gold": len(gold), "found": all_found,
        "recall": round(all_found / len(gold), 3) if gold else None,
        "found_by_quote": sum(m.method == "quote" for m in matches.values()),
        "found_by_judge": sum(m.method == "judge" for m in matches.values()),
        "missed_caveats": sum(1 for g in gold if g.caveat and not matches[g.gold_id].claim_id),
        "extracted": len(claims), "passed_quote_check": len(passed),
        "quote_check_pass_rate": round(len(passed) / len(claims), 3) if claims else None,
        "reviewed": len(marked), "unreviewed": len(passed) - len(marked),
        "precision": round(sum(marked) / len(marked), 3) if marked else None,
    }
    report.missed = [g.model_dump() for g in gold if not matches[g.gold_id].claim_id]
    return report
