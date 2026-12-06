"""Concepts the reader needs, explained only from the papers (phase 6).

A non-specialist cannot follow "grouped-query attention cuts the KV cache" without knowing what a KV
cache is. The writer may not use outside knowledge, so explanations come from the papers' own
background and method passages:

  1. pick_terms:  the lead model picks the 3-6 terms the verified claims depend on, basic ones first.
  2. candidates:  code finds the passages that use each term, preferring defining sentences and the
                  abstract, introduction, background and method sections.
  3. define:      the model picks the passage that defines the term, copies the defining words exactly,
                  and explains them in plain words using nothing else. Code checks the quote.
  4. verify:      the verifier checks each explanation against its passage, exactly as it checks claims.

A term no paper defines is dropped and listed on the cutting room floor: the page explains only as far
as the papers do.
"""
from __future__ import annotations

import re
from typing import Self

from pydantic import BaseModel, Field, model_validator

from app.compare import claim_line
from app.llm import LLM
from app.prompts import load_prompt
from app.schemas import Claim, Concept, Evidence, Node, Paper, SubQuestion
from app.tracing import Pool as ThreadPoolExecutor
from app.verify.claim_verifier import verify_claims
from app.verify.quote_check import quote_in_text

TERMS_SYSTEM = load_prompt("concept_terms")
DEFINE_SYSTEM = load_prompt("concept_define")
MAX_TERMS = 6
CANDIDATES = 6
PASSAGE_CHARS = 1_400
_DEFINING = re.compile(r"\b(is|are|refers? to|called|denotes?|defined as|we (call|term|propose|introduce)|"
                       r"consists? of|i\.e\.|known as)\b", re.I)
_EARLY = re.compile(r"abstract|introduction|background|preliminar|method|approach|overview|related", re.I)


class Term(BaseModel):
    term: str
    why: str = Field(description="which claims need it, in a few words")
    words: list[str] = Field(default=[], description="2-4 words or phrases a defining passage would contain")


class Terms(BaseModel):
    terms: list[Term] = Field(min_length=1, max_length=MAX_TERMS)


class Definition(BaseModel):
    found: bool = Field(description="false if no passage defines or explains the term")
    passage: int = Field(default=0, description="the number of the passage used")
    quote: str = Field(default="", description="the defining words, copied exactly from the passage")
    explanation: str = Field(default="", description="1-2 plain sentences that say only what the quote says")


def pick_terms(llm: LLM, topic: str, audience: str, questions: list[SubQuestion], claims: list[Claim]) -> list[Term]:
    prompt = (f"Topic: {topic}\nReader: {audience}\n\nSub-questions:\n"
              + "\n".join(f"{q.question_id}: {q.text}" for q in questions)
              + "\n\nVerified claims the article will use:\n" + "\n".join(claim_line(c) for c in claims[:80])
              + "\n\nPick the terms now.")
    return llm.call_json("agent", TERMS_SYSTEM, prompt, Terms, step="concept_terms", max_tokens=1_500).terms


def candidates(term: Term, nodes_by_paper: dict[str, list[Node]]) -> list[Node]:
    """Passages that mention the term, best first: defining phrasing, early sections, more mentions."""
    words = [w.lower() for w in [term.term, *term.words] if w.strip()]
    scored = []
    for ns in nodes_by_paper.values():
        for n in ns:
            if n.type not in ("paragraph", "abstract") or not n.text:
                continue
            low = n.text.lower()
            hits = sum(low.count(w) for w in words)
            if not hits or term.term.lower() not in low and hits < 2:
                continue
            score = hits + 3 * bool(_DEFINING.search(n.text)) + 2 * bool(_EARLY.search(n.path or n.type))
            scored.append((score, n))
    scored.sort(key=lambda x: -x[0])
    return [n for _, n in scored[:CANDIDATES]]


def define(llm: LLM, term: Term, passages: list[Node], papers: dict[str, Paper]) -> tuple[Node, Definition] | None:
    texts = [n.text[:PASSAGE_CHARS] for n in passages]

    class Checked(Definition):
        @model_validator(mode="after")
        def _quote(self) -> Self:
            if not self.found:
                return self
            if not 1 <= self.passage <= len(passages):
                raise ValueError(f"passage must be 1-{len(passages)}")
            if not self.quote.strip() or not quote_in_text(self.quote, texts[self.passage - 1]):
                raise ValueError("the quote is not in that passage: copy the words exactly")
            if not self.explanation.strip():
                raise ValueError("write the explanation")
            return self

    listing = "\n\n".join(f"[{i + 1}] {papers[n.paper_id].title if n.paper_id in papers else n.paper_id} "
                          f"- {n.path or n.type}\n{t}" for i, (n, t) in enumerate(zip(passages, texts)))
    prompt = f"Term: {term.term}\n\nPassages:\n{listing}\n\nDefine the term from one passage now."
    d = llm.call_json("agent", DEFINE_SYSTEM, prompt, Checked, step="concept_define", max_tokens=800)
    return (passages[d.passage - 1], d) if d.found else None


def build_concepts(llm: LLM, topic: str, audience: str, questions: list[SubQuestion], claims: list[Claim],
                   papers: dict[str, Paper], nodes_by_paper: dict[str, list[Node]],
                   log=print) -> tuple[list[Concept], list[dict]]:
    """Returns (concepts, dropped terms with the reason)."""
    kept = [c for c in claims if c.status == "kept"]
    terms = pick_terms(llm, topic, audience, questions, kept)
    log(f"  terms: {', '.join(t.term for t in terms)}")
    dropped: list[dict] = []

    def one(term: Term) -> tuple[Node, Definition] | str:
        passages = candidates(term, nodes_by_paper)
        if not passages:
            return "no paper in this set uses the term"
        try:
            got = define(llm, term, passages, papers)
        except Exception as e:
            return f"definition failed: {str(e)[:120]}"
        return got or "no passage in these papers defines it"

    with ThreadPoolExecutor(max_workers=MAX_TERMS) as ex:
        results = list(ex.map(one, terms))

    drafts: list[Concept] = []
    for term, r in zip(terms, results):
        if isinstance(r, str):
            dropped.append({"term": term.term, "problem": r})
            continue
        node, d = r
        drafts.append(Concept(concept_id=f"D{len(drafts) + 1:02d}", term=term.term, explanation=d.explanation.strip(),
                              paper_id=node.paper_id,
                              evidence=[Evidence(node_id=node.node_id, quote=d.quote.strip(), quote_checked=True)]))

    # The verifier checks explanations exactly like claims: as claims with temporary IDs.
    as_claims = [Claim(claim_id=f"C9{i:03d}", question_id="concepts", paper_id=c.paper_id, claim=c.explanation,
                       evidence=c.evidence) for i, c in enumerate(drafts)]
    checked = verify_claims(llm, as_claims, papers, nodes_by_paper, log=log)
    out: list[Concept] = []
    for c, v in zip(drafts, checked):
        c = c.model_copy(update={"status": v.status, "verdict": v.verdict, "verifier_note": v.verifier_note,
                                 "rejection_reason": v.rejection_reason})
        if c.status == "kept":
            out.append(c)
        else:
            dropped.append({"term": c.term, "problem": f"explanation not supported by its passage: "
                                                      f"{v.rejection_reason or v.verifier_note or 'not verified'}"})
    out = [c.model_copy(update={"concept_id": f"D{i + 1:02d}"}) for i, c in enumerate(out)]
    for c in out:
        log(f"  {c.concept_id} {c.term}: {c.explanation[:90]}")
    for d in dropped:
        log(f"  dropped {d['term']}: {d['problem'][:100]}")
    return out, dropped
