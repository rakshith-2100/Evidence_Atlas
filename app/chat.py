"""Chat with the article (phase 7): ask, dig deeper, and rewrite, with the same guarantees as the page.

A reader's message is routed to one action:

  question    answered from the kept claims (and the concept explanations); every answer sentence
              cites claims and is checked by the sentence verifier, unsupported ones are cut.
              If the claims fall short, the papers' own passages are searched (BM25) and read for that
              question; new claims are quote-checked and verified before they are used. If that is still
              not enough, a deep dive (new papers) is offered, never started without a yes.
  style/focus the designer re-plans and the writer rewrites with the reader's request; full check.
  edit        the writer changes only what is asked; only changed units are checked again.
  add_answer  the last answer becomes a section (already verified).
  deep_dive   scripts/chat.py runs a scout for the question, reads and verifies the best new paper.
  undo        the previous version.

This module has the pure parts; scripts/chat.py holds the session, versions and the local server.
"""
from __future__ import annotations

import re
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from app.compare import claim_line
from app.llm import LLM
from app.prompts import load_prompt
from app.read_whole import SYSTEM as READ_SYSTEM
from app.read_whole import ExtractionResult, _Counter, build_prompt as read_prompt, finalize
from app.retrieval.index import BM25, index_text, tokenize
from app.schemas import (Article, Claim, Concept, HeadingBlock, Node, Paper, ParagraphBlock, Sentence,
                         SubQuestion)
from app.tracing import Pool as ThreadPoolExecutor
from app.verify.claim_verifier import verify_claims
from app.verify.sentence_verifier import SentenceCheck, check_and_fix, check_units
from app.write import (LAYOUT, MAX_OUTPUT_TOKENS, SYSTEM as WRITE_SYSTEM, _ID_IN_TEXT, Unit, checked_article_model,
                       units)

ROUTE_SYSTEM = load_prompt("chat_route")
ANSWER_SYSTEM = load_prompt("chat_answer")
EDIT_SYSTEM = load_prompt("chat_edit")
CHAT_QID = "Q99"         # question_id of claims found for a reader's question (not a planned sub-question)
PASSAGES = 10            # passages read when the claims fall short
HISTORY_TURNS = 4

IntentKind = Literal["question", "style", "edit", "focus", "add_answer", "deep_dive", "undo", "other"]
_YES = re.compile(r"^\s*(yes|yeah|yep|sure|ok(ay)?|go( ahead)?|do it|please( do)?|search( for (them|it|papers))?)\b",
                  re.I)
_UNDO = re.compile(r"^\s*(undo|go back|revert|previous version)\W*$", re.I)
_ADD = re.compile(r"^\s*(add|put|include) (that|this|it|the (last )?answer)\b.*(page|article)?", re.I)


class Intent(BaseModel):
    kind: IntentKind
    instruction: str = Field(default="", description="the request restated in one self-contained sentence")
    reply: str = Field(default="", description="only for kind other")


def route(llm: LLM, message: str, history: list[dict], offer: str | None) -> Intent:
    """Code shortcuts first (a yes to an offer, undo, add), then the model."""
    if offer and _YES.match(message):
        return Intent(kind="deep_dive", instruction=offer)
    if _UNDO.match(message):
        return Intent(kind="undo")
    if _ADD.match(message):
        return Intent(kind="add_answer")
    recent = "\n".join(f"{m['role']}: {m.get('text', '')[:300]}" for m in history[-HISTORY_TURNS * 2:])
    prompt = (f"Conversation so far:\n{recent or '(none)'}\n\n"
              f"Pending offer to search for new papers about: {offer or 'none'}\n\nMessage: {message}")
    return llm.call_json("agent", ROUTE_SYSTEM, prompt, Intent, step="chat_route", max_tokens=400)


# ------------------------------------------------------------------ answers

class Answer(BaseModel):
    covered: Literal["yes", "partly", "no"]
    sentences: list[Sentence] = []
    missing: str = ""


def answer_prompt(question: str, claims: list[Claim], concepts: list[Concept], history: list[dict]) -> str:
    recent = "\n".join(f"{m['role']}: {m.get('text', '')[:300]}" for m in history[-HISTORY_TURNS * 2:])
    parts = ["Verified claims:", *[claim_line(c) for c in claims]]
    if concepts:
        parts += ["", "Concept explanations (from the papers):", *[f"{c.term}: {c.explanation}" for c in concepts]]
    if recent:
        parts += ["", "Conversation so far:", recent]
    parts += ["", f"Question: {question}", "", "Answer now."]
    return "\n".join(parts)


def answer_question(llm: LLM, question: str, claims: list[Claim], concepts: list[Concept], audience: str,
                    history: list[dict]) -> tuple[Answer, list[SentenceCheck]]:
    """An answer whose every sentence passed the sentence verifier (unsupported ones are cut)."""
    kept = {c.claim_id: c for c in claims if c.status == "kept"}

    class Checked(Answer):
        @model_validator(mode="after")
        def _ids(self) -> Self:
            problems = []
            for s in self.sentences:
                bad = [c for c in s.claim_ids if c not in kept]
                if bad:
                    problems.append(f"unknown claim IDs {bad}")
                if _ID_IN_TEXT.search(s.text):
                    problems.append(f"an ID is written in the text: {s.text[:60]!r}")
            if self.covered != "no" and not any(s.claim_ids for s in self.sentences):
                problems.append("an answer that covers the question must cite claims")
            if problems:
                raise ValueError("; ".join(problems))
            return self

    ans = llm.call_json("write", ANSWER_SYSTEM.format(audience=audience),
                        answer_prompt(question, list(kept.values()), concepts, history), Checked,
                        step="chat_answer", max_tokens=2_000, temperature=0.2)
    items, prev = [], ""
    for i, s in enumerate(ans.sentences, 1):
        items.append(Unit(f"A{i}", s.kind, s.text, list(s.claim_ids), prev))
        prev = s.text
    checks = check_units(llm, items, kept, round_no=0) if items else []
    ok = {c.ref for c in checks if c.verdict == "supported"}
    sentences = [s for i, s in enumerate(ans.sentences, 1) if f"A{i}" in ok]
    covered = ans.covered if any(s.claim_ids for s in sentences) else "no"
    return Answer(covered=covered, sentences=sentences if covered != "no" else [], missing=ans.missing), checks


# ------------------------------------------------------------------ look deeper in the same papers

def search_passages(query: str, nodes_by_paper: dict[str, list[Node]], k: int = PASSAGES) -> list[Node]:
    nodes = [n for ns in nodes_by_paper.values() for n in ns
             if n.type in ("paragraph", "abstract", "table", "caption") and n.text]
    if not nodes:
        return []
    scores = BM25([tokenize(index_text(n)) for n in nodes]).scores(tokenize(query))
    order = sorted(range(len(nodes)), key=lambda i: -scores[i])
    return [nodes[i] for i in order[:k] if scores[i] > 0]


def read_passages(llm: LLM, question: str, passages: list[Node], papers: dict[str, Paper],
                  nodes_by_paper: dict[str, list[Node]], first_id: int, log=print) -> list[Claim]:
    """Read the passages for the reader's question, like the whole-paper reader reads a paper; every new
    claim is quote-checked in code and verified before it can be used."""
    q = SubQuestion(question_id=CHAT_QID, text=question)
    by_paper: dict[str, list[Node]] = {}
    for n in passages:
        by_paper.setdefault(n.paper_id, []).append(n)

    def work(pid: str):
        result = llm.call_json("agent", READ_SYSTEM, read_prompt(papers[pid], by_paper[pid], [q]),
                               ExtractionResult, step="chat_read", max_tokens=3_000)
        return pid, result.claims

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(work, [p for p in by_paper if p in papers]))
    counter = _Counter(first_id)
    new: list[Claim] = []
    for pid, extracted in results:
        new += finalize(extracted, pid, nodes_by_paper[pid], {CHAT_QID}, counter)
    checked = verify_claims(llm, new, papers, nodes_by_paper, log=log)
    log(f"  read {len(passages)} passages from {len(by_paper)} papers: {len(checked)} claims, "
        f"{sum(c.status == 'kept' for c in checked)} kept after verification")
    return checked


# ------------------------------------------------------------------ edits

def edit_article(llm: LLM, article: Article, instruction: str, claims: list[Claim], gap_ids: set[str],
                 concepts: list[Concept], figures: list, audience: str, dropped: list[dict] | None = None) -> Article:
    """The writer changes only what the reader asked; code checks run as for a fresh article."""
    kept = {c.claim_id: c for c in claims if c.status == "kept"}
    attempt: list[dict] = []
    schema = checked_article_model(kept, gap_ids, attempt, {c.concept_id for c in concepts},
                                   {f.node_id for f in figures})
    parts = ["Claims you may cite:", *[claim_line(c) for c in kept.values()]]
    if concepts:
        parts += ["", "Concepts (by ID in a concepts block):", *[f"[{c.concept_id}] {c.term}" for c in concepts]]
    if figures:
        parts += ["", "Figures (by ID in a figure block):", *[f"[{f.node_id}] {f.caption[:160]}" for f in figures]]
    if gap_ids:
        parts += ["", f"Gap IDs (only in a gaps block): {', '.join(sorted(gap_ids))}"]
    parts += ["", "Current article:", article.model_dump_json(), "", f"Reader's request: {instruction}",
              "", "Return the whole edited article now."]
    system = WRITE_SYSTEM.format(audience=audience) + "\n" + LAYOUT + "\n" + EDIT_SYSTEM
    out = llm.call_json("write", system, "\n".join(parts), schema, step="chat_edit",
                        max_tokens=MAX_OUTPUT_TOKENS, temperature=0.2)
    if dropped is not None:
        dropped.extend(attempt)
    return Article.model_validate(out.model_dump())


def _key(text: str, claim_ids: list[str]) -> tuple:
    return text.strip(), tuple(sorted(claim_ids))


def check_changed(llm: LLM, article: Article, kept: dict[str, Claim], previous: list[SentenceCheck],
                  log=print) -> tuple[Article, list[SentenceCheck], list[SentenceCheck], list[SentenceCheck]]:
    """Check only units whose text or citations changed; units the verifier already passed keep their
    verdict. Returns (final article, new checks, cut, final checks for the receipt)."""
    passed = {_key(c.text, c.claim_ids) for c in previous if c.verdict == "supported"}

    def check(items: list[Unit], round_no: int) -> list[SentenceCheck]:
        todo = [u for u in items if _key(u.text, u.claim_ids) not in passed]
        fresh = {c.ref: c for c in check_units(llm, todo, kept, round_no=round_no)} if todo else {}
        return [fresh.get(u.ref) or SentenceCheck(round=round_no, ref=u.ref, kind=u.kind, text=u.text,
                                                  claim_ids=u.claim_ids, verdict="supported") for u in items]

    first = check(units(article), 0)
    changed = sum(1 for u in units(article) if _key(u.text, u.claim_ids) not in passed)
    log(f"  {changed} of {len(first)} units are new or changed; checking only those")
    final, history, cut = check_and_fix(llm, article, kept, initial=first, log=log)
    passed |= {_key(c.text, c.claim_ids) for c in first + history if c.verdict == "supported"}
    final_checks = check(units(final), 99)
    return final, first + history, cut, final_checks


def add_answer(article: Article, title: str, sentences: list[Sentence]) -> Article:
    """The answer becomes a section, placed before the gaps section (or at the end)."""
    blocks = list(article.blocks)
    at = len(blocks)
    gaps = next((i for i, b in enumerate(blocks) if b.type == "gaps"), None)
    if gaps is not None:
        heads = [i for i, b in enumerate(blocks[:gaps]) if b.type == "heading"]
        at = heads[-1] if heads else gaps
    title = title.strip().rstrip(".")
    title = title[0].upper() + title[1:] if title else "From the conversation"
    new = [HeadingBlock(text=title[:120]), ParagraphBlock(sentences=sentences)]
    return article.model_copy(update={"blocks": blocks[:at] + new + blocks[at:]})
