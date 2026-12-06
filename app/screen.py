"""Screening (architecture section 2): title + abstract -> keep / maybe / drop, with a reason.

Uses the cheap screening model, one call per candidate, in parallel.
Then selection picks the papers to read: kept papers first (most sub-questions
covered, then most cited), only those with full text we can parse, and the
`maybe` group is reopened if too few kept papers parse.
"""
from __future__ import annotations

import re
from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, model_validator

from app.corpus import PaperRef, parse_ref
from app.llm import LLM, LLMError
from app.schemas import Node, Paper, SubQuestion
from app.search import Candidate
from app.text import normalize_for_match
from app.verify.quote_check import MIN_QUOTE_CHARS, quote_in_text
from app.prompts import load_prompt

MAX_ABSTRACT_CHARS = 2_500

SYSTEM = load_prompt("screen")


class ScreenResult(BaseModel):
    label: Literal["keep", "maybe", "drop"]
    reason: str
    evidence_quote: str = ""
    question_ids: list[str] = []
    study_type: str = ""


MIN_RUN_WORDS = 6


def near_verbatim(quote: str, text: str, min_words: int = MIN_RUN_WORDS) -> bool:
    """True if the quote shares a run of min_words consecutive words with the text (or is wholly in it).
    Screening needs grounding, not exactness: "Mixtral outperforms..." for "it outperforms..." is fine,
    an invented "directly compares X and Y" is not."""
    if len(quote.strip()) < MIN_QUOTE_CHARS:
        return False
    if quote_in_text(quote, text):
        return True
    qw = normalize_for_match(quote).split()
    tw = normalize_for_match(text).split()
    need = min(min_words, len(qw))
    grams = {tuple(tw[i:i + need]) for i in range(len(tw) - need + 1)}
    return any(tuple(qw[i:i + need]) in grams for i in range(len(qw) - need + 1))


def grounded(r: ScreenResult, c: Candidate) -> ScreenResult:
    """Code check: a keep must quote words that are really in the title or abstract.
    Otherwise its reason may be invented, so it becomes maybe."""
    if r.label != "keep":
        return r
    q = r.evidence_quote.strip()
    if near_verbatim(q, f"{c.title}. {c.abstract}"):
        return r
    why = "no quote given" if not q else "quoted words not found in the abstract"
    return r.model_copy(update={"label": "maybe", "reason": f"{r.reason} [downgraded from keep: {why}]"})


def build_prompt(topic: str, questions: list[SubQuestion], c: Candidate) -> str:
    qs = "\n".join(f"{q.question_id}: {q.text}" for q in questions)
    abstract = c.abstract[:MAX_ABSTRACT_CHARS] or "(no abstract available)"
    meta = ", ".join(str(x) for x in (c.year, c.venue) if x)
    return (f"Topic: {topic}\nSub-questions:\n{qs}\n\nPaper: {c.title}" + (f" ({meta})" if meta else "")
            + f"\nAbstract: {abstract}\n\nScreen it.")


SCREEN_WORKERS = 16  # Bedrock calls in flight; each takes 1-3 s, so throughput is what matters


def screen_all(llm: LLM, topic: str, questions: list[SubQuestion], cands: list[Candidate],
               workers: int = SCREEN_WORKERS, log=print, role: str = "screen", step: str = "screen") -> list[Candidate]:
    work = _screener(llm, topic, questions, role, step)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(work, cands))
    counts = {k: sum(c.screen_label == k for c in out) for k in ("keep", "maybe", "drop")}
    log(f"  {counts['keep']} keep, {counts['maybe']} maybe, {counts['drop']} drop")
    return out


def _screener(llm: LLM, topic: str, questions: list[SubQuestion], role: str = "screen", step: str = "screen"):
    """A function that screens one candidate with one model."""
    qids = {q.question_id for q in questions}

    def work(c: Candidate) -> Candidate:
        if not c.abstract.strip():
            # Nothing to judge: keep it visible as `maybe` rather than silently dropping it.
            return c.model_copy(update={"screen_label": "maybe", "screen_reason": "no abstract to screen"})
        text = f"{c.title}. {c.abstract}"

        class Checked(ScreenResult):
            # A keep whose quote is not in the abstract goes back to the model with the error first.
            @model_validator(mode="after")
            def _quote_in_abstract(self) -> Self:
                q = self.evidence_quote.strip()
                if self.label == "keep" and not near_verbatim(q, text):
                    raise ValueError("for keep, evidence_quote must be words copied exactly from the title or "
                                     f"abstract; {q!r} is not in it. Copy a phrase exactly, or change the label.")
                return self

        try:
            try:
                r = llm.call_json(role, SYSTEM, build_prompt(topic, questions, c), Checked,
                                  step=step, max_tokens=500 if role == "screen" else 1_500)
            except LLMError as e:
                if "evidence_quote" not in str(e):
                    raise
                # Still no real quote after re-asking: keep the decision visible, but only as maybe.
                r = ScreenResult(label="keep", reason="model kept it but could not quote the abstract")
            r = grounded(r, c)
            ids = [i for i in r.question_ids if i in qids]
            return c.model_copy(update={"screen_label": r.label, "screen_reason": r.reason.strip(),
                                        "question_ids": [] if r.label == "drop" else ids,
                                        "study_type": r.study_type.strip()})
        except Exception as e:
            return c.model_copy(update={"screen_label": "maybe", "screen_reason": f"screening failed: {str(e)[:150]}"})

    return work


def two_stage_one(llm: LLM, topic: str, questions: list[SubQuestion]):
    """Both screening stages for one candidate, back to back: the cheap model, then (for keep and
    maybe) the stronger model, whose label is final. Used to screen papers as search returns them."""
    first = _screener(llm, topic, questions)
    second = _screener(llm, topic, questions, role="verify", step="screen_strict")

    def work(c: Candidate) -> Candidate:
        a = first(c)
        if a.screen_label not in ("keep", "maybe") or not c.abstract.strip():
            return a
        b = second(c)
        return b.model_copy(update={"screen_reason": f"{b.screen_reason} (stage 1: {a.screen_label})"})
    return work


class StreamScreener:
    """Screens candidates while search is still running.

    feed(hits) is called with each batch of search results. A paper is screened once, the first
    time it arrives with an abstract (another source may return it again later; those copies are
    merged afterwards). finish(merged) waits for the screening, attaches each result to the
    merged candidate it belongs to, and screens anything still unscreened (rare: papers whose
    abstract only arrived in a merged copy)."""

    def __init__(self, llm: LLM, topic: str, questions: list[SubQuestion], workers: int = SCREEN_WORKERS):
        self.work = two_stage_one(llm, topic, questions)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.futures: list = []
        self.seen: set[str] = set()

    @staticmethod
    def keys(c: Candidate) -> set[str]:
        out = {f"t:{re.sub(r'[^a-z0-9]+', ' ', c.title.lower()).strip()}"}
        if c.arxiv_id:
            out.add(f"a:{c.arxiv_id}")
        if c.doi:
            out.add(f"d:{c.doi}")
        if c.pmcid:
            out.add(f"p:{c.pmcid}")
        return out

    def feed(self, hits: list[Candidate]) -> None:
        for h in hits:
            ks = self.keys(h)
            if not h.abstract.strip() or ks & self.seen:
                continue
            self.seen |= ks
            self.futures.append(self.pool.submit(self.work, h))

    def finish(self, merged: list[Candidate], log=print) -> list[Candidate]:
        results = [f.result() for f in self.futures]
        self.pool.shutdown(wait=True)
        index = {k: i for i, c in enumerate(merged) for k in self.keys(c)}
        fields = ("screen_label", "screen_reason", "question_ids", "study_type")
        out = list(merged)
        done: set[int] = set()
        for r in results:
            i = next((index[k] for k in self.keys(r) if k in index), None)
            if i is not None and i not in done:
                done.add(i)
                out[i] = out[i].model_copy(update={f: getattr(r, f) for f in fields})
        rest = [i for i in range(len(out)) if i not in done]
        if rest:
            with ThreadPoolExecutor(max_workers=SCREEN_WORKERS) as pool:
                for i, c in zip(rest, pool.map(self.work, [out[i] for i in rest])):
                    out[i] = c
        counts = {k: sum(c.screen_label == k for c in out) for k in ("keep", "maybe", "drop")}
        log(f"  screened {len(out)} papers while searching: {counts['keep']} keep, {counts['maybe']} maybe, "
            f"{counts['drop']} drop")
        return out


def screen_two_stage(llm: LLM, topic: str, questions: list[SubQuestion], cands: list[Candidate],
                     log=print) -> list[Candidate]:
    """Stage 1: the cheap model screens everything. Stage 2: a stronger model re-screens only the
    keep and maybe papers, where the cheap model was seen to be too generous; its label is final.
    Both stages run per paper back to back, all papers in parallel, so stage 2 of early papers
    overlaps stage 1 of later ones."""
    work = two_stage_one(llm, topic, questions)
    with ThreadPoolExecutor(max_workers=SCREEN_WORKERS) as pool:
        out = list(pool.map(work, cands))
    counts = {k: sum(c.screen_label == k for c in out) for k in ("keep", "maybe", "drop")}
    log(f"  {len(cands)} papers ({llm.settings.model_for('screen')}, then {llm.settings.model_for('verify')} on "
        f"keep/maybe): {counts['keep']} keep, {counts['maybe']} maybe, {counts['drop']} drop")
    return out


# ------------------------------------------------------------------ selection

def importance(c: Candidate) -> tuple:
    """Central papers first: cited by more kept papers, then found by more queries, then cited more overall."""
    return (-c.cited_in_set, -len(c.query_ids), -(c.citations or 0))


def selection_order(cands: list[Candidate], min_keep: int) -> list[Candidate]:
    """Kept papers by importance; `maybe` papers only if too few kept papers are parseable."""
    keep = sorted([c for c in cands if c.screen_label == "keep" and c.parseable], key=importance)
    maybe = sorted([c for c in cands if c.screen_label == "maybe" and c.parseable and c.question_ids], key=importance)
    return keep + (maybe if len(keep) < min_keep else [])


COVERAGE_TRIES = 3   # candidates tried per sub-question before giving up on covering it
PREFETCH_WORKERS = 4
RELEVANT = 2         # rerank score (0-3) from which a paper counts as answering a sub-question
SCORE_WEIGHT = 5     # one rerank point is worth being cited by 5 more kept papers


def _meta(c: Candidate) -> dict:
    """Metadata search already has; passing it saves a request to the slow arXiv API per paper."""
    return {"title": c.title, "authors": c.authors, "year": c.year, "doi": c.doi, "abstract": c.abstract,
            "venue": c.venue, "publication_status": c.publication_status}


def _ref(c: Candidate, pid: str) -> PaperRef:
    return (PaperRef(paper_id=pid, source="arxiv", id=c.arxiv_id) if c.arxiv_id
            else PaperRef(paper_id=pid, source="pmc", id=c.pmcid or ""))


def prefetch(cands: list[Candidate], raw_dir: Path) -> None:
    """Download full texts in parallel into the raw cache; parsing then needs no network. Each host
    paces itself, so arXiv HTML, ar5iv and PMC downloads overlap. Failures are left for parse time."""
    from app.parse.fetch import fetch_arxiv, fetch_pmc  # noqa: PLC0415

    def one(c: Candidate) -> None:
        try:
            if c.arxiv_id:
                fetch_arxiv(c.arxiv_id, raw_dir, meta=_meta(c))
            elif c.pmcid:
                fetch_pmc(c.pmcid, raw_dir)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=PREFETCH_WORKERS) as pool:
        list(pool.map(one, cands))


def facet_picks(cands: list[Candidate], scores: dict[str, list[int]], n: int, max_papers: int,
                try_pick) -> list[tuple[Candidate, int]]:
    """Round-robin over sub-questions using rerank scores.

    Round r: each sub-question that has fewer than r selected papers answering it picks its best
    remaining paper (score, then cited by kept papers, then citations). A sub-question with no paper
    scoring >= RELEVANT gets no slot, so a weak sub-question cannot take a slot from a central paper of
    another one. A paper answering several sub-questions counts for all of them. try_pick(c) parses
    and returns False on failure, and the next candidate is tried."""
    # Rank by score and centrality together: the reranker judges from abstracts alone and sometimes
    # rates a paper that merely uses a method (Mistral for GQA) above the paper that introduced a
    # related one (multi-query attention, cited by twice as many kept papers).
    def key(f: int):
        return lambda c: (-(SCORE_WEIGHT * scores[c.key][f] + c.cited_in_set), -(c.citations or 0),
                          -len(c.query_ids))

    lists = [sorted([c for c in cands if c.key in scores and scores[c.key][f] >= RELEVANT], key=key(f))
             for f in range(n)]
    order = sorted(range(n), key=lambda f: key(f)(lists[f][0]) if lists[f] else (1,))
    picked: list[tuple[Candidate, int]] = []
    done: set[str] = set()
    cover = [0] * n
    rnd = 1
    while len(picked) < max_papers:
        progressed = False
        for f in order:
            if len(picked) >= max_papers or cover[f] >= rnd:
                continue
            for c in lists[f]:
                if c.key in done:
                    continue
                done.add(c.key)
                if try_pick(c):
                    picked.append((c, f))
                    for g in range(n):
                        cover[g] += scores[c.key][g] >= RELEVANT
                    progressed = True
                    break
        if not progressed:
            break
        rnd += 1
    return picked


def select_and_parse(cands: list[Candidate], raw_dir: Path, max_papers: int, min_keep: int,
                     log=print, question_ids: list[str] | None = None,
                     scores: dict[str, list[int]] | None = None,
                     ) -> tuple[list[Paper], dict[str, list[Node]], list[Candidate]]:
    """Fetch and parse candidates until max_papers parse well enough.

    With rerank `scores` (one 0-3 score per sub-question per paper): round-robin over sub-questions
    (facet_picks). Without: one paper per sub-question from screening's links, then by importance.
    Likely picks are downloaded in parallel first.
    Returns papers, their nodes, and the candidates with selection results filled in."""
    # A rerun must not inherit the last run's picks (the score would count them as selected).
    cands = [c.model_copy(update={"selected_as": None}) if c.selected_as else c for c in cands]
    by_key = {c.key: c for c in cands}
    papers: list[Paper] = []
    nodes: dict[str, list[Node]] = {}
    qids = question_ids or []

    def parse(c: Candidate, why: str) -> bool:
        pid = f"P{len(papers) + 1:02d}"
        ref = _ref(c, pid)
        try:
            paper, ns, _ = parse_ref(raw_dir, ref, screen_label=c.screen_label or "keep",
                                     screen_reason=c.screen_reason, meta=_meta(c))
        except Exception as e:
            by_key[c.key] = c.model_copy(update={"parse_quality": "not_parsed", "parse_note": str(e)[:200]})
            log(f"  skip {ref.source}:{ref.id} ({c.screen_label}): {str(e)[:100]}")
            return False
        if paper.parse_quality == "poor":
            by_key[c.key] = c.model_copy(update={"parse_quality": "poor", "parse_note": "parse too poor to read"})
            log(f"  skip {ref.source}:{ref.id}: parse too poor")
            return False
        paper = paper.model_copy(update={"study_type": c.study_type or None})
        papers.append(paper)
        nodes[pid] = ns
        by_key[c.key] = c.model_copy(update={"selected_as": pid, "parse_quality": paper.parse_quality})
        cited = f", cited by {c.cited_in_set} kept papers" if c.cited_in_set else ""
        log(f"  {pid} {ref.source}:{ref.id} ({c.screen_label}, {paper.parse_quality}; {why}{cited}) {paper.title[:60]}")
        return True

    if scores:
        # Dropped papers are eligible only if the reranker is sure (3) and kept papers cite them:
        # screening judged them against the first plan's sub-questions, which may have drifted.
        eligible = [c for c in cands if c.parseable and c.key in scores
                    and (c.screen_label != "drop" or (max(scores[c.key]) >= 3 and c.cited_in_set > 0))]
        n = len(next(iter(scores.values())))
        dry = facet_picks(eligible, scores, n, max_papers + 3, lambda c: True)
        prefetch([c for c, _ in dry], raw_dir)
        facet_picks(eligible, scores, n, max_papers,
                    lambda c: parse(c, "covers " + ", ".join(qids[g] if g < len(qids) else f"#{g + 1}"
                                                             for g in range(n) if scores[c.key][g] >= RELEVANT)))
        return papers, nodes, [by_key[c.key] for c in cands]

    order = selection_order(cands, min_keep)
    plan: list[tuple[Candidate, str]] = []  # (candidate, why)
    for qid in qids:
        for c in [c for c in order if qid in c.question_ids][:COVERAGE_TRIES]:
            plan.append((c, f"covers {qid}"))
    plan += [(c, "importance") for c in order]
    prefetch(list({c.key: c for c, _ in plan}.values())[:max_papers + 3], raw_dir)
    tried: set[str] = set()
    covered: set[str] = set()
    for c, why in plan:
        if len(papers) >= max_papers:
            break
        if c.key in tried or (why.startswith("covers") and why.split()[1] in covered):
            continue  # already tried, or this sub-question already has a selected paper
        tried.add(c.key)
        if parse(c, why):
            covered.update(c.question_ids)
    return papers, nodes, [by_key[c.key] for c in cands]
