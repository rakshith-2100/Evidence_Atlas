"""Re-plan from the landscape, then rerank (search v2, step 1).

The first plan is written before any paper is seen, from the model's memory of the field, and it
drifts (for "QKV in LLMs" it planned around 2020-era efficient transformers and never mentioned
the KV cache). After the wide scan we know what the literature is actually about, so:

  replan: the lead model groups the most central kept papers into the topic's facets and writes
          one sub-question per facet. These become the topic's sub-questions for reading.
  rerank: every candidate worth considering is scored 0-3 against every facet, in parallel
          batches. Selection uses these scores (screen.facet_picks).

Reranking also re-judges central papers that screening dropped against the drifted first plan.
"""
from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, model_validator

from app.llm import LLM
from app.prompts import load_prompt
from app.schemas import SubQuestion
from app.search import Candidate
from app.tracing import Pool as ThreadPoolExecutor

REPLAN_SYSTEM = load_prompt("replan")
RERANK_SYSTEM = load_prompt("rerank")
LANDSCAPE = 40       # central kept papers shown to the re-planner
RERANK_BATCH = 10    # 20 papers x 6 sub-questions per call gave visibly careless scores
RERANK_WORKERS = 12
ABSTRACT_CHARS = 350    # for the re-planner's overview
RERANK_CHARS = 1_000    # the key sentence is often late in an abstract ("we propose multi-query attention")


def importance(c: Candidate) -> tuple:
    return (-c.cited_in_set, -len(c.query_ids), -(c.citations or 0))


def _line(i: int, c: Candidate, chars: int = ABSTRACT_CHARS) -> str:
    cited = f", cited by {c.cited_in_set} kept papers" if c.cited_in_set else ""
    abstract = " ".join(c.abstract.split())[:chars]
    return f"[{i}] {c.title} ({c.year or 'n.d.'}{cited}): {abstract}"


# ------------------------------------------------------------------ replan

class Facet(BaseModel):
    question: str
    needed_fields: list[str] = []
    papers: list[int] = Field(default=[], description="numbers of the papers listed that belong to this facet")


class Replan(BaseModel):
    facets: list[Facet] = Field(min_length=3, max_length=6)


def replan(llm: LLM, topic: str, cands: list[Candidate], log=print) -> tuple[list[SubQuestion], dict[str, list[str]]]:
    """Sub-questions from the central kept papers. Returns (sub-questions, {paper key: [question ids]})."""
    kept = sorted([c for c in cands if c.screen_label == "keep"], key=importance)[:LANDSCAPE]
    if len(kept) < 3:
        raise ValueError("too few kept papers to re-plan from")
    n = len(kept)

    class Checked(Replan):
        @model_validator(mode="after")
        def _papers(self) -> Self:
            for f in self.facets:
                bad = [p for p in f.papers if not 1 <= p <= n]
                if bad:
                    raise ValueError(f"paper numbers must be 1-{n}; got {bad}")
                if not f.papers:
                    raise ValueError(f"facet {f.question[:50]!r} lists no papers: every facet needs papers")
            return self

    prompt = (f"Topic: {topic}\n\nThe most central papers found (numbered):\n"
              + "\n".join(_line(i + 1, c) for i, c in enumerate(kept)) + "\n\nGroup them into facets now.")
    result = llm.call_json("agent", REPLAN_SYSTEM, prompt, Checked, step="replan", max_tokens=2_500)
    questions = [SubQuestion(question_id=f"Q{i + 1}", text=f.question.strip(), needed_fields=f.needed_fields)
                 for i, f in enumerate(result.facets)]
    # Every paper the re-planner saw gets an entry, even an empty one: leaving a paper out of a
    # facet (or out of all of them, as off-topic) is a judgement too.
    assigned: dict[str, list[str]] = {c.key: [] for c in kept}
    for q, f in zip(questions, result.facets):
        for p in f.papers:
            assigned.setdefault(kept[p - 1].key, []).append(q.question_id)
    for q, f in zip(questions, result.facets):
        log(f"  {q.question_id}: {q.text}  ({len(f.papers)} papers)")
    return questions, assigned


# ------------------------------------------------------------------ rerank

class PaperScores(BaseModel):
    n: int
    s: list[int]


class RerankResult(BaseModel):
    scores: list[PaperScores]


def rerank_pool(cands: list[Candidate], min_cited: int) -> list[Candidate]:
    """What is worth scoring: kept and maybe papers, plus central papers screening dropped (cited by
    at least min_cited kept papers), which the drifted first plan may have misjudged."""
    return [c for c in cands if c.abstract.strip() and (
        c.screen_label in ("keep", "maybe") or (c.screen_label == "drop" and c.cited_in_set >= min_cited))]


def rerank(llm: LLM, topic: str, questions: list[SubQuestion], pool: list[Candidate],
           log=print, assigned: dict[str, list[str]] | None = None) -> dict[str, list[int]]:
    """{paper key: [score 0-3 per sub-question]}, scored in parallel batches.
    `assigned` (from replan) overrides for the papers the re-planner saw side by side: a facet it put
    the paper in scores at least 2, one it did not scores at most 1. The reranker judges each abstract
    alone and rated BERT 3 on "the original formulation of attention"; the re-planner had put BERT under
    architectural variants."""
    k = len(questions)
    qtext = "\n".join(f"{i + 1}. {q.text}" for i, q in enumerate(questions))
    batches = [pool[i:i + RERANK_BATCH] for i in range(0, len(pool), RERANK_BATCH)]

    def work(batch: list[Candidate]) -> dict[str, list[int]]:
        m = len(batch)

        class Checked(RerankResult):
            @model_validator(mode="after")
            def _complete(self) -> Self:
                got = {p.n for p in self.scores}
                missing = sorted(set(range(1, m + 1)) - got)
                if missing:
                    raise ValueError(f"scores missing for papers {missing}")
                for p in self.scores:
                    if len(p.s) != k or any(not 0 <= x <= 3 for x in p.s):
                        raise ValueError(f"paper {p.n}: give exactly {k} scores, each 0-3")
                return self

        prompt = (f"Topic: {topic}\n\nSub-questions:\n{qtext}\n\nPapers:\n"
                  + "\n".join(_line(i + 1, c, RERANK_CHARS) for i, c in enumerate(batch))
                  + "\n\nScore every paper now.")
        try:
            r = llm.call_json("verify", RERANK_SYSTEM, prompt, Checked, step="rerank", max_tokens=1_500)
        except Exception as e:  # a failed batch scores 0: its papers are simply not selected
            log(f"  rerank batch failed: {str(e)[:120]}")
            return {c.key: [0] * k for c in batch}
        by_n = {p.n: p.s for p in r.scores}
        return {c.key: by_n[i + 1] for i, c in enumerate(batch)}

    scores: dict[str, list[int]] = {}
    with ThreadPoolExecutor(max_workers=RERANK_WORKERS) as ex:
        for part in ex.map(work, batches):
            scores.update(part)
    index = {q.question_id: i for i, q in enumerate(questions)}
    for key, qids in (assigned or {}).items():
        if key in scores:
            for qid, i in index.items():
                scores[key][i] = max(scores[key][i], 2) if qid in qids else min(scores[key][i], 1)
    per_q = [sum(1 for s in scores.values() if s[i] >= 2) for i in range(k)]
    log(f"  scored {len(scores)} papers against {k} sub-questions; relevant (>=2) per sub-question: "
        + ", ".join(f"Q{i + 1} {n}" for i, n in enumerate(per_q)))
    return scores
