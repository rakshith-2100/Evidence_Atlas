"""Sentence verifier and rewrite loop (architecture sections 2 and 6).

The verifier (a different family from the writer) checks every sentence of
the summary and article against only the claims it cites. Unsupported
sentences go back to the writer, at most MAX_ROUNDS times. Whatever is still
unsupported after that is removed and listed on the cutting room floor.
"""
from __future__ import annotations

from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace
from typing import Literal, Self

from pydantic import BaseModel, model_validator

from app.compare import claim_line
from app.llm import LLM, LLMError
from app.schemas import Article, Claim, Record
from app.write import Unit, replace_units, rewrite_sentences, transition_has_facts, units
from app.prompts import load_prompt

MAX_ROUNDS = 2  # "Rewrites per sentence: 2"
BATCH = 12

SYSTEM = load_prompt("sentence_verifier")


class SentenceVerdict(BaseModel):
    ref: str
    verdict: Literal["supported", "unsupported"]
    problem: str = ""


class SentenceVerdicts(BaseModel):
    verdicts: list[SentenceVerdict]


class SentenceCheck(Record):
    round: int
    ref: str
    kind: str
    text: str
    claim_ids: list[str]
    verdict: Literal["supported", "unsupported"]
    problem: str = ""


def _prompt(batch: list[Unit], kept: dict[str, Claim]) -> str:
    cited = sorted({c for u in batch for c in u.claim_ids})
    claims = "\n".join(claim_line(kept[c]) if c in kept else f"[{c}] (not a verified claim)" for c in cited)
    items = "\n\n".join(
        f"ref {u.ref} | kind {u.kind} | cites {', '.join(u.claim_ids) or 'nothing'}\n"
        f"previous sentence: {u.prev_text or '(start)'}\nSENTENCE: {u.text}"
        for u in batch
    )
    return f"Claims:\n{claims or '(none)'}\n\nSentences:\n\n{items}\n\nGive a verdict for every ref."


def check_units(llm: LLM, items: list[Unit], kept: dict[str, Claim], round_no: int,
                workers: int = 4) -> list[SentenceCheck]:
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]

    def work(batch: list[Unit]) -> list[SentenceCheck]:
        refs = {u.ref for u in batch}

        class Checked(SentenceVerdicts):
            @model_validator(mode="after")
            def _all_refs(self) -> Self:
                missing = refs - {v.ref for v in self.verdicts}
                if missing:
                    raise ValueError(f"missing verdicts for refs {sorted(missing)}")
                return self

        try:
            result = llm.call_json("verify", SYSTEM, _prompt(batch, kept), Checked,
                                   step="verify_sentences", max_tokens=3_000)
        except LLMError as e:
            # One malformed batch must not sink the whole check (it did on qkv-llm-auto: bad JSON 3 times).
            # Split and retry; a unit that still cannot be checked counts as unsupported, never as fine.
            if len(batch) > 1:
                half = len(batch) // 2
                return work(batch[:half]) + work(batch[half:])
            u = batch[0]
            return [SentenceCheck(round=round_no, ref=u.ref, kind=u.kind, text=u.text, claim_ids=u.claim_ids,
                                  verdict="unsupported", problem=f"the verifier could not check it: {str(e)[:120]}")]
        by_ref = {v.ref: v for v in result.verdicts}
        out = []
        for u in batch:
            v = by_ref[u.ref]
            # Code check first: a citation of a claim that is not kept can never be supported.
            unknown = [c for c in u.claim_ids if c not in kept]
            verdict, problem = v.verdict, v.problem.strip()
            if unknown:
                verdict, problem = "unsupported", f"cites claims that are not kept: {unknown}"
            elif u.kind == "transition" and transition_has_facts(u.text):
                verdict, problem = "unsupported", "a transition with numbers is a factual sentence without citations"
            out.append(SentenceCheck(round=round_no, ref=u.ref, kind=u.kind, text=u.text,
                                     claim_ids=u.claim_ids, verdict=verdict,
                                     problem=problem if verdict == "unsupported" else ""))
        return out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [c for part in pool.map(work, batches) for c in part]


def support_rate(checks: list[SentenceCheck]) -> float | None:
    return sum(c.verdict == "supported" for c in checks) / len(checks) if checks else None


def check_and_fix(llm: LLM, article: Article, kept: dict[str, Claim], max_rounds: int = MAX_ROUNDS,
                  log=print, initial: list[SentenceCheck] | None = None
                  ) -> tuple[Article, list[SentenceCheck], list[SentenceCheck]]:
    """Returns (final article, every check made, sentences cut because they stayed unsupported).
    `initial`: checks already made on this article, used instead of a new first pass."""
    checks = initial if initial is not None else check_units(llm, units(article), kept, round_no=0)
    history = [] if initial is not None else list(checks)
    bad = [c for c in checks if c.verdict == "unsupported"]
    if initial is None:
        log(f"  round 0: {len(checks) - len(bad)}/{len(checks)} sentences supported")

    for round_no in range(1, max_rounds + 1):
        if not bad:
            break
        by_ref = {u.ref: u for u in units(article)}
        flagged = [(by_ref[c.ref], c.problem) for c in bad if c.ref in by_ref]
        # Table cells and key numbers are not rewritten: a cell is emptied, a key number removed.
        rewritable = [(u, p) for u, p in flagged if u.rewritable]
        changes = rewrite_sentences(llm, rewritable, kept) if rewritable else {}
        changes.update({u.ref: None for u, _ in flagged if not u.rewritable})
        deleted = [r for r, s in changes.items() if s is None]
        replaced = {r: s for r, s in changes.items() if s is not None}
        # Check the replacements before applying them, so refs stay stable during the loop.
        trial = [Unit(r, s.kind, s.text, list(s.claim_ids), by_ref[r].prev_text) for r, s in replaced.items()]
        rechecks = check_units(llm, trial, kept, round_no=round_no) if trial else []
        history.extend(rechecks)
        ok = {c.ref for c in rechecks if c.verdict == "supported"}
        article = replace_units(article, {**{r: None for r in deleted}, **{r: replaced[r] for r in ok}})
        # Refs shift after deletions, so carry the remaining failures by text.
        still_bad_text = {by_ref[c.ref].text for c in bad if c.ref not in ok and c.ref not in deleted}
        new_units = units(article)
        prev_checks = {c.text: c for c in [*checks, *history]}
        bad = [prev_checks[u.text].model_copy(update={"ref": u.ref}) for u in new_units if u.text in still_bad_text]
        log(f"  round {round_no}: {len(ok)} fixed, {len(deleted)} deleted by the writer, {len(bad)} still unsupported")

    cut = list(bad)
    if cut:
        article = replace_units(article, {c.ref: None for c in cut})
    return article, history, cut
