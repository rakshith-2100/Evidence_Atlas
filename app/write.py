"""Writer (architecture section 7): kept claims, groups and gaps -> Article JSON.

The writer returns blocks, never HTML. Code checks every ID it uses: claims
must exist and be kept, debates must compare two different kept claims, gaps
must exist, and IDs must not leak into the prose. An invalid draft is sent
back with the problems (via call_json's re-ask loop).

Sentences are addressed by refs so the sentence verifier and the rewrite
loop can point at them:  S1.. = summary,  B3 = short answer in block 3,
B5.2 = sentence 2 of the paragraph in block 5.

Phase 6: with a design plan the writer may also use concepts, figure, table and key_number blocks.
Table cells (B4.r2.c1) and key numbers (B6) are checked like evidence sentences; a number in them must
appear in the cited claims (code check). Unsupported cells are emptied and key numbers removed, never
rewritten.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Self

from pydantic import BaseModel, model_validator

from app.compare import claim_line, paper_label
from app.llm import LLM
from app.schemas import (Article, Claim, ClaimGroup, Concept, ConceptsBlock, DebateBlock, FigureBlock, GapsBlock,
                         Gap, KeyNumberBlock, Paper, ParagraphBlock, Sentence, ShortAnswerBlock, SubQuestion,
                         TableBlock, TableCellText, TableRow)
from app.prompts import load_prompt

MAX_OUTPUT_TOKENS = 12_000
_ID_IN_TEXT = re.compile(r"\b[CGKD]\d{2,}\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")

SYSTEM = load_prompt("write")
STRUCTURE = load_prompt("write_structure")
LAYOUT = load_prompt("write_layout")

REWRITE_SYSTEM = load_prompt("rewrite")


# ------------------------------------------------------------------ units

@dataclass
class Unit:
    ref: str
    kind: str
    text: str
    claim_ids: list[str]
    prev_text: str = ""
    rewritable: bool = True  # table cells and key numbers are removed when unsupported, never rewritten


def units(article: Article) -> list[Unit]:
    """Every checkable unit, in reading order: sentences, plus table cells (B4.r2.c1) and key numbers (B6),
    which the sentence verifier checks like evidence sentences."""
    out: list[Unit] = []
    prev = ""
    for i, s in enumerate(article.summary, start=1):
        out.append(Unit(f"S{i}", s.kind, s.text, list(s.claim_ids), prev))
        prev = s.text
    prev = ""
    for b, block in enumerate(article.blocks):
        if isinstance(block, ShortAnswerBlock):
            out.append(Unit(f"B{b}", "interpretation", block.text, list(block.claim_ids), prev))
            prev = block.text
        elif isinstance(block, (ParagraphBlock, FigureBlock)):
            for j, s in enumerate(block.sentences, start=1):
                out.append(Unit(f"B{b}.{j}", s.kind, s.text, list(s.claim_ids), prev))
                prev = s.text
        elif isinstance(block, TableBlock):
            for r, row in enumerate(block.rows, start=1):
                for c, cell in enumerate(row.cells, start=1):
                    if cell.text.strip():
                        text = f"In \"{block.title}\": {row.label}, {block.columns[c - 1]}: {cell.text}"
                        out.append(Unit(f"B{b}.r{r}.c{c}", "evidence", text, list(cell.claim_ids), prev, False))
        elif isinstance(block, KeyNumberBlock):
            out.append(Unit(f"B{b}", "evidence", f"{block.value}: {block.label}", list(block.claim_ids), prev, False))
    return out


def replace_units(article: Article, changes: dict[str, Sentence | None]) -> Article:
    """Apply replacements (Sentence) and deletions (None) by ref. Empty blocks are dropped."""
    summary = []
    for i, s in enumerate(article.summary, start=1):
        new = changes.get(f"S{i}", s)
        if new is not None:
            summary.append(new)
    blocks = []
    for b, block in enumerate(article.blocks):
        if isinstance(block, ShortAnswerBlock):
            ref = f"B{b}"
            if ref in changes:
                new = changes[ref]
                if new is None or not new.claim_ids:
                    continue
                block = ShortAnswerBlock(text=new.text, claim_ids=new.claim_ids)
        elif isinstance(block, (ParagraphBlock, FigureBlock)):
            sentences = []
            for j, s in enumerate(block.sentences, start=1):
                new = changes.get(f"B{b}.{j}", s)
                if new is not None:
                    sentences.append(new)
            if not sentences:
                continue  # a figure nobody can say anything checked about is dropped too
            block = block.model_copy(update={"sentences": sentences})
        elif isinstance(block, TableBlock):
            rows = []
            for r, row in enumerate(block.rows, start=1):
                cells = [TableCellText() if f"B{b}.r{r}.c{c}" in changes else cell
                         for c, cell in enumerate(row.cells, start=1)]
                rows.append(TableRow(label=row.label, cells=cells))
            rows = [r for r in rows if any(c.text.strip() for c in r.cells)]
            keep_cols = [i for i in range(len(block.columns)) if any(r.cells[i].text.strip() for r in rows)]
            if len(rows) < 2 or not keep_cols:
                continue  # a table with one row left is not a comparison
            filled = sum(1 for r in rows for i in keep_cols if r.cells[i].text.strip())
            if filled < 0.5 * len(rows) * len(keep_cols):
                continue  # mostly "not reported" after cuts: the table misleads more than it shows
            rows = [TableRow(label=r.label, cells=[r.cells[i] for i in keep_cols]) for r in rows]
            block = block.model_copy(update={"rows": rows, "columns": [block.columns[i] for i in keep_cols]})
        elif isinstance(block, KeyNumberBlock) and f"B{b}" in changes:
            continue
        blocks.append(block)
    return Article(title=article.title, summary=summary, blocks=blocks)


# ------------------------------------------------------------------ code checks

def numbers_not_in_claims(text: str, claim_ids: list[str], kept: dict[str, Claim]) -> list[str]:
    """Numbers written in a table cell or key number that none of its claims (text or quotes) contains.
    A code check, because a wrong number in a table looks as authoritative as a right one."""
    source = " ".join(kept[c].claim + " " + " ".join(e.quote for e in kept[c].evidence)
                      for c in claim_ids if c in kept)
    have = {n.replace(",", "") for n in _NUMBER.findall(source)}
    return [n for n in _NUMBER.findall(text) if n.replace(",", "") not in have]


def visual_problems(article: Article, kept: dict[str, Claim], concept_ids: set[str], figure_ids: set[str]) -> list[str]:
    problems: list[str] = []
    for b in article.blocks:
        if isinstance(b, ConceptsBlock):
            bad = sorted(set(b.concept_ids) - concept_ids)
            if bad:
                problems.append(f"concepts block: unknown concept IDs {bad}")
        elif isinstance(b, FigureBlock):
            if b.node_id not in figure_ids:
                problems.append(f"figure {b.node_id!r} is not in the list of available figures")
        elif isinstance(b, TableBlock):
            low = [c.strip().lower() for c in b.columns]
            if b.row_header.strip().lower() in low:
                problems.append(f"table '{b.title}': the row label column '{b.row_header}' must not also be in "
                                "columns; cells[0] is the first column after the label")
            labelish = [col for col in b.columns if col.strip().lower() in ("metric", "task", "setting", "measure")]
            if labelish:
                problems.append(f"table '{b.title}': columns {labelish} hold labels, not results; put the metric "
                                "in the column heading instead")
            for row in b.rows:
                if row.cells and row.cells[0].text.strip().lower() == row.label.strip().lower():
                    problems.append(f"table '{b.title}', row {row.label}: the first cell repeats the row label "
                                    "(cells start after the label)")
                for col, cell in zip(b.columns, row.cells):
                    if cell.text.strip() and not cell.claim_ids:
                        problems.append(f"table '{b.title}', {row.label} / {col}: a filled cell needs claim_ids")
                    elif cell.claim_ids and not cell.text.strip():
                        problems.append(f"table '{b.title}', {row.label} / {col}: an empty cell cites claims")
                    missing = numbers_not_in_claims(cell.text, cell.claim_ids, kept)
                    if missing:
                        problems.append(f"table '{b.title}', {row.label} / {col}: numbers {missing} are not in "
                                        "its claims; copy values exactly as the claims state them")
        elif isinstance(b, KeyNumberBlock):
            missing = numbers_not_in_claims(b.value + " " + b.label, b.claim_ids, kept)
            if missing:
                problems.append(f"key number {b.value!r}: numbers {missing} are not in its claims")
    return problems


def article_problems(article: Article, kept: dict[str, Claim], gap_ids: set[str],
                     concept_ids: set[str] | None = None, figure_ids: set[str] | None = None) -> list[str]:
    problems: list[str] = visual_problems(article, kept, concept_ids or set(), figure_ids or set())
    debate_ids = {i for b in article.blocks if isinstance(b, DebateBlock) for i in (b.left, b.right)}
    bad_debate = sorted(debate_ids - set(kept))
    if bad_debate:
        problems.append("debate blocks: left and right must each be one claim ID like \"C014\" (the page "
                        f"shows the claim text itself); these are not claim IDs from the list: {bad_debate}")
    unknown = sorted(article.unknown_claim_ids(set(kept)) - set(bad_debate))
    if unknown:
        gap_like = [u for u in unknown if re.fullmatch(r"G\d+", u)]
        hint = " Gap IDs belong only in a gaps block." if gap_like else ""
        problems.append(f"claim_ids may only contain claim IDs from the list; not found: {unknown}.{hint}")
    if not any(isinstance(b, ShortAnswerBlock) for b in article.blocks):
        problems.append("needs a short_answer block")
    if not article.summary:
        problems.append("needs a summary of 3-5 sentences")
    for b in article.blocks:
        if isinstance(b, DebateBlock):
            if b.left == b.right:
                problems.append(f"debate compares {b.left} with itself")
            elif b.left in kept and b.right in kept and kept[b.left].paper_id == kept[b.right].paper_id:
                problems.append(f"debate {b.left} vs {b.right}: both claims are from the same paper")
        if isinstance(b, GapsBlock):
            bad = set(b.gap_ids) - gap_ids
            if bad:
                problems.append(f"unknown gap IDs: {sorted(bad)}")
    for u in units(article):
        if _ID_IN_TEXT.search(u.text):
            problems.append(f"an ID is written in the text: {u.text[:80]!r}")
    return problems


# Quantities, not names: "Llama 2" or "GPT-4" are fine in a transition, "21%", "2023" or "47 billion" are not.
_QUANTITY = re.compile(
    r"\d+(?:\.\d+)?\s*%|\b\d+\.\d+\b|\b(?:19|20)\d{2}\b"
    r"|\b\d+(?:\.\d+)?[\s-]*(?:billion|million|thousand|hundred|times|fold|percent|points?)\b"
    r"|\b\d+(?:\.\d+)?x\b",
    re.IGNORECASE,
)


def transition_has_facts(text: str) -> bool:
    """Code check for the clearest case of a factual 'transition': it states a quantity.
    The verifier judges the rest; this is checked per sentence, so the rewrite loop can fix it."""
    return bool(_QUANTITY.search(text))


def drop_uncited(data: Any, dropped: list[dict] | None = None) -> Any:
    """Remove evidence/interpretation sentences that cite no claim, before validation.
    They can never be traced, and writers kept producing them for gap-like statements; failing the
    whole article for that wasted every other sentence. Dropped ones go on the cutting room floor.
    Paragraphs left empty, and headings left with nothing under them, are removed too."""
    if not isinstance(data, dict):
        return data

    def keep(s: Any) -> bool:
        if isinstance(s, dict) and s.get("kind") in ("evidence", "interpretation") and not s.get("claim_ids"):
            if dropped is not None:
                dropped.append({"text": str(s.get("text", "")), "kind": s.get("kind"),
                                "problem": "cited no claim, so it could not be checked or traced"})
            return False
        return True

    def no_gap_ids(x: Any) -> Any:
        """Writers put gap IDs in claim_ids (3 attempts in a row on qkv-llm-auto). A gap is not evidence:
        remove them; a sentence left citing nothing is then dropped like any uncited sentence."""
        if isinstance(x, dict):
            return {k: ([i for i in v if not (isinstance(i, str) and re.fullmatch(r"G\d+", i))]
                        if k == "claim_ids" and isinstance(v, list) else no_gap_ids(v)) for k, v in x.items()}
        if isinstance(x, list):
            return [no_gap_ids(i) for i in x]
        return x

    data = no_gap_ids(dict(data))
    if isinstance(data.get("summary"), list):
        data["summary"] = [s for s in data["summary"] if keep(s)]
    if isinstance(data.get("blocks"), list):
        blocks = []
        for b in data["blocks"]:
            if (isinstance(b, dict) and b.get("type") in ("paragraph", "figure")
                    and isinstance(b.get("sentences"), list)):
                b = {**b, "sentences": [s for s in b["sentences"] if keep(s)]}
                if not b["sentences"]:
                    continue
            blocks.append(b)
        heading = lambda b: isinstance(b, dict) and b.get("type") == "heading"  # noqa: E731
        data["blocks"] = [b for i, b in enumerate(blocks)
                          if not (heading(b) and (i + 1 == len(blocks) or heading(blocks[i + 1])))]
    return data


def checked_article_model(kept: dict[str, Claim], gap_ids: set[str], dropped: list[dict] | None = None,
                          concept_ids: set[str] | None = None, figure_ids: set[str] | None = None) -> type[Article]:
    """An Article schema whose validation also runs the code checks, so call_json re-asks on failure."""
    class CheckedArticle(Article):
        @model_validator(mode="before")
        @classmethod
        def _drop_uncited(cls, data: Any) -> Any:
            if dropped is not None:
                dropped.clear()  # one validation = one attempt; only the accepted attempt's drops remain
            return drop_uncited(data, dropped)

        @model_validator(mode="after")
        def _code_checks(self) -> Self:
            problems = article_problems(self, kept, gap_ids, concept_ids, figure_ids)
            if problems:
                raise ValueError("; ".join(problems))
            return self
    return CheckedArticle


# ------------------------------------------------------------------ write

def build_prompt(topic: str, questions: list[SubQuestion], claims: list[Claim], groups: list[ClaimGroup],
                 gaps: list[Gap], papers: dict[str, Paper], concepts: list[Concept] | None = None,
                 figures: list[Any] | None = None, plan: str | None = None, instruction: str = "") -> str:
    used = sorted({c.paper_id for c in claims})
    parts = [f"Topic: {topic}", "",
             "Papers:", *[paper_label(papers[p]) for p in used if p in papers], ""]
    for q in questions:
        qc = [c for c in claims if c.question_id == q.question_id]
        parts.append(f"Question {q.question_id}: {q.text}")
        parts.extend([claim_line(c) for c in qc] or ["(no verified claims)"])
        parts.append("")
    known_q = {q.question_id for q in questions}
    other = [c for c in claims if c.question_id not in known_q]
    if other:  # claims found later, e.g. for a reader's question in the chat
        parts += ["Other verified claims (found for questions the reader asked):", *map(claim_line, other), ""]
    if groups:
        parts.append("Comparisons:")
        for g in groups:
            line = f"[{g.group_id}] {g.label}: {', '.join(g.claim_ids)}"
            if g.differences:
                line += f" | differences: {', '.join(g.differences)}"
            if g.interpretation:
                line += f" | possible reading (interpretation only): {g.interpretation}"
            parts.append(line)
        parts.append("")
    parts.append("Gaps:")
    parts.extend([f"[{g.gap_id}] ({g.question_id}) {g.description}" for g in gaps] or ["(none)"])
    if concepts:
        parts += ["", "Concept explanations (the page shows these; cite them only by ID in a concepts block):"]
        parts += [f"[{c.concept_id}] {c.term}: {c.explanation}" for c in concepts]
    if figures:
        parts += ["", "Figures (use only those the plan names):"]
        parts += [f"[{f.node_id}]" + (f" claims resting on it: {', '.join(f.cited_by)}" if f.cited_by else "")
                  + f" | caption: {f.caption[:220]}" for f in figures]
    if plan:
        parts += ["", "The designer's plan:", plan]
    if instruction:
        parts += ["", f"The reader asked for this version: {instruction}",
                  "Meet the request as far as the claims allow; the rules above still apply."]
    parts += ["", "Write the article now."]
    return "\n".join(parts)


def write_article(llm: LLM, topic: str, audience: str, questions: list[SubQuestion], claims: list[Claim],
                  groups: list[ClaimGroup], gaps: list[Gap], papers: dict[str, Paper],
                  dropped: list[dict] | None = None, plan: str | None = None,
                  concepts: list[Concept] | None = None, figures: list[Any] | None = None,
                  instruction: str = "") -> Article:
    """`dropped` (optional) receives the uncited sentences removed from the accepted draft.
    With a design `plan` (its text, from app.design.plan_text) the writer follows it and may use concepts,
    figure, table and key_number blocks; without one it uses the fixed structure."""
    kept = {c.claim_id: c for c in claims if c.status == "kept"}
    gaps = [g for g in gaps if g.status == "open"]
    concepts = [c for c in (concepts or []) if c.status == "kept"]
    figures = figures or []
    attempt: list[dict] = []
    schema = checked_article_model(kept, {g.gap_id for g in gaps}, attempt,
                                   {c.concept_id for c in concepts}, {f.node_id for f in figures})
    prompt = build_prompt(topic, questions, list(kept.values()), groups, gaps, papers, concepts, figures, plan,
                          instruction)
    system = SYSTEM.format(audience=audience) + "\n" + (LAYOUT if plan else STRUCTURE)
    article = llm.call_json("write", system, prompt, schema, step="write",
                            max_tokens=MAX_OUTPUT_TOKENS, temperature=0.3)
    if dropped is not None:
        dropped.extend(attempt)
    return Article.model_validate(article.model_dump())


# ------------------------------------------------------------------ rewrite

class SentenceFix(BaseModel):
    ref: str
    action: Literal["replace", "delete"]
    text: str = ""
    kind: Literal["evidence", "interpretation", "transition"] = "evidence"
    claim_ids: list[str] = []


class RewriteResult(BaseModel):
    fixes: list[SentenceFix]


def rewrite_sentences(llm: LLM, flagged: list[tuple[Unit, str]], kept: dict[str, Claim]) -> dict[str, Sentence | None]:
    """flagged: (unit, problem). Returns changes for replace_units. Refs the writer skips stay unchanged."""
    refs = {u.ref for u, _ in flagged}

    class CheckedRewrite(RewriteResult):
        @model_validator(mode="after")
        def _check(self) -> Self:
            problems = []
            missing = refs - {f.ref for f in self.fixes}
            if missing:
                problems.append(f"missing fixes for refs {sorted(missing)}")
            for f in self.fixes:
                if f.action == "replace":
                    bad = set(f.claim_ids) - set(kept)
                    if bad:
                        problems.append(f"{f.ref}: unknown claim IDs {sorted(bad)}")
                    if not f.text.strip():
                        problems.append(f"{f.ref}: replace needs text")
                    if f.kind != "transition" and not f.claim_ids:
                        problems.append(f"{f.ref}: {f.kind} sentences need claim_ids")
                    if _ID_IN_TEXT.search(f.text):
                        problems.append(f"{f.ref}: an ID is written in the text")
            if problems:
                raise ValueError("; ".join(problems))
            return self

    cited = sorted({cid for u, _ in flagged for cid in u.claim_ids if cid in kept})
    items = "\n\n".join(
        f"ref {u.ref} ({u.kind}), cites {', '.join(u.claim_ids) or 'nothing'}\n"
        f"previous sentence: {u.prev_text or '(start)'}\nsentence: {u.text}\nproblem: {problem}"
        for u, problem in flagged
    )
    prompt = ("Claims you may cite:\n" + "\n".join(claim_line(kept[c]) for c in cited)
              + f"\n\nSentences to fix:\n\n{items}\n\nReturn the fixes now.")
    result = llm.call_json("write", REWRITE_SYSTEM, prompt, CheckedRewrite, step="rewrite", max_tokens=4_000)
    changes: dict[str, Sentence | None] = {}
    for f in result.fixes:
        if f.ref not in refs:
            continue
        if f.action == "delete":
            changes[f.ref] = None
        else:
            ids = [] if f.kind == "transition" else f.claim_ids
            changes[f.ref] = Sentence(text=f.text.strip(), kind=f.kind, claim_ids=ids)
    return changes
