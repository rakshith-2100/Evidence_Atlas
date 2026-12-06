"""The design step (phase 6): the layout agent plans the article before the writer writes it.

It sees what is available - verified claims, comparisons, gaps, concept explanations, and the figures of
the selected papers (with whether their licence lets us show them) - and returns a plan: sections, and for
each the blocks (paragraph, concepts, figure, table, key number, debate, gaps) and the IDs they will use.
Its know-how is the article-design skill (app/design_skills/article-design/SKILL.md). Code checks every
ID in the plan; the writer then follows it, and every sentence, cell and number is still verified.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from app.compare import claim_line, paper_label
from app.licence import paper_licence, reuse_allowed
from app.llm import LLM
from app.prompts import load_prompt
from app.schemas import Claim, ClaimGroup, Concept, Gap, Node, Paper, SubQuestion

SKILL_PATH = Path(__file__).parent / "design_skills" / "article-design" / "SKILL.md"
DESIGN_SYSTEM = load_prompt("design")
MAX_FIGURES_LISTED = 12
OTHER_FIGURES_PER_PAPER = 2

BlockKind = Literal["paragraph", "short_answer", "concepts", "figure", "table", "key_number", "debate", "gaps"]


def design_skill() -> str:
    """The skill text without its front matter."""
    text = SKILL_PATH.read_text(encoding="utf-8")
    return re.sub(r"^---.*?---\s*", "", text, flags=re.S)


class FigureAsset(BaseModel):
    node_id: str
    paper_id: str
    caption: str
    image_url: str | None
    cited_by: list[str] = []      # kept claims whose evidence is this figure or a passage pointing to it
    may_show: bool = False        # licence allows embedding
    licence: str = ""


def figure_assets(claims: list[Claim], papers: dict[str, Paper], nodes_by_paper: dict[str, list[Node]],
                  raw_dir: Path) -> list[FigureAsset]:
    """Figures worth offering: those the kept claims rest on (directly, or via a passage that points to
    them) first, then a couple more per cited paper."""
    kept = [c for c in claims if c.status == "kept"]
    used_papers = sorted({c.paper_id for c in kept})
    by_id = {n.node_id: n for ns in nodes_by_paper.values() for n in ns}
    cites: dict[str, set[str]] = {}
    for c in kept:
        for e in c.evidence:
            n = by_id.get(e.node_id)
            if n is None:
                continue
            targets = [n.node_id] if n.type == "figure" else [t for t in n.links if t.split("/")[-1].startswith("fig")]
            for t in targets:
                cites.setdefault(t, set()).add(c.claim_id)
    licences = {pid: paper_licence(papers[pid], raw_dir) for pid in used_papers if pid in papers}
    out: list[FigureAsset] = []
    for pid in used_papers:
        figs = [n for n in nodes_by_paper.get(pid, []) if n.type == "figure" and n.text]
        chosen = [n for n in figs if n.node_id in cites] + [n for n in figs if n.node_id not in cites][:OTHER_FIGURES_PER_PAPER]
        for n in chosen:
            lic = licences.get(pid, "")
            out.append(FigureAsset(node_id=n.node_id, paper_id=pid, caption=n.text[:400], image_url=n.image_url,
                                   cited_by=sorted(cites.get(n.node_id, set())),
                                   may_show=bool(n.image_url) and reuse_allowed(lic), licence=lic))
    out.sort(key=lambda f: (not f.cited_by, not f.may_show))
    return out[:MAX_FIGURES_LISTED]


class PlannedBlock(BaseModel):
    kind: BlockKind
    about: str = Field(description="what this block says or shows, in a few words")
    refs: list[str] = Field(default=[], description="the claim, concept (D..), figure (P../fig..) or gap (G..) IDs it uses")


class PlannedSection(BaseModel):
    heading: str = Field(description="empty for the opening (hook and short answer)")
    blocks: list[PlannedBlock] = Field(min_length=1)


class ArticlePlan(BaseModel):
    title: str
    sections: list[PlannedSection] = Field(min_length=3)


def plan_problems(plan: ArticlePlan, kept: set[str], concepts: set[str], figures: set[str], gaps: set[str],
                  claim_paper: dict[str, str] | None = None) -> list[str]:
    problems = []
    for s in plan.sections:
        for b in s.blocks:
            if b.kind != "debate":
                continue
            sides = [r for r in b.refs if r in kept]
            if len(sides) != 2:
                problems.append(f"debate '{b.about[:40]}' must name exactly two claim IDs")
            elif claim_paper and claim_paper.get(sides[0]) == claim_paper.get(sides[1]):
                problems.append(f"debate {sides[0]} vs {sides[1]}: both claims are from the same paper; "
                                "a debate needs claims from two different papers, else use a paragraph")
    kinds = [b.kind for s in plan.sections for b in s.blocks]
    known = kept | concepts | figures | gaps
    for s in plan.sections:
        for b in s.blocks:
            bad = [r for r in b.refs if r not in known]
            if bad:
                problems.append(f"{b.kind} block '{b.about[:40]}': unknown IDs {bad}")
            if b.kind == "figure" and not any(r in figures for r in b.refs):
                problems.append(f"figure block '{b.about[:40]}' must name one figure ID from the list")
            if b.kind in ("table", "key_number") and not any(r in kept for r in b.refs):
                problems.append(f"{b.kind} block '{b.about[:40]}' must list the claim IDs it rests on")
    if "short_answer" not in kinds:
        problems.append("the plan needs a short_answer block")
    if concepts and "concepts" not in kinds:
        problems.append("concept explanations exist: plan a concepts block before the findings that need them")
    if gaps and "gaps" not in kinds:
        problems.append("open gaps exist: plan a gaps block")
    if kinds.count("figure") > 3 or kinds.count("key_number") > 2:
        problems.append("at most 3 figures and 2 key numbers")
    return problems


def build_prompt(topic: str, audience: str, questions: list[SubQuestion], claims: list[Claim],
                 groups: list[ClaimGroup], gaps: list[Gap], concepts: list[Concept], figures: list[FigureAsset],
                 papers: dict[str, Paper]) -> str:
    used = sorted({c.paper_id for c in claims})
    parts = [f"Topic: {topic}", f"Reader: {audience}", "", "Papers:",
             *[paper_label(papers[p]) for p in used if p in papers], ""]
    for q in questions:
        qc = [c for c in claims if c.question_id == q.question_id]
        parts += [f"Question {q.question_id}: {q.text}", *([claim_line(c) for c in qc] or ["(no verified claims)"]), ""]
    other = [c for c in claims if c.question_id not in {q.question_id for q in questions}]
    if other:
        parts += ["Other verified claims (found for questions the reader asked):", *map(claim_line, other), ""]
    if groups:
        parts.append("Comparisons:")
        parts += [f"[{g.group_id}] {g.label}: {', '.join(g.claim_ids)}"
                  + (f" | differences: {', '.join(g.differences)}" if g.differences else "") for g in groups]
        parts.append("")
    parts.append("Concept explanations (fixed text, from the papers):")
    parts += [f"[{c.concept_id}] {c.term}: {c.explanation}" for c in concepts] or ["(none)"]
    parts += ["", "Figures available:"]
    parts += [f"[{f.node_id}] {'may be shown' if f.may_show else 'link only (licence)'}"
              + (f"; claims resting on it: {', '.join(f.cited_by)}" if f.cited_by else "")
              + f" | caption: {f.caption[:220]}" for f in figures] or ["(none)"]
    parts += ["", "Open gaps:"]
    parts += [f"[{g.gap_id}] ({g.question_id}) {g.description}" for g in gaps] or ["(none)"]
    parts += ["", "Plan the article now."]
    return "\n".join(parts)


def plan_article(llm: LLM, topic: str, audience: str, questions: list[SubQuestion], claims: list[Claim],
                 groups: list[ClaimGroup], gaps: list[Gap], concepts: list[Concept], figures: list[FigureAsset],
                 papers: dict[str, Paper], instruction: str = "") -> ArticlePlan:
    """`instruction`: a reader's request from the chat (another voice, length, reader or focus)."""
    kept = {c.claim_id for c in claims if c.status == "kept"}
    ids = (kept, {c.concept_id for c in concepts}, {f.node_id for f in figures}, {g.gap_id for g in gaps})
    claim_paper = {c.claim_id: c.paper_id for c in claims}

    class Checked(ArticlePlan):
        @model_validator(mode="after")
        def _ids(self) -> Self:
            problems = plan_problems(self, *ids, claim_paper=claim_paper)
            if problems:
                raise ValueError("; ".join(problems))
            return self

    system = DESIGN_SYSTEM.format(audience=audience) + "\n\n" + design_skill()
    prompt = build_prompt(topic, audience, questions, [c for c in claims if c.status == "kept"], groups, gaps,
                          concepts, figures, papers)
    if instruction:
        prompt = prompt.replace("Plan the article now.",
                                f"The reader asked for this version: {instruction}\nPlan the article for that "
                                "request, using only what is listed above (for a new focus, leave out what does "
                                "not fit it). Plan the article now.")
    plan = llm.call_json("agent", system, prompt, Checked, step="design", max_tokens=4_000)
    return ArticlePlan.model_validate(plan.model_dump())


def plan_text(plan: ArticlePlan) -> str:
    """The plan as the writer reads it."""
    lines = [f"Title: {plan.title}"]
    for i, s in enumerate(plan.sections, 1):
        lines.append(f"Section {i}: {s.heading or '(opening, no heading)'}")
        for b in s.blocks:
            lines.append(f"  - {b.kind}: {b.about}" + (f" [{', '.join(b.refs)}]" if b.refs else ""))
    return "\n".join(lines)
