"""The retrieval agent's tools (architecture section 5).

One ToolBox per sub-question run. It holds what the agent has seen, searched
and saved, and code enforces the coverage rules when the agent calls finish.
Tools have no side effects beyond saving claims, notes and gaps: paper text is
data, so nothing a paper says can make a tool do anything else.

Every tool result is capped at about 2,000 tokens; long nodes and tables are paged.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from app.figures import view_figure
from app.llm import LLM
from app.read_whole import ExtractedClaim, ExtractedEvidence, finalize, render_node
from app.retrieval.index import Index
from app.schemas import Claim, Node, Paper, SubQuestion
from app.text import normalize_for_match, split_sentences

MAX_RESULT_CHARS = 6_000  # about 1,500 tokens per tool result (each result is resent on later turns)
HIT_CHARS = 600  # text shown per search hit; read_node gives the rest

RESULTS_PATH = re.compile(r"result|experiment|evaluat|finding|benchmark|performance|analys|comparison|ablation", re.I)
LIMITS_PATH = re.compile(r"limitation|discussion|conclusion|future work|threat|caveat|broader impact|ethic|safety", re.I)
LIMIT_QUERY = re.compile(r"limit|caveat|weakness|drawback|fail|risk|shortcoming", re.I)


# ------------------------------------------------------------------ tool inputs

class NoInput(BaseModel):
    pass


class PaperIn(BaseModel):
    paper_id: str = Field(description='paper ID, like "P01"')


class SearchIn(BaseModel):
    query: str = Field(description="what to look for, in words the paper would use")
    paper_id: str | None = Field(default=None, description="search inside one paper only")
    node_type: Literal["abstract", "paragraph", "table", "figure"] | None = None


class CounterIn(BaseModel):
    claim_id: str = Field(description='a saved claim ID, like "C012"')


class ReadNodeIn(BaseModel):
    node_id: str = Field(description='like "P01/s3.2/p1", "P01/s3" (a whole section) or "P01/abstract"')
    page: int = Field(default=1, ge=1)


class ExpandIn(BaseModel):
    node_id: str
    direction: Literal["prev", "next", "parent", "links"] = Field(
        description="prev/next: neighbouring passage; parent: the whole section; links: tables, figures or text it refers to")


class ReadTableIn(BaseModel):
    table_id: str = Field(description='like "P01/table2"')
    page: int = Field(default=1, ge=1)


class ViewFigureIn(BaseModel):
    figure_id: str = Field(description='like "P01/fig3"')
    question: str = Field(description="what you want to read off the figure")


class AgentClaim(BaseModel):
    paper_id: str = Field(description='the paper the evidence comes from, like "P01"')
    claim: str = Field(description="one finding in one plain sentence")
    evidence: list[ExtractedEvidence] = Field(min_length=1, description="node_id + exact quote; one item per node")
    dataset_or_population: str = ""
    sample_size: int | None = None
    metric: str = ""
    comparison: str = ""
    conditions: str = ""
    own_finding: bool = True


class SaveClaimsIn(BaseModel):
    claims: list[AgentClaim] = Field(min_length=1)


class TextIn(BaseModel):
    text: str


class NotRelevantIn(BaseModel):
    paper_id: str
    reason: str


class FinishIn(BaseModel):
    reason: str


TOOLS: dict[str, tuple[str, type[BaseModel]]] = {
    "list_papers": ("See the papers: ID, title, year, one line, and what you have covered so far.", NoInput),
    "get_outline": ("See one paper's tree: sections (with paragraph counts), tables and figures.", PaperIn),
    "search": ("Search passages (keywords + meaning). Returns top passages with node IDs. Use paper_id to "
               "search inside one paper, node_type to find tables or figures.", SearchIn),
    "search_counter_evidence": ("Find passages in OTHER papers on the same point as a saved claim, to check "
                                "for null, weaker or opposing results.", CounterIn),
    "read_node": ("Read a passage, table, figure caption or a whole section (paged).", ReadNodeIn),
    "expand": ("Read around a node: prev, next, parent section, or linked tables/figures/text.", ExpandIn),
    "read_table": ("Read a table with R (row) and C (column) numbers for table_cell (paged).", ReadTableIn),
    "view_figure": ("Ask a vision model what a figure shows. The answer is an ESTIMATE, never a quote.", ViewFigureIn),
    "save_claims": ("Save claims. Code checks every quote against the node; rejected claims come back with the "
                    "reason. You can only quote nodes you have read or seen in search results.", SaveClaimsIn),
    "save_note": ("Keep a short note; it is shown in every status (old tool results are dropped).", TextIn),
    "report_gap": ("Record evidence the question needs that these papers do not contain.", TextIn),
    "mark_not_relevant": ("Mark a paper as having nothing for this question, with the reason.", NotRelevantIn),
    "finish": ("End the run. Refused while coverage rules fail and budget remains.", FinishIn),
}
WRAP_UP_TOOLS = {"save_claims", "report_gap", "save_note", "finish"}


def langchain_tools(box: "ToolBox") -> list:
    """The tools as LangChain tools bound to one question's ToolBox. The JSON schema is only shown
    to the model: arguments reach box.execute unvalidated, which validates them and reports errors
    to the agent (and decodes lists sent as JSON strings)."""
    from langchain_core.tools import StructuredTool

    def bind(name: str):
        return lambda **kw: box.execute(name, kw)

    return [StructuredTool.from_function(func=bind(name), name=name, description=desc,
                                         args_schema=compact_schema(model.model_json_schema()))
            for name, (desc, model) in TOOLS.items() if name not in NOT_OFFERED]


# The paper list (with coverage) is in the collector's prompt and status already.
NOT_OFFERED = {"list_papers"}


def compact_schema(schema):
    """Drop Pydantic's auto-generated "title" keys: the model gets field names anyway, and the tool
    definitions are resent with every turn."""
    if isinstance(schema, dict):
        return {k: compact_schema(v) for k, v in schema.items()
                if not (k == "title" and isinstance(v, str))}
    if isinstance(schema, list):
        return [compact_schema(v) for v in schema]
    return schema


# ------------------------------------------------------------------ shared claim store

class ClaimStore:
    """Claims from all question runs; thread-safe, IDs C001... in save order."""

    def __init__(self, start: int = 1):
        self.claims: list[Claim] = []
        self._n = start - 1
        self._lock = threading.Lock()

    def add(self, claim: Claim) -> Claim:
        with self._lock:
            self._n += 1
            claim = claim.model_copy(update={"claim_id": f"C{self._n:03d}"})
            self.claims.append(claim)
            return claim

    def get(self, claim_id: str) -> Claim | None:
        with self._lock:
            return next((c for c in self.claims if c.claim_id == claim_id), None)


# ------------------------------------------------------------------ toolbox

@dataclass
class ToolBox:
    question: SubQuestion
    papers: list[Paper]
    nodes_by_paper: dict[str, list[Node]]
    index: Index
    store: ClaimStore
    llm: LLM
    raw_dir: Path
    log: Callable[[str], None] = print
    budget_left: Callable[[], bool] = lambda: True

    seen: set[str] = field(default_factory=set)
    searched_papers: set[str] = field(default_factory=set)
    paper_queries: list[tuple[str, str]] = field(default_factory=list)  # (paper_id, query)
    counter_searches: int = 0
    not_relevant: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    figure_readings: dict[str, str] = field(default_factory=dict)
    my_claims: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    finished: bool = False
    finish_reason: str = ""
    wrap_up: bool = False  # budget used up: only WRAP_UP_TOOLS work
    calls: list[dict] = field(default_factory=list)
    step: int = 0  # set by the loop
    read_at: dict[str, int] = field(default_factory=dict)  # node_id -> turn it was first read
    reads_since_save: int = 0

    def __post_init__(self):
        self.paper_by_id = {p.paper_id: p for p in self.papers}
        self.by_id = {n.node_id: n for ns in self.nodes_by_paper.values() for n in ns}
        self.readable = [p for p in self.papers if self.nodes_by_paper.get(p.paper_id)]

    # -------------------------------------------------------------- dispatch

    def execute(self, name: str, raw_input: dict, wrap_up: bool | None = None) -> str:
        out = self._run_tool(name, raw_input, self.wrap_up if wrap_up is None else wrap_up)
        out = out if len(out) <= MAX_RESULT_CHARS else out[:MAX_RESULT_CHARS] + "\n[cut at the 2,000-token limit]"
        self.calls.append({"tool": name, "input": _short(raw_input), "result": out.split("\n", 1)[0][:200]})
        return out

    def _run_tool(self, name: str, raw_input: dict, wrap_up: bool) -> str:
        if name not in TOOLS:
            return f"ERROR: unknown tool {name!r}. Tools: {', '.join(TOOLS)}"
        if wrap_up and name not in WRAP_UP_TOOLS:
            return "ERROR: the budget is used up. Only save_claims, report_gap and finish work now."
        try:
            args = TOOLS[name][1].model_validate(_decode_json_strings(raw_input or {}))
        except ValidationError as e:
            return f"ERROR: invalid input for {name}: {str(e)[:800]}"
        try:
            return getattr(self, f"t_{name}")(args)
        except Exception as e:  # a tool failure is reported to the agent, not raised
            return f"ERROR: {name} failed: {str(e)[:400]}"

    # -------------------------------------------------------------- helpers

    def _node(self, node_id: str) -> Node:
        node = self.by_id.get(node_id.strip().strip("[]"))
        if node is None:
            raise ValueError(f"no node {node_id!r}. Node IDs look like P01/s3.2/p1, P01/table2, P01/abstract.")
        return node

    def _paper(self, paper_id: str) -> Paper:
        p = self.paper_by_id.get(paper_id.strip())
        if p is None:
            raise ValueError(f"no paper {paper_id!r}. Papers: {', '.join(self.paper_by_id)}")
        return p

    def _children(self, section_id: str) -> list[Node]:
        """Content nodes under a section, in reading order."""
        nodes = self.nodes_by_paper.get(section_id.split("/")[0], [])
        prefix = section_id + "/"
        sub = section_id + "."
        out = []
        for n in nodes:
            if n.type == "section":
                continue
            p = n.parent or ""
            if p == section_id or p.startswith(prefix) or p.startswith(sub):
                out.append(n)
        return out

    def _pages(self, blocks: list[tuple[Node, str]], page: int) -> tuple[str, int]:
        """Pack rendered blocks into pages of MAX_RESULT_CHARS; long blocks split by lines."""
        limit = MAX_RESULT_CHARS - 300
        pages: list[list[tuple[Node, str]]] = [[]]
        size = 0
        for node, text in blocks:
            pieces = [text]
            if len(text) > limit:
                pieces, cur = [], ""
                for line in text.split("\n"):
                    if cur and len(cur) + len(line) + 1 > limit:
                        pieces.append(cur)
                        cur = ""
                    cur = f"{cur}\n{line}" if cur else line[:limit]
                if cur:
                    pieces.append(cur)
            for piece in pieces:
                if pages[-1] and size + len(piece) > limit:
                    pages.append([])
                    size = 0
                pages[-1].append((node, piece))
                size += len(piece) + 2
        total = len(pages)
        page = min(page, total)
        for node, _ in pages[page - 1]:
            self.seen.add(node.node_id)
        body = "\n\n".join(t for _, t in pages[page - 1])
        more = f"\n\n[page {page} of {total}: call again with page={page + 1} for more]" if page < total else ""
        return body + more, total

    def _status_line(self, p: Paper) -> str:
        pid = p.paper_id
        mine = [c for c in self.store.claims if c.claim_id in self.my_claims and c.paper_id == pid]
        seen = sum(1 for nid in self.seen if nid.startswith(pid + "/"))
        bits = [f"read/seen {seen} passages", f"{len(mine)} claims saved"]
        if pid in self.not_relevant:
            bits.append("marked not relevant")
        elif pid not in self.searched_papers:
            bits.append("not searched yet")
        return "; ".join(bits)

    # -------------------------------------------------------------- tools

    def t_list_papers(self, _: NoInput) -> str:
        lines = []
        for p in self.papers:
            if not self.nodes_by_paper.get(p.paper_id):
                lines.append(f"{p.paper_id}: {p.title} (not parsed: cannot be read)")
                continue
            first = split_sentences(p.abstract)[0][:220] if p.abstract else ""
            year = f" ({p.year})" if p.year else ""
            lines.append(f"{p.paper_id}{year}: {p.title}\n  {first}\n  [{self._status_line(p)}]")
        return "\n".join(lines)

    def t_get_outline(self, a: PaperIn) -> str:
        p = self._paper(a.paper_id)
        nodes = self.nodes_by_paper.get(p.paper_id, [])
        lines = [f"Outline of {p.paper_id}: {p.title}"]
        for n in nodes:
            short = n.node_id.split("/", 1)[1]
            if n.type == "abstract":
                lines.append(f"{n.node_id} [abstract] ~{n.token_count} tokens")
            elif n.type == "section":
                kids = [c for c in nodes if c.parent == n.node_id and c.type == "paragraph"]
                depth = short.count(".")
                toks = sum(c.token_count for c in self._children(n.node_id))
                lines.append(f"{'  ' * depth}{n.node_id} [section] {n.text or '(untitled)'} "
                             f"({len(kids)} paragraphs, ~{toks} tokens incl. subsections)")
            elif n.type in ("table", "figure"):
                cap = n.text.split("\n", 1)[0][:140]
                img = " [image available]" if n.image_url else ""
                lines.append(f"    {n.node_id} [{n.type}] {cap}{img}")
        return "\n".join(lines)

    def t_search(self, a: SearchIn) -> str:
        if a.paper_id:
            self._paper(a.paper_id)
            self.searched_papers.add(a.paper_id)
            self.paper_queries.append((a.paper_id, a.query))
        hits = self.index.search(a.query, paper_id=a.paper_id, node_type=a.node_type, k=5)
        if not hits:
            return f"No passages found for {a.query!r}."
        return f"Top {len(hits)} passages for {a.query!r}:\n\n" + self._show_hits(hits)

    def _show_hits(self, hits) -> str:
        out = []
        for h in hits:
            n = h.node
            self.seen.add(n.node_id)
            self.searched_papers.add(n.paper_id)
            text = render_node(n)
            if len(text) > HIT_CHARS:
                text = text[:HIT_CHARS] + f" [...] (read_node {n.node_id} for the rest)"
            out.append(text)
        return "\n\n".join(out)

    def t_search_counter_evidence(self, a: CounterIn) -> str:
        claim = self.store.get(a.claim_id.strip())
        if claim is None:
            raise ValueError(f"no saved claim {a.claim_id!r}")
        self.counter_searches += 1
        hits = self.index.search(claim.claim, exclude_papers={claim.paper_id}, k=5)
        if not hits:
            return f"No passages in other papers about: {claim.claim}"
        return (f"Passages from papers other than {claim.paper_id} on the same point as {claim.claim_id} "
                f"(\"{claim.claim}\"). Check whether any report a null, weaker or opposite result:\n\n"
                + self._show_hits(hits))

    def _reread_note(self, node_id: str, page: int) -> str:
        """Agents were seen re-reading the same passages for many turns instead of saving."""
        self.reads_since_save += 1
        key = f"{node_id}#{page}"
        first = self.read_at.setdefault(key, self.step)
        if first != self.step:
            return (f"(You already read this at turn {first}. Do not read it again: save claims from it now "
                    f"with save_claims, or move on.)\n")
        return ""

    def t_read_node(self, a: ReadNodeIn) -> str:
        return self._reread_note(a.node_id.strip(), a.page) + self._read_node(a)

    def _read_node(self, a: ReadNodeIn) -> str:
        node = self._node(a.node_id)
        if node.type == "section":
            kids = self._children(node.node_id)
            if not kids:
                return f"Section {node.node_id} ({node.text}) has no text of its own."
            body, _ = self._pages([(k, render_node(k)) for k in kids], a.page)
            return f"Section {node.node_id}: {node.path}\n\n{body}"
        body, _ = self._pages([(node, render_node(node))], a.page)
        links = f"\n(links: {', '.join(node.links)})" if node.links else ""
        return body + links

    def t_read_table(self, a: ReadTableIn) -> str:
        node = self._node(a.table_id)
        if node.type != "table":
            raise ValueError(f"{node.node_id} is a {node.type}, not a table")
        note = self._reread_note(node.node_id, a.page)
        body, _ = self._pages([(node, render_node(node))], a.page)
        return note + body

    def t_expand(self, a: ExpandIn) -> str:
        node = self._node(a.node_id)
        if a.direction in ("prev", "next"):
            target = getattr(node, a.direction)
            if not target:
                return f"{node.node_id} has no {a.direction} passage."
            return self.t_read_node(ReadNodeIn(node_id=target))
        if a.direction == "parent":
            if not node.parent:
                return f"{node.node_id} has no parent section."
            return self.t_read_node(ReadNodeIn(node_id=node.parent))
        if not node.links:
            return f"{node.node_id} links to nothing."
        targets = [self.by_id[l] for l in node.links if l in self.by_id]
        body, _ = self._pages([(t, render_node(t)) for t in targets], 1)
        return body

    def t_view_figure(self, a: ViewFigureIn) -> str:
        node = self._node(a.figure_id)
        reading = view_figure(self.llm, node, a.question, self.raw_dir)
        self.seen.add(node.node_id)
        prev = self.figure_readings.get(node.node_id)
        self.figure_readings[node.node_id] = f"{prev} | {reading}" if prev else reading
        return (f"ESTIMATED reading of {node.node_id} by a vision model (not a quote; may be wrong):\n{reading}\n\n"
                f"Caption (quotable): {node.text}")

    def t_save_claims(self, a: SaveClaimsIn) -> str:
        qid = self.question.question_id
        lines = []
        for i, ac in enumerate(a.claims, start=1):
            pid = ac.paper_id.strip()
            problem = ""
            if pid not in self.paper_by_id:
                problem = f"unknown paper {pid!r}"
            else:
                unseen = []
                for ev in ac.evidence:
                    nid = ev.node_id.strip().strip("[]")
                    nid = nid if nid.startswith(pid + "/") else f"{pid}/{nid.lstrip('/')}"
                    if nid not in self.seen:
                        unseen.append(nid)
                if unseen:
                    problem = f"you have not read {', '.join(unseen)}: read it before quoting it"
            if not problem:
                dup = self._duplicate(pid, ac.claim)
                if dup:
                    lines.append(f"#{i} already saved as {dup}")
                    continue
            if problem:
                self.rejected.append({"claim": ac.claim, "paper_id": pid, "reason": problem})
                lines.append(f"#{i} REJECTED: {problem}")
                continue
            ex = ExtractedClaim(question_id=qid, **ac.model_dump())
            claim = finalize([ex], pid, self.nodes_by_paper.get(pid, []), {qid}, lambda: "C000")[0]
            if claim.status == "rejected":
                self.rejected.append({"claim": ac.claim, "paper_id": pid, "reason": claim.rejection_reason})
                lines.append(f"#{i} REJECTED: {claim.rejection_reason[:300]}. Copy the quote exactly from the node text.")
                continue
            evidence = [ev.model_copy(update={"figure_reading": self.figure_readings[ev.node_id]})
                        if ev.evidence_type == "figure" and ev.node_id in self.figure_readings else ev
                        for ev in claim.evidence]
            saved = self.store.add(claim.model_copy(update={"evidence": evidence}))
            self.my_claims.append(saved.claim_id)
            self.reads_since_save = 0
            dropped = f" (dropped evidence: {'; '.join(claim.check_notes)[:200]})" if claim.check_notes else ""
            lines.append(f"#{i} saved as {saved.claim_id}{dropped}")
        return "\n".join(lines)

    def _duplicate(self, paper_id: str, text: str) -> str | None:
        key = normalize_for_match(text)
        for c in self.store.claims:
            if c.claim_id in self.my_claims and c.paper_id == paper_id and normalize_for_match(c.claim) == key:
                return c.claim_id
        return None

    def t_save_note(self, a: TextIn) -> str:
        self.notes.append(a.text.strip()[:300])
        return "noted"

    def t_report_gap(self, a: TextIn) -> str:
        self.gaps.append(a.text.strip()[:400])
        return f"gap {len(self.gaps)} recorded"

    def t_mark_not_relevant(self, a: NotRelevantIn) -> str:
        p = self._paper(a.paper_id)
        self.not_relevant[p.paper_id] = a.reason.strip()[:300]
        return f"{p.paper_id} marked not relevant for {self.question.question_id}"

    def t_finish(self, a: FinishIn) -> str:
        problems = self.coverage_problems()
        if problems and self.budget_left():
            return "REFUSED: coverage rules not met yet:\n- " + "\n- ".join(problems)
        self.finished = True
        self.finish_reason = a.reason.strip()[:300]
        return "finished" + (f" with coverage problems (budget used up): {'; '.join(problems)}" if problems else "")

    # -------------------------------------------------------------- coverage rules (enforced in code)

    def coverage_problems(self) -> list[str]:
        problems = []
        mine = [c for c in self.store.claims if c.claim_id in self.my_claims]
        for pid in sorted({c.paper_id for c in mine}):
            seen = [self.by_id[n] for n in self.seen if n.startswith(pid + "/") and n in self.by_id]
            if f"{pid}/abstract" in self.by_id and f"{pid}/abstract" not in self.seen:
                problems.append(f"{pid}: read its abstract ({pid}/abstract)")
            if not any(n.type in ("table", "figure") or RESULTS_PATH.search(n.path) for n in seen):
                problems.append(f"{pid}: read a results passage or table")
            limits_read = any(LIMITS_PATH.search(n.path) for n in seen)
            limits_searched = any(p == pid and LIMIT_QUERY.search(q) for p, q in self.paper_queries)
            if not (limits_read or limits_searched):
                problems.append(f"{pid}: look for its limitations (search with paper_id=\"{pid}\" for limitations, "
                                f"or read its discussion or conclusion)")
        if not mine and not self.gaps and any(p.paper_id not in self.not_relevant for p in self.readable):
            problems.append("no claims saved: save the relevant findings you read, or mark papers not relevant "
                            "(mark_not_relevant) and report gaps (report_gap)")
        if mine and self.counter_searches == 0:
            problems.append("run search_counter_evidence on at least one saved claim")
        for p in self.readable:
            if p.paper_id not in self.searched_papers and p.paper_id not in self.not_relevant:
                problems.append(f"{p.paper_id} was never searched: search it (paper_id=\"{p.paper_id}\") "
                                f"or mark_not_relevant")
        return problems

    def status(self) -> str:
        mine = [c for c in self.store.claims if c.claim_id in self.my_claims]
        per: dict[str, int] = {}
        for c in mine:
            per[c.paper_id] = per.get(c.paper_id, 0) + 1
        problems = self.coverage_problems()
        lines = [f"Claims saved for {self.question.question_id}: {len(mine)}"
                 + (f" ({', '.join(f'{k}: {v}' for k, v in sorted(per.items()))})" if per else "")
                 + (f"; rejected saves: {len(self.rejected)}" if self.rejected else "")]
        if self.reads_since_save >= 3:
            lines.append(f"WARNING: {self.reads_since_save} reads since your last save. Old results are dropped "
                         f"soon: call save_claims now with every relevant finding you have read.")
        lines.append("Coverage still missing: " + ("; ".join(problems) if problems else "none (you may finish)"))
        if self.notes:
            lines.append("Your notes: " + " | ".join(self.notes[-6:]))
        return "\n".join(lines)


def _decode_json_strings(raw: dict) -> dict:
    """Models sometimes send a list argument as a JSON string ('[{"claim": ...}]'): decode it."""
    if not isinstance(raw, dict):
        return raw
    out = dict(raw)
    for k, v in raw.items():
        if isinstance(v, str) and v.strip()[:1] in ("[", "{"):
            try:
                out[k] = json.loads(v)
            except json.JSONDecodeError:
                pass
    return out


def _short(value, limit: int = 300):
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."
