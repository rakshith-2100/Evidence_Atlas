"""Context lines (architecture section 4): one generated line per passage, for search only.

Passages often say "our model" or "it"; the context line names the subject so a
search for "Mixtral" or "sliding window" can find them. Context lines are never
evidence: only node text can be quoted.
"""
from __future__ import annotations

import json
from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace
from pathlib import Path

from pydantic import BaseModel

from app.llm import LLM
from app.schemas import Node, Paper
from app.retrieval.index import SEARCHABLE
from app.prompts import load_prompt

BATCH = 20  # gpt-oss spends output tokens on hidden reasoning, so batches stay small
PREVIEW_CHARS = 500

SYSTEM = load_prompt("context_lines")


class Line(BaseModel):
    node_id: str
    line: str


class Lines(BaseModel):
    lines: list[Line]


def _prompt(paper: Paper, nodes: list[Node]) -> str:
    body = "\n\n".join(f"[{n.node_id}] ({n.type}, {n.path})\n{n.text[:PREVIEW_CHARS]}" for n in nodes)
    return f"Paper: {paper.title}\n\nPassages:\n{body}\n\nWrite one line for every passage ID above."


def make_context_lines(llm: LLM, papers: list[Paper], nodes_by_paper: dict[str, list[Node]], cache_path: Path,
                       workers: int = 4, log=print) -> dict[str, str]:
    """{node_id: line}, cached in cache_path. A failed batch leaves its lines empty (search still works)."""
    lines: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    jobs: list[tuple[Paper, list[Node]]] = []
    for p in papers:
        todo = [n for n in nodes_by_paper.get(p.paper_id, []) if n.type in SEARCHABLE and n.node_id not in lines]
        jobs.extend((p, todo[i:i + BATCH]) for i in range(0, len(todo), BATCH))
    if not jobs:
        return lines
    log(f"  writing context lines for {sum(len(j[1]) for j in jobs)} passages with {llm.settings.model_for('summary')}")

    def work(job):
        paper, batch = job
        want = {n.node_id for n in batch}
        try:
            out = llm.call_json("summary", SYSTEM, _prompt(paper, batch), Lines, step="context_lines", max_tokens=12_000)
            return {l.node_id: " ".join(l.line.split())[:200] for l in out.lines if l.node_id in want}
        except Exception as e:
            log(f"  {paper.paper_id}: context lines failed: {str(e)[:150]}")
            return {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for got in pool.map(work, jobs):
            lines.update(got)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(lines, indent=1, ensure_ascii=False), encoding="utf-8")
    return lines
