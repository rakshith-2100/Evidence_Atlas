"""RawDoc -> list[Node]: the document tree (architecture section 4).

Node IDs:  P01/abstract, P01/s3 (section), P01/s3.2 (subsection),
           P01/s3.2/p4 (paragraph), P01/table2, P01/fig1
Rules:     paragraphs are never split mid-sentence; tables and figures stay
           whole; short paragraphs merge with a neighbour in the same section;
           long ones split at sentence boundaries; cross-references become links.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.parse.raw import RawDoc, RawFigure, RawPara, RawSection, RawTable
from app.schemas import Node, ParseQuality, TableData
from app.text import estimate_tokens, split_sentences

MIN_PARA_TOKENS = 40
MAX_PARA_TOKENS = 400

_RESULTS_TITLE = re.compile(r"result|finding|experiment|evaluation|outcome|discussion", re.I)


def render_table(label: str, caption: str, headers: list[str], rows: list[list[str]],
                 footnotes: list[str]) -> str:
    """Faithful plain-text form of a table (used for reading and quote checks)."""
    lines = [f"{label}: {caption}".strip(": ").strip()]
    if headers:
        lines.append(" | ".join(headers))
    lines.extend(" | ".join(r) for r in rows)
    lines.extend(footnotes)
    return "\n".join(l for l in lines if l)


def _merge_short(paras: list[RawPara]) -> list[RawPara]:
    out: list[RawPara] = []
    for p in paras:
        if out:
            last = out[-1]
            lt, pt = estimate_tokens(last.text), estimate_tokens(p.text)
            if (lt < MIN_PARA_TOKENS or pt < MIN_PARA_TOKENS) and lt + pt <= MAX_PARA_TOKENS:
                out[-1] = RawPara(text=f"{last.text}\n\n{p.text}", refs=last.refs + p.refs,
                                  source_id=last.source_id or p.source_id)
                continue
        out.append(p)
    return out


def _split_long(p: RawPara) -> list[RawPara]:
    if estimate_tokens(p.text) <= MAX_PARA_TOKENS:
        return [p]
    chunks: list[str] = []
    current = ""
    for sentence in split_sentences(p.text):
        candidate = f"{current} {sentence}".strip()
        if current and estimate_tokens(candidate) > MAX_PARA_TOKENS:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [RawPara(text=c, refs=p.refs, source_id=p.source_id if i == 0 else None)
            for i, c in enumerate(chunks)]


def _group_and_shape(blocks: list) -> list:
    """Merge runs of consecutive paragraphs, then split long ones. Floats untouched."""
    out: list = []
    run: list[RawPara] = []
    for b in blocks + [None]:
        if isinstance(b, RawPara):
            run.append(b)
            continue
        for p in _merge_short(run):
            out.extend(_split_long(p))
        run = []
        if b is not None:
            out.append(b)
    return out


@dataclass
class _Builder:
    paper_id: str
    nodes: list[Node]
    source_map: dict[str, str]
    pending_refs: dict[str, list[str]]
    table_n: int = 0
    fig_n: int = 0

    def add(self, node: Node, source_id: str | None, refs: list[str] | None = None) -> None:
        self.nodes.append(node)
        if source_id:
            self.source_map.setdefault(source_id, node.node_id)
        if refs:
            self.pending_refs[node.node_id] = refs

    def float_node(self, b: RawTable | RawFigure, parent: str | None, path: str) -> None:
        if isinstance(b, RawTable):
            self.table_n += 1
            text = render_table(b.label, b.caption, b.headers, b.rows, b.footnotes)
            node = Node(
                node_id=f"{self.paper_id}/table{self.table_n}", paper_id=self.paper_id, type="table",
                path=path, text=text, parent=parent, token_count=estimate_tokens(text),
                table=TableData(caption=f"{b.label}: {b.caption}".strip(": "), headers=b.headers,
                                rows=b.rows, footnotes=b.footnotes),
            )
        else:
            self.fig_n += 1
            text = f"{b.label}: {b.caption}".strip(": ").strip()
            node = Node(node_id=f"{self.paper_id}/fig{self.fig_n}", paper_id=self.paper_id,
                        type="figure", path=path, text=text, parent=parent,
                        token_count=estimate_tokens(text), image_url=b.image)
        self.add(node, b.source_id)

    def section(self, sec: RawSection, number: str, parent: str | None, path_parts: list[str]) -> None:
        sec_id = f"{self.paper_id}/s{number}"
        title = sec.title or "(untitled)"
        parts = path_parts + [title]
        path = " > ".join(parts)
        self.add(Node(node_id=sec_id, paper_id=self.paper_id, type="section", path=path,
                      text=sec.title, parent=parent, token_count=estimate_tokens(sec.title)),
                 sec.source_id)
        p_n = 0
        for b in _group_and_shape(sec.blocks):
            if isinstance(b, RawPara):
                p_n += 1
                self.add(Node(node_id=f"{sec_id}/p{p_n}", paper_id=self.paper_id, type="paragraph",
                              path=path, text=b.text, parent=sec_id,
                              token_count=estimate_tokens(b.text)),
                         b.source_id, b.refs)
            else:
                self.float_node(b, sec_id, path)
        for i, child in enumerate(sec.children, start=1):
            self.section(child, f"{number}.{i}", sec_id, parts)


def _resolve(source_map: dict[str, str], ref: str) -> str | None:
    """Exact id, else the longest known prefix ("S3.T2.1" -> "S3.T2")."""
    while ref:
        if ref in source_map:
            return source_map[ref]
        if "." not in ref:
            return None
        ref = ref.rsplit(".", 1)[0]
    return None


def build_nodes(doc: RawDoc, paper_id: str) -> list[Node]:
    b = _Builder(paper_id=paper_id, nodes=[], source_map={}, pending_refs={})

    if doc.abstract:
        text = "\n\n".join(p.text for p in doc.abstract)
        b.add(Node(node_id=f"{paper_id}/abstract", paper_id=paper_id, type="abstract",
                   path="Abstract", text=text, token_count=estimate_tokens(text)),
              None, [r for p in doc.abstract for r in p.refs])

    for i, sec in enumerate(doc.sections, start=1):
        b.section(sec, str(i), None, [])
    for f in doc.floats:
        b.float_node(f, None, "Floats")

    by_id = {n.node_id: n for n in b.nodes}

    # Cross-references, plus back-links so a table can lead to the text citing it.
    for node_id, refs in b.pending_refs.items():
        for ref in refs:
            target = _resolve(b.source_map, ref)
            if target and target != node_id:
                if target not in by_id[node_id].links:
                    by_id[node_id].links.append(target)
                if by_id[target].type in ("table", "figure") and node_id not in by_id[target].links:
                    by_id[target].links.append(node_id)

    # Reading order among content nodes (sections are structure, not content).
    content = [n for n in b.nodes if n.type != "section"]
    for prev, nxt in zip(content, content[1:]):
        prev.next = nxt.node_id
        nxt.prev = prev.node_id
    return b.nodes


def assess_quality(nodes: list[Node]) -> tuple[ParseQuality, dict]:
    paras = [n for n in nodes if n.type == "paragraph"]
    stats = {
        "paragraphs": len(paras),
        "tables": sum(n.type == "table" for n in nodes),
        "figures": sum(n.type == "figure" for n in nodes),
        "sections": sum(n.type == "section" for n in nodes),
        "tokens": sum(n.token_count for n in nodes if n.type != "section"),
        "has_abstract": any(n.type == "abstract" for n in nodes),
        "has_results": any(n.type == "section" and _RESULTS_TITLE.search(n.text) for n in nodes),
        "empty_tables": sum(n.type == "table" and n.table is not None and not n.table.rows for n in nodes),
    }
    if stats["has_abstract"] and stats["paragraphs"] >= 8 and stats["tokens"] >= 1500 and stats["has_results"]:
        quality: ParseQuality = "good"
    elif stats["paragraphs"] >= 3:
        quality = "partial"
    else:
        quality = "poor"
    return quality, stats


def outline(nodes: list[Node], width: int = 90) -> str:
    """Human-readable tree for spot-checking a parse."""
    depth = {}
    lines = []
    for n in nodes:
        d = 0 if n.parent is None else depth.get(n.parent, 0) + 1
        depth[n.node_id] = d
        label = n.text if n.type == "section" else n.text.replace("\n", " ")
        if len(label) > width:
            label = label[: width - 3] + "..."
        extra = f"  -> {', '.join(n.links)}" if n.links and n.type != "section" else ""
        lines.append(f"{'  ' * d}{n.node_id.split('/', 1)[1]:<14} [{n.type[:4]}] {n.token_count:>4}t  {label}{extra}")
    return "\n".join(lines)
