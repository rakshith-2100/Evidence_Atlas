"""Topics and their parsed papers.

A topic is defined by hand in eval/topics/<name>/topic.json (the planner and
search arrive in phase 3). Parsed output goes to data/topics/<name>/.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import Field

from app.config import ROOT, Settings
from app.parse.arxiv_html import parse_arxiv_html
from app.parse.fetch import fetch_arxiv, fetch_pmc
from app.parse.pmc_xml import parse_pmc_xml
from app.parse.tree import assess_quality, build_nodes
from app.schemas import Node, Paper, Record, SubQuestion
from app.store import RunStore

TOPICS_DIR = ROOT / "eval" / "topics"  # hand-made topics (eval)
# Topics started from the web app (server/). Kept apart so they never mix with the eval topics.
USER_TOPICS_DIR = Path(os.environ.get("EVIDENCE_ATLAS_USER_TOPICS") or ROOT / "data" / "user_topics")


def topic_dir(name: str) -> Path | None:
    """The folder that holds this topic's topic.json (eval topics first), or None."""
    for d in (TOPICS_DIR, USER_TOPICS_DIR):
        if (d / name / "topic.json").exists():
            return d
    return None


class PaperRef(Record):
    paper_id: str = Field(pattern=r"^P\d+$")
    source: Literal["arxiv", "pmc"]
    id: str


class Topic(Record):
    name: str = ""
    topic: str
    audience: str = "curious non-specialist"
    sub_questions: list[SubQuestion] = []  # hand topics list them; phase 3 can plan them
    papers: list[PaperRef] = []  # hand-picked papers; for a phase 3 topic, the papers search should find
    origin: Literal["hand", "auto"] = "hand"
    source_topic: str | None = None  # for auto topics: the hand topic it was planned from


def load_topic(name: str, topics_dir: Path | None = None) -> Topic:
    path = (topics_dir or topic_dir(name) or TOPICS_DIR) / name / "topic.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    topic = Topic.model_validate_json(path.read_text(encoding="utf-8"))
    ids = [p.paper_id for p in topic.papers]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate paper_id in topic.json")
    return topic.model_copy(update={"name": name})


def save_topic(topic: Topic, topics_dir: Path | None = None) -> Path:
    """Saved where the topic already lives; a new <topic>-auto goes next to the topic it came from."""
    topics_dir = (topics_dir or topic_dir(topic.name)
                  or (topic_dir(topic.source_topic) if topic.source_topic else None) or TOPICS_DIR)
    path = topics_dir / topic.name / "topic.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = topic.model_dump(mode="json", exclude={"name"}, exclude_defaults=False)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


class Corpus:
    """Parsed papers for one topic: papers.json + nodes/<paper_id>.json"""

    def __init__(self, settings: Settings, topic_name: str):
        self.settings = settings
        self.dir = settings.data_dir / "topics" / topic_name / "corpus"
        self.store = RunStore(self.dir)

    def papers(self) -> list[Paper]:
        return self.store.load_models("papers", Paper)

    def nodes(self, paper_id: str) -> list[Node]:
        path = self.dir / "nodes" / f"{paper_id}.json"
        if not path.exists():
            return []
        return [Node.model_validate(n) for n in json.loads(path.read_text(encoding="utf-8"))]

    def save_nodes(self, paper_id: str, nodes: list[Node]) -> None:
        RunStore(self.dir / "nodes").save_models(paper_id, nodes)


_HEADING_TITLE = re.compile(r"^\s*[\dIVX.]*\s*(introduction|abstract|contents|preprint|title)\b", re.I)


def pick_title(parsed: str | None, searched: str | None, fallback: str) -> str:
    """The parsed title, unless it looks like a section heading (an arXiv HTML page gave "1Introduction");
    then the title search found."""
    parsed = (parsed or "").strip()
    if parsed and not _HEADING_TITLE.match(parsed) and len(parsed) >= 12:
        return parsed
    return (searched or "").strip() or parsed or fallback


def parse_ref(raw_dir: Path, ref: PaperRef, screen_label: str = "keep",
              screen_reason: str = "hand-picked", meta: dict | None = None) -> tuple[Paper, list[Node], dict]:
    """Fetch and parse one paper. Raises on failure. `meta` (from search) saves an arXiv API request."""
    if ref.source == "arxiv":
        html_path, meta = fetch_arxiv(ref.id, raw_dir, meta=meta)
        doc = parse_arxiv_html(html_path.read_text(encoding="utf-8"))
        extra = {"arxiv_id": ref.id, "url": f"https://arxiv.org/abs/{ref.id}", "license": None, "source": "arxiv"}
    else:
        xml_path = fetch_pmc(ref.id, raw_dir)
        doc = parse_pmc_xml(xml_path.read_bytes())
        meta = {**doc.meta, "publication_status": "peer_reviewed"}
        extra = {"url": f"https://pmc.ncbi.nlm.nih.gov/articles/{meta.get('pmcid') or ref.id}/",
                 "license": meta.get("license"), "source": "pmc"}
    nodes = build_nodes(doc, ref.paper_id)
    quality, stats = assess_quality(nodes)
    abstract = next((n.text for n in nodes if n.type == "abstract"), meta.get("abstract", ""))
    paper = Paper(
        paper_id=ref.paper_id, title=pick_title(doc.title, meta.get("title"), ref.id), authors=meta.get("authors", []),
        year=meta.get("year"), venue=meta.get("venue"), doi=meta.get("doi"), abstract=abstract,
        publication_status=meta.get("publication_status", "unknown"), screen_label=screen_label,
        screen_reason=screen_reason, parse_quality=quality, **extra,
    )
    return paper, nodes, stats


def describe(ref: PaperRef, paper: Paper, stats: dict) -> str:
    return (f"{ref.paper_id} {ref.source}:{ref.id}  {paper.parse_quality:8} {stats['paragraphs']} paras, "
            f"{stats['tables']} tables, {stats['figures']} figs, ~{stats['tokens']} tokens  {paper.title[:60]}")


def build_corpus(settings: Settings, topic: Topic, log=print) -> list[Paper]:
    """Fetch, parse and store every paper in the topic. Failures are recorded, not fatal."""
    raw_dir = settings.data_dir / "raw"
    corpus = Corpus(settings, topic.name)
    papers: list[Paper] = []
    for ref in topic.papers:
        try:
            paper, nodes, stats = parse_ref(raw_dir, ref)
            corpus.save_nodes(ref.paper_id, nodes)
            log(describe(ref, paper, stats))
        except Exception as e:  # keep going; report the failure honestly
            log(f"{ref.paper_id} {ref.source}:{ref.id}  FAILED: {e}")
            paper = Paper(paper_id=ref.paper_id, title=ref.id, source=ref.source, parse_quality="not_parsed",
                          screen_label="keep", screen_reason=f"parse failed: {e}"[:300])
        papers.append(paper)
    corpus.store.save_models("papers", papers)
    return papers
