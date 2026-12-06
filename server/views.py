"""What the frontend shows, read from the run folders: the evidence brief, the conversation, the page.

A Session (scripts/chat.py) per research item is cached and dropped whenever a job for that item ends,
since the job's worker process changed the files.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

from app.config import Settings
from app.corpus import load_topic
from app.render.page import author_line, paper_link, reference_numbers, short_name
from app.schemas import Article, Concept, EvidenceView, Gap
from app.store import RunStore
from scripts import phase5
from scripts.chat import Session
from scripts.phase1 import _runs_dir
from server.db import DB


def run_dir(settings: Settings, item: dict) -> Path | None:
    if not item.get("page_topic") or not item.get("page_run"):
        return None
    return _runs_dir(settings, item["page_topic"]) / item["page_run"]


class Sessions:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.cache: dict[str, Session] = {}
        self.lock = threading.Lock()

    def get(self, item: dict) -> Session:
        key = f"{item['page_topic']}/{item['page_run']}"
        with self.lock:
            s = self.cache.get(item["id"])
            if s is None or f"{s.name}/{s.store.run_id}" != key:
                s = Session(self.settings, item["page_topic"], item["page_run"])
                self.cache[item["id"]] = s
            # The worker process writes these; always read the latest.
            s.state = s._load("state", s.state)
            s.messages = s._load("messages", [])
            return s

    def drop(self, rid: str) -> None:
        with self.lock:
            self.cache.pop(rid, None)


# ------------------------------------------------------------------ existing topics

def _run_time(run_id: str) -> str:
    try:
        return datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S").astimezone().isoformat(timespec="seconds")
    except ValueError:
        return datetime.now().astimezone().isoformat(timespec="seconds")


def _run_rank(run: Path) -> tuple:
    """The page run to show: fully traced first, then the most recently changed article. (Run names are
    not a safe order: test copies were given later-looking names.)"""
    try:
        problems = len(json.loads((run / "trace.json").read_text(encoding="utf-8")).get("problems", []))
    except (FileNotFoundError, ValueError):
        problems = 999
    return (problems == 0, (run / "article.json").stat().st_mtime)


def import_existing(db: DB, settings: Settings) -> int:
    """Register topics with a finished page that the app has not seen yet (made with the command-line
    tools). A topic is only imported once, so one removed from the list stays removed."""
    seen = set(json.loads(db.meta("seen_topics", "[]")))
    seen |= {r["page_topic"] for r in db.research_list() if r["page_topic"]}
    topics_root = settings.data_dir / "topics"
    added = 0
    for tdir in sorted(topics_root.iterdir()) if topics_root.exists() else []:
        name = tdir.name
        runs = [p for p in (tdir / "runs").glob("*-page") if (p / "article.json").exists()]
        if not runs or name in seen:
            continue
        seen.add(name)
        best = max(runs, key=_run_rank)
        try:
            topic = load_topic(name)
            title = json.loads((best / "article.json").read_text(encoding="utf-8"))["title"]
        except (FileNotFoundError, KeyError, ValueError):
            continue
        base = topic.source_topic if topic.origin == "auto" and topic.source_topic else name
        db.add_research(id=uuid.uuid4().hex[:10], title=title, topic=topic.topic, audience=topic.audience,
                        base_name=base, page_topic=name, page_run=best.name, status="ready", imported=1,
                        created_at=_run_time(min(p.name for p in runs)),
                        updated_at=datetime.fromtimestamp((best / "article.json").stat().st_mtime)
                        .astimezone().isoformat(timespec="seconds"))
        added += 1
    db.set_meta("seen_topics", json.dumps(sorted(seen)))
    return added


# ------------------------------------------------------------------ the evidence brief

_TEX_CMD = re.compile(r"\\[a-zA-Z]+\{([^{}]*)\}")
_TEX_SUB = re.compile(r"[_^]\{([^{}]*)\}")


def _plain(title: str) -> str:
    """Titles parsed from arXiv HTML can keep LaTeX: '\\textsc{H}_{2}\\textsc{O}' -> 'H2O'."""
    return _TEX_SUB.sub(r"\1", _TEX_CMD.sub(r"\1", title)).replace("$", "").strip()

def brief(session: Session) -> dict:
    """A short account of the evidence behind the page, for the panel beside it."""
    ctx = session.ctx
    store = ctx.store
    article = Article.model_validate(store.load_json("article"))
    claims = ctx.claims()
    claim_paper = {c.claim_id: c.paper_id for c in claims}
    concepts = {c.concept_id: c for c in store.load_models("concepts", Concept)}
    figures = {f.node_id: f.paper_id for f in phase5.load_figures(ctx)}
    refs = reference_numbers(article, claim_paper, concepts, figures)
    evidence = EvidenceView.model_validate(store.load_json("evidence", {}))
    receipt = store.load_json("receipt", {})
    trace = store.load_json("trace", {})
    qtext = {q.question_id: q.text for q in ctx.topic.sub_questions}
    cited = article.cited_claim_ids()

    papers = []
    for p in ctx.papers:
        mine = [c for c in claims if c.paper_id == p.paper_id]
        papers.append({
            "paper_id": p.paper_id, "ref": refs.get(p.paper_id), "title": _plain(p.title),
            "short": _plain(short_name(p)),
            "authors": author_line(p), "year": p.year, "venue": p.venue, "link": paper_link(p),
            "status": p.publication_status.replace("_", " "),
            "study_type": evidence.study_types.get(p.paper_id) or p.study_type or "",
            "kept": sum(c.status == "kept" for c in mine), "cited": sum(c.claim_id in cited for c in mine),
        })
    papers.sort(key=lambda x: (x["ref"] is None, x["ref"] or 0, -x["kept"]))

    by_id = {p.paper_id: p for p in ctx.papers}
    balances = []
    for b in evidence.balances:
        counts = {k: sum(s.stance == k for s in b.stances) for k in ("supports", "mixed", "against")}
        balances.append({
            "question": qtext.get(b.question_id, b.question_id), "position": b.position, **counts,
            "stances": [{"stance": s.stance, "ref": refs.get(s.paper_id),
                         "paper": _plain(short_name(by_id[s.paper_id])) if s.paper_id in by_id else s.paper_id,
                         "reason": s.reason} for s in b.stances],
        })
    gaps = [{"question": qtext.get(g.question_id, ""), "description": g.description}
            for g in store.load_models("gaps", Gap) if g.status == "open"]
    rc = receipt.get("claims", {})
    sentences = receipt.get("sentences", {})
    # The receipt counts reading and writing; finding the papers (phase 3) is logged with the search.
    cost = receipt.get("cost_usd")
    if cost is not None and ctx.topic.source_topic:
        search = RunStore(ctx.settings.data_dir / "topics" / ctx.topic.source_topic / "search").load_json("usage", {})
        cost += sum(v.get("cost_usd", 0) for k, v in search.items() if not k.startswith("_"))
    return {
        "title": article.title,
        "topic": ctx.topic.topic,
        "audience": ctx.topic.audience,
        "questions": [{"id": q.question_id, "text": q.text} for q in ctx.topic.sub_questions],
        "numbers": {
            "papers": len(ctx.papers), "papers_cited": len(refs),
            "claims_extracted": rc.get("extracted"), "claims_kept": sum(c.status == "kept" for c in claims),
            "claims_cited": len(cited),
            "first_pass": sentences.get("first_pass_pct"), "final": sentences.get("final_pct"),
            "cut": sentences.get("cut", 0) + sentences.get("deleted", 0),
            "traced": trace.get("traced"), "items": trace.get("items"),
            "cost_usd": round(cost, 4) if cost is not None else None, "date": receipt.get("date"),
        },
        "models": receipt.get("models", {}),
        "papers": papers,
        "balances": balances,
        "gaps": gaps,
    }


def chat_view(session: Session) -> dict:
    messages, claims = session.view_messages()
    return {"messages": messages, "claims": claims, "version": session.state["version"],
            "versions": session.state["versions"], "offer": session.state.get("offer"),
            "can_add": bool(session.state.get("last_answer"))}
