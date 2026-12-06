"""Phase 4: document index, agentic RAG, tables, figures; compared against the phase 1 baseline.

  python -m scripts.phase4 index   <topic> [--no-context] [--no-embed]   build the search index
  python -m scripts.phase4 search  <topic> "<query>" [--paper P01] [--type table]
  python -m scripts.phase4 run     <topic> [--questions Q1,Q2] [--max-steps 20] [--workers 2] [--max-runs 2]
  python -m scripts.phase4 compare <topic> [--baseline RUN] [--agentic RUN] [--no-judge]

`run` makes a claims run (<stamp>-agentic) with the same Claim records as phase 1,
so `python -m scripts.phase2 run <topic> --from <that run>` writes an article from it.
`compare` verifies both runs' claims with the same verifier and reports recall
against gold.json (if there is one), verifier verdicts, evidence types, cost and time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

from app import tracing
from app.agent.deep import Budget, run_all
from app.config import Settings, load_settings
from app.corpus import Corpus, TOPICS_DIR, load_topic
from app.evaluate import load_gold, match_by_judge, match_by_quote, score
from app.llm import LLM
from app.parse.arxiv_html import parse_arxiv_html
from app.parse.fetch import fetch_arxiv
from app.parse.tree import build_nodes
from app.retrieval.context import make_context_lines
from app.retrieval.index import Embedder, Index, Reranker
from app.schemas import Claim, Node, Paper
from app.store import RunStore
from app.verify.claim_verifier import verify_claims
from scripts.phase1 import _latest_run, _runs_dir


# ------------------------------------------------------------------ corpus + index

def load_corpus(settings: Settings, name: str) -> tuple[list[Paper], dict[str, list[Node]]]:
    corpus = Corpus(settings, name)
    papers = corpus.papers()
    if not papers:
        sys.exit(f"{name} has no parsed papers. Run `python -m scripts.phase1 parse {name}` "
                 f"or `python -m scripts.phase3 run ...` first.")
    return papers, {p.paper_id: corpus.nodes(p.paper_id) for p in papers}


def refresh_figure_images(settings: Settings, name: str, papers: list[Paper],
                          nodes: dict[str, list[Node]], log=print) -> int:
    """Add image URLs to figure nodes parsed before phase 4, without changing any node ID or text."""
    corpus = Corpus(settings, name)
    added = 0
    for p in papers:
        old = nodes.get(p.paper_id, [])
        figs = [n for n in old if n.type == "figure"]
        if not p.arxiv_id or not figs or any(n.image_url for n in figs):  # already refreshed
            continue
        html_path, _ = fetch_arxiv(p.arxiv_id, settings.data_dir / "raw")
        fresh = build_nodes(parse_arxiv_html(html_path.read_text(encoding="utf-8")), p.paper_id)
        if [(n.node_id, n.text) for n in fresh] != [(n.node_id, n.text) for n in old]:
            log(f"  {p.paper_id}: re-parse differs from the stored tree; figure images not added")
            continue
        urls = {n.node_id: n.image_url for n in fresh if n.type == "figure"}
        updated = [n.model_copy(update={"image_url": urls.get(n.node_id)}) if n.type == "figure" else n for n in old]
        added += sum(1 for n in updated if n.type == "figure" and n.image_url)
        corpus.save_nodes(p.paper_id, updated)
        nodes[p.paper_id] = updated
    return added


def index_dir(settings: Settings, name: str):
    return settings.data_dir / "topics" / name / "index"


def build_index(settings: Settings, llm: LLM, name: str, papers: list[Paper], nodes: dict[str, list[Node]],
                context: bool = True, embed: bool = True, rerank: bool = True, log=print) -> Index:
    d = index_dir(settings, name)
    added = refresh_figure_images(settings, name, papers, nodes, log)
    if added:
        log(f"  added image links to {added} figures")
    lines = make_context_lines(llm, papers, nodes, d / "context_lines.json", log=log) if context else {}
    all_nodes = [n for p in papers for n in nodes.get(p.paper_id, [])]
    idx = Index.build(all_nodes, d, lines, embedder=Embedder(llm) if embed else None,
                      reranker=Reranker(llm, log=log) if rerank else None, log=log)
    return idx


# ------------------------------------------------------------------ commands

def cmd_index(settings: Settings, name: str, context: bool, embed: bool) -> None:
    papers, nodes = load_corpus(settings, name)
    llm = LLM(settings, run_id=f"{name}/index")
    t0 = time.monotonic()
    idx = build_index(settings, llm, name, papers, nodes, context, embed, rerank=False)
    by_type: dict[str, int] = {}
    for n in idx.nodes:
        by_type[n.type] = by_type.get(n.type, 0) + 1
    figs = sum(1 for n in idx.nodes if n.type == "figure" and n.image_url)
    print(f"Index for {name}: {len(idx.nodes)} passages {by_type}, {figs} figures with images, "
          f"{len(idx.context_lines)} context lines, vectors: {'yes' if idx.vectors is not None else 'no'}")
    print(f"{time.monotonic() - t0:.0f}s, ~${llm.totals.cost_usd:.4f} ({json.dumps(llm.totals.by_step)})")


def cmd_search(settings: Settings, name: str, query: str, paper: str | None, node_type: str | None) -> None:
    papers, nodes = load_corpus(settings, name)
    llm = LLM(settings, run_id=f"{name}/search")
    idx = build_index(settings, llm, name, papers, nodes)
    for h in idx.search(query, paper_id=paper, node_type=node_type, k=8):
        text = h.node.text.replace("\n", " ")
        line = idx.context_lines.get(h.node.node_id, "")
        print(f"{h.score:>7} {h.sources:12} {h.node.node_id:22} {text[:110]}")
        if line:
            print(f"{'':42}label: {line[:100]}")
    print(f"~${llm.totals.cost_usd:.4f}")


def cmd_run(settings: Settings, name: str, questions: str | None, max_steps: int, workers: int,
            max_runs: int = 2) -> str:
    topic = load_topic(name)
    papers, nodes = load_corpus(settings, name)
    qs = topic.sub_questions
    if questions:
        want = set(questions.split(","))
        qs = [q for q in qs if q.question_id in want]
    store = RunStore.create(_runs_dir(settings, name), "agentic")
    llm = LLM(settings, run_id=f"{name}/{store.run_id}")
    print(f"Run {store.run_id}: {len(qs)} questions over {len(papers)} papers with {settings.model_for('collector')}")
    t0 = time.monotonic()
    idx = build_index(settings, llm, name, papers, nodes)
    t_index = time.monotonic() - t0
    budget = Budget(max_steps=max_steps, workers=workers, max_runs=max_runs)
    claims, coverage, traces, lead = run_all(llm, topic.topic, qs, papers, nodes, idx, settings.data_dir / "raw",
                                             budget=budget)
    seconds = time.monotonic() - t0

    store.save_models("claims", claims)
    store.save_json("coverage", coverage)
    store.save_json("trace-lead", lead)
    for t in traces:
        store.save_json(f"trace-{t['question_id']}", t)
    store.save_json("agent_gaps", [{"question_id": t["question_id"], "description": g}
                                   for t in traces for g in t.get("gaps", [])])
    store.save_json("receipt", {
        "mode": "agentic",
        "engine": "deepagents",
        "topic": topic.topic,
        "models": {k: settings.model_for(k) for k in ("collector", "summary", "embed", "rerank", "vision")},
        "budget": vars(budget),
        "calls": llm.totals.calls,
        "input_tokens": llm.totals.input_tokens,
        "output_tokens": llm.totals.output_tokens,
        "cost_usd": round(llm.totals.cost_usd, 5),
        "by_step": llm.totals.by_step,
        "seconds": round(seconds, 1), "index_seconds": round(t_index, 1),
        "rejected_saves": sum(len(t.get("rejected_saves", [])) for t in traces),
        "coverage_rules_met": {t["question_id"]: not t.get("coverage_problems") for t in traces},
        "collector_runs": {t["question_id"]: t.get("runs", 0) for t in traces},
    })
    runs = ", ".join(f"{t['question_id']}: {t.get('runs', 0)}" for t in traces)
    print(f"Collector runs ({runs}); lead agent: {lead['final_message'][:200]}")
    by_type = {}
    for c in claims:
        for e in c.evidence:
            by_type[e.evidence_type] = by_type.get(e.evidence_type, 0) + 1
    print(f"{len(claims)} claims (evidence items by type: {by_type}), "
          f"{llm.totals.input_tokens} in / {llm.totals.output_tokens} out tokens, ~${llm.totals.cost_usd:.4f}, "
          f"{seconds:.0f}s")
    for pid, cov in coverage.items():
        if cov.get("read") != "not_read":
            print(f"  {pid}: {cov['claims']} claims, read/seen {cov['nodes_seen']}/{cov['nodes']} passages "
                  f"({cov['share_read']:.0%} of tokens)")
        else:
            print(f"  {pid}: not read")
    print(f"Saved to {store.run_dir}")
    return store.run_id


# ------------------------------------------------------------------ compare

def _latest(settings: Settings, name: str, suffix: str) -> str:
    runs = sorted(p.name for p in _runs_dir(settings, name).glob(f"*-{suffix}") if (p / "claims.json").exists())
    if not runs:
        sys.exit(f"No {suffix} run for {name}.")
    return runs[-1]


def _wall_seconds(settings: Settings, name: str, run_id: str) -> float | None:
    """Phase 1 runs did not record wall time: estimate it from the usage log's timestamps."""
    if not settings.usage_log.exists():
        return None
    rows = []
    for line in settings.usage_log.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (r.get("run_id") or "").startswith(f"{name}/{run_id}") and not (r.get("run_id") or "").endswith("/score"):
            rows.append(r)
    if not rows:
        return None
    times = [datetime.fromisoformat(r["time"]).timestamp() for r in rows]
    first = min(range(len(rows)), key=lambda i: times[i])
    return round(max(times) - times[first] + rows[first].get("latency_s", 0), 1)


def verified(settings: Settings, llm: LLM, store: RunStore, papers: list[Paper],
             nodes: dict[str, list[Node]]) -> list[Claim]:
    """The run's claims after the claim verifier, cached in verified_claims.json in the run."""
    cached = store.load_json("verified_claims")
    if cached is not None:
        return [Claim.model_validate(c) for c in cached]
    claims = store.load_models("claims", Claim)
    print(f"  verifying {len(claims)} claims of {store.run_id}")
    out = verify_claims(llm, claims, {p.paper_id: p for p in papers}, nodes)
    store.save_models("verified_claims", out)
    return out


def run_metrics(settings: Settings, name: str, store: RunStore, claims: list[Claim], gold, judge_llm) -> dict:
    receipt = store.load_json("receipt", {})
    cov = store.load_json("coverage", {})
    m: dict = {"run": store.run_id, "mode": receipt.get("mode", "whole_paper")}
    m["claims"] = len(claims)
    m["failed_code_checks"] = sum(c.status == "rejected" and c.verdict is None for c in claims)
    if receipt.get("rejected_saves") is not None:
        m["rejected_saves_retried_by_agent"] = receipt["rejected_saves"]
    for v in ("supported", "partial", "unsupported"):
        m[v] = sum(c.verdict == v for c in claims)
    checked = m["supported"] + m["partial"] + m["unsupported"]
    m["supported_pct"] = round(m["supported"] / checked, 3) if checked else None
    m["kept"] = sum(c.status == "kept" for c in claims)
    ev = [e for c in claims if c.status == "kept" for e in c.evidence]
    m["evidence_by_type"] = {t: sum(e.evidence_type == t for e in ev) for t in ("text", "table", "figure")}
    m["distinct_evidence_nodes"] = len({e.node_id for e in ev})
    m["kept_by_paper"] = {}
    for c in claims:
        if c.status == "kept":
            m["kept_by_paper"][c.paper_id] = m["kept_by_paper"].get(c.paper_id, 0) + 1
    m["papers_read"] = {pid: (f"{v.get('share_read', 1.0):.0%}" if v.get("read") != "not_read" else "not read")
                        for pid, v in cov.items()} if m["mode"] == "agentic" else "whole papers"
    m["cost_usd"] = receipt.get("cost_usd")
    m["input_tokens"] = receipt.get("input_tokens")
    m["output_tokens"] = receipt.get("output_tokens")
    m["calls"] = receipt.get("calls")
    m["seconds"] = receipt.get("seconds") or _wall_seconds(settings, name, store.run_id)
    if gold:
        live = [c for c in claims if c.status == "kept"]
        matches = match_by_quote(gold, live)
        if judge_llm is not None:
            taken = {x.claim_id for x in matches.values() if x.claim_id}
            for g in gold:
                if matches[g.gold_id].claim_id is None:
                    cid = match_by_judge(judge_llm, g, [c for c in live if c.claim_id not in taken])
                    if cid:
                        matches[g.gold_id].claim_id, matches[g.gold_id].method = cid, "judge"
                        taken.add(cid)
        rep = score(gold, live, matches, {})
        m["gold_recall"] = rep.overall["recall"]
        m["gold_found"] = f"{rep.overall['found']}/{rep.overall['gold']}"
        m["gold_missed"] = [g["gold_id"] for g in rep.missed]
        m["missed_caveats"] = rep.overall["missed_caveats"]
    return m


def cmd_compare(settings: Settings, name: str, baseline: str | None, agentic: str | None, judge: bool) -> None:
    papers, nodes = load_corpus(settings, name)
    baseline = baseline or _latest_run(settings, name)
    agentic = agentic or _latest(settings, name, "agentic")
    llm = LLM(settings, run_id=f"{name}/compare")
    gold = load_gold(TOPICS_DIR / name / "gold.json")
    results = {}
    for label, run_id in (("whole_paper", baseline), ("agentic", agentic)):
        store = RunStore(_runs_dir(settings, name) / run_id)
        claims = verified(settings, llm, store, papers, nodes)
        results[label] = run_metrics(settings, name, store, claims, gold, llm if judge else None)
    out = RunStore(_runs_dir(settings, name) / agentic)
    out.save_json("comparison", {"baseline": baseline, "agentic": agentic, "gold_items": len(gold),
                                 "results": results, "compare_cost_usd": round(llm.totals.cost_usd, 5)})

    rows = ["claims", "failed_code_checks", "rejected_saves_retried_by_agent", "supported", "partial", "unsupported",
            "supported_pct", "kept", "evidence_by_type", "distinct_evidence_nodes", "kept_by_paper", "papers_read",
            "gold_found", "gold_recall", "gold_missed", "missed_caveats", "cost_usd", "input_tokens",
            "output_tokens", "calls", "seconds"]
    print(f"\n{'':32} {'whole-paper (' + baseline[:15] + ')':40} {'agentic (' + agentic[:15] + ')'}")
    for r in rows:
        a, b = results["whole_paper"].get(r, "-"), results["agentic"].get(r, "-")
        if a == "-" and b == "-":
            continue
        print(f"{r:32} {_fmt(a, r):40} {_fmt(b, r)}")
    if gold:
        print(f"\nGold set: {len(gold)} items in eval/topics/{name}/gold.json"
              + (" (matched by quote, then by the verifier model as judge)" if judge else " (matched by quote)"))
    else:
        print("\nNo gold.json for this topic: recall cannot be measured, only verifier verdicts and cost.")
    print(f"Comparison cost ~${llm.totals.cost_usd:.4f}; saved to {out.run_dir / 'comparison.json'}")


def _fmt(v, key: str = "") -> str:
    if isinstance(v, float) and key in ("supported_pct", "gold_recall"):
        return f"{v:.0%}"
    if isinstance(v, float) and key == "cost_usd":
        return f"${v:.4f}"
    if isinstance(v, dict):
        return ", ".join(f"{k}: {x}" for k, x in v.items()) or "-"
    if isinstance(v, list):
        return ", ".join(map(str, v)) or "none"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("topic")
    p.add_argument("--no-context", action="store_true")
    p.add_argument("--no-embed", action="store_true")
    p = sub.add_parser("search")
    p.add_argument("topic")
    p.add_argument("query")
    p.add_argument("--paper")
    p.add_argument("--type", dest="node_type")
    p = sub.add_parser("run")
    p.add_argument("topic")
    p.add_argument("--questions", help="comma-separated question IDs (default: all)")
    p.add_argument("--max-steps", type=int, default=Budget().max_steps)
    p.add_argument("--workers", type=int, default=Budget().workers, help="collectors run in parallel")
    p.add_argument("--max-runs", type=int, default=Budget().max_runs,
                   help="times the lead agent may send one collector")
    p = sub.add_parser("compare")
    p.add_argument("topic")
    p.add_argument("--baseline")
    p.add_argument("--agentic")
    p.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    settings = load_settings()

    if args.cmd == "index":
        cmd_index(settings, args.topic, not args.no_context, not args.no_embed)
    elif args.cmd == "search":
        cmd_search(settings, args.topic, args.query, args.paper, args.node_type)
    elif args.cmd == "run":
        cmd_run(settings, args.topic, args.questions, args.max_steps, args.workers, args.max_runs)
    elif args.cmd == "compare":
        cmd_compare(settings, args.topic, args.baseline, args.agentic, not args.no_judge)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with tracing.command("phase4 " + " ".join(sys.argv[1:])):
        main()
