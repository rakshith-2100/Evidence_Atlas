"""Phase 1: parse papers, read them whole, check quotes, score against a labelled set.

  python -m scripts.phase1 parse   <topic>              fetch + parse papers
  python -m scripts.phase1 show    <topic> <paper_id>   print a paper's tree (spot-check parsing)
  python -m scripts.phase1 extract <topic>              whole-paper extraction -> new run
  python -m scripts.phase1 score   <topic> [--run ID] [--judge]
  python -m scripts.phase1 run     <topic> [--judge]    parse (if needed) + extract + score

<topic> is a folder name under eval/topics/.
"""
from __future__ import annotations

import argparse
import json
import sys

from app import tracing
from app.config import Settings, load_settings
from app.corpus import Corpus, build_corpus, load_topic, TOPICS_DIR
from app.evaluate import (load_gold, match_by_judge, match_by_quote, read_review_marks, score,
                          write_review_sheet)
from app.llm import LLM
from app.parse.tree import outline
from app.read_whole import read_all
from app.schemas import Claim
from app.store import RunStore


def _runs_dir(settings: Settings, name: str):
    return settings.data_dir / "topics" / name / "runs"


def cmd_parse(settings: Settings, name: str) -> None:
    build_corpus(settings, load_topic(name))


def cmd_show(settings: Settings, name: str, paper_id: str) -> None:
    nodes = Corpus(settings, name).nodes(paper_id)
    if not nodes:
        sys.exit(f"No parsed nodes for {paper_id}. Run `parse {name}` first.")
    print(outline(nodes))


def cmd_extract(settings: Settings, name: str, workers: int) -> str:
    topic = load_topic(name)
    corpus = Corpus(settings, name)
    papers = corpus.papers()
    if not papers:
        if not topic.papers:
            sys.exit(f"{name} has no papers. Add them to topic.json, or run `python -m scripts.phase3 run {name}`.")
        build_corpus(settings, topic)
        papers = corpus.papers()
    nodes = {p.paper_id: corpus.nodes(p.paper_id) for p in papers}

    store = RunStore.create(_runs_dir(settings, name), "whole-paper")
    llm = LLM(settings, run_id=f"{name}/{store.run_id}")
    print(f"Run {store.run_id}: reading {sum(bool(v) for v in nodes.values())} papers with {settings.model_for('agent')}")
    claims, coverage = read_all(llm, papers, nodes, topic.sub_questions, workers=workers,
                                cache_dir=store.run_dir / "extracted")

    store.save_models("claims", claims)
    store.save_json("coverage", coverage)
    store.save_json("receipt", {
        "mode": "whole_paper",
        "topic": topic.topic,
        "models": {"agent": settings.model_for("agent")},
        "calls": llm.totals.calls,
        "input_tokens": llm.totals.input_tokens,
        "output_tokens": llm.totals.output_tokens,
        "cost_usd": round(llm.totals.cost_usd, 5),
        "by_step": llm.totals.by_step,
    })
    passed = sum(c.status != "rejected" for c in claims)
    print(f"{len(claims)} claims, {passed} passed the quote check. "
          f"{llm.totals.input_tokens} in / {llm.totals.output_tokens} out tokens, ~${llm.totals.cost_usd:.4f}")
    print(f"Saved to {store.run_dir}")
    return store.run_id


def cmd_retry_failed(settings: Settings, name: str, run_id: str, workers: int) -> None:
    """Re-read the papers a run failed on, adding their claims to the same run (new IDs continue on)."""
    topic = load_topic(name)
    store = RunStore(_runs_dir(settings, name) / run_id)
    claims = store.load_models("claims", Claim)
    coverage = store.load_json("coverage", {})
    failed = [pid for pid, cov in coverage.items() if cov.get("read") == "failed"]
    if not failed:
        print(f"Run {run_id} has no failed papers.")
        return
    corpus = Corpus(settings, name)
    papers = [p for p in corpus.papers() if p.paper_id in failed]
    nodes = {p.paper_id: corpus.nodes(p.paper_id) for p in papers}
    llm = LLM(settings, run_id=f"{name}/{run_id}/retry")
    next_id = max((int(c.claim_id[1:]) for c in claims), default=0) + 1
    print(f"Run {run_id}: re-reading {', '.join(failed)}")
    new_claims, new_cov = read_all(llm, papers, nodes, topic.sub_questions, workers=workers, first_id=next_id,
                                   cache_dir=store.run_dir / "extracted")
    store.save_models("claims", claims + new_claims)
    store.save_json("coverage", {**coverage, **new_cov})
    receipt = store.load_json("receipt", {})
    for k in ("calls", "input_tokens", "output_tokens"):
        receipt[k] = receipt.get(k, 0) + getattr(llm.totals, k)
    receipt["cost_usd"] = round(receipt.get("cost_usd", 0) + llm.totals.cost_usd, 5)
    store.save_json("receipt", receipt)
    still = [pid for pid, cov in new_cov.items() if cov.get("read") == "failed"]
    print(f"{len(new_claims)} new claims, ~${llm.totals.cost_usd:.4f}" + (f"; still failed: {still}" if still else ""))


def _latest_run(settings: Settings, name: str) -> str:
    runs = sorted(p.name for p in _runs_dir(settings, name).glob("*-whole-paper*") if (p / "claims.json").exists())
    if not runs:
        sys.exit(f"No runs for {name}. Run `extract {name}` first.")
    return runs[-1]


def cmd_score(settings: Settings, name: str, run_id: str | None, judge: bool) -> None:
    run_id = run_id or _latest_run(settings, name)
    store = RunStore(_runs_dir(settings, name) / run_id)
    claims = store.load_models("claims", Claim)
    gold = load_gold(TOPICS_DIR / name / "gold.json")
    review_path = TOPICS_DIR / name / "reviews" / f"{run_id}.csv"

    matches = match_by_quote(gold, claims)
    if judge and gold:
        llm = LLM(settings, run_id=f"{name}/{run_id}/score")
        taken = {m.claim_id for m in matches.values() if m.claim_id}
        for g in gold:
            if matches[g.gold_id].claim_id is None:
                cid = match_by_judge(llm, g, [c for c in claims if c.claim_id not in taken])
                if cid:
                    matches[g.gold_id].claim_id, matches[g.gold_id].method = cid, "judge"
                    taken.add(cid)

    write_review_sheet(review_path, claims, matches)
    report = score(gold, claims, matches, read_review_marks(review_path))
    store.save_json("score", {"overall": report.overall, "per_paper": report.per_paper,
                              "matches": {k: vars(v) for k, v in matches.items()}})

    print(f"Run {run_id}")
    if not gold:
        print(f"No gold.json in {TOPICS_DIR / name}: recall cannot be measured yet.")
    print(f"\n{'paper':6} {'gold':>4} {'found':>5} {'recall':>6} {'missed cav':>10} {'claims':>6} {'failed chk':>10} {'precision':>9}")
    for pid, r in report.per_paper.items():
        rec = "-" if r["recall"] is None else f"{r['recall']:.0%}"
        prec = "-" if r["precision"] is None else f"{r['precision']:.0%} ({r['reviewed']})"
        print(f"{pid:6} {r['gold']:>4} {r['found']:>5} {rec:>6} {r['missed_caveats']:>10} "
              f"{r['extracted']:>6} {r['failed_quote_check']:>10} {prec:>9}")
    o = report.overall
    print("\nOverall:", json.dumps(o))
    if report.missed:
        print("\nMissed gold claims:")
        for g in report.missed:
            print(f"  {g['gold_id']} {g['paper_id']}: {g['claim']}")
    print(f"\nPrecision needs a person: mark the `correct` column (y/n) in\n  {review_path}\n"
          f"then run `score {name} --run {run_id}` again. ({o['unreviewed']} claims unreviewed)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("parse", "extract", "score", "run", "show"):
        p = sub.add_parser(c)
        p.add_argument("topic")
        if c == "show":
            p.add_argument("paper_id")
        if c in ("extract", "run"):
            p.add_argument("--workers", type=int, default=2, help="papers read in parallel")
        if c == "extract":
            p.add_argument("--retry-failed", metavar="RUN", help="re-read the papers this run failed on")
        if c in ("score", "run"):
            p.add_argument("--judge", action="store_true", help="let the verifier model match leftover gold claims")
        if c == "score":
            p.add_argument("--run", dest="run_id")
    args = ap.parse_args()
    settings = load_settings()

    if args.cmd == "parse":
        cmd_parse(settings, args.topic)
    elif args.cmd == "show":
        cmd_show(settings, args.topic, args.paper_id)
    elif args.cmd == "extract":
        if args.retry_failed:
            cmd_retry_failed(settings, args.topic, args.retry_failed, args.workers)
        else:
            cmd_extract(settings, args.topic, args.workers)
    elif args.cmd == "score":
        cmd_score(settings, args.topic, args.run_id, args.judge)
    elif args.cmd == "run":
        if not Corpus(settings, args.topic).papers():
            cmd_parse(settings, args.topic)
        run_id = cmd_extract(settings, args.topic, args.workers)
        cmd_score(settings, args.topic, run_id, args.judge)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with tracing.command("phase1 " + " ".join(sys.argv[1:])):
        main()
