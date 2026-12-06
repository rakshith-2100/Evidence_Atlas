"""Phase 3: plan, search, screen and select papers automatically.

  python -m scripts.phase3 run    <topic> [--max-papers N] [--min-keep 3] [--no-rerank] [--scouts] [--redo STEP]

Steps: plan (sub-questions, keyword queries, titles of central papers) -> search (arXiv, OpenAlex,
Semantic Scholar with a key; all in parallel, each paper screened in two stages as it arrives) ->
expand (citation chaining from the kept papers through OpenAlex, plus a second round of queries
from the best kept papers; new papers are screened) -> replan (sub-questions rewritten from what
the central kept papers are about) -> rerank (every candidate scored 0-3 per sub-question) ->
select (round-robin over sub-questions by rerank score; full texts downloaded in parallel).
The `screen` step only runs on its own with --redo screen.
  python -m scripts.phase3 score  <topic>
  python -m scripts.phase3 new    <name> "<topic text>" [--audience "..."]

<topic> is a folder under eval/topics/ with at least "topic" (and optionally
"audience"). Its hand-picked "papers", if any, are the important papers search
should find: `score` reports which were found, screened in and selected.

`run` writes the result as a new topic, <topic>-auto, with planned sub-questions,
the selected papers and their parsed trees, so phases 1 and 2 run on it as is:
  python -m scripts.phase1 extract <topic>-auto
  python -m scripts.phase2 run     <topic>-auto
Steps (plan, search, screen, select) are saved in data/topics/<topic>/search/
and skipped when done; --redo STEP redoes a step and the ones after it.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time

from app import tracing
from app.config import Settings, load_settings
from app.corpus import TOPICS_DIR, Corpus, PaperRef, Topic, load_topic, save_topic, topic_dir
from app.chain import chain
from app.llm import LLM
from app.parse.fetch import normalize_arxiv_id, normalize_pmcid
from app.planner import Plan, Query, plan_topic, refine_queries
from app.facets import replan, rerank, rerank_pool
from app.schemas import SubQuestion
from app.scout import scout_all
from app.screen import StreamScreener, importance, screen_two_stage, select_and_parse
from app.search import Candidate, SearchCache, dedupe, rank, search_all
from app.store import RunStore

STEPS = ["plan", "search", "screen", "expand", "replan", "scout", "rescreen", "rerank", "select"]
MAX_RESCREEN = 150      # papers screened again against the re-planned sub-questions
MAX_SCREEN_ROUND2 = 60  # second-round query results screened (best ranked first)
MAX_RERANK = 240        # papers scored against the re-planned sub-questions (kept first)


def _store(settings: Settings, name: str) -> RunStore:
    return RunStore(settings.data_dir / "topics" / name / "search")


def _add_usage(store: RunStore, llm: LLM, step: str, seconds: float) -> None:
    usage = store.load_json("usage", {})
    for s, u in llm.totals.by_step.items():
        prev = usage.get(s, {})
        usage[s] = {k: prev.get(k, 0) + u.get(k, 0) for k in ("calls", "input_tokens", "output_tokens", "cost_usd")}
    usage.setdefault("_seconds", {})[step] = round(seconds, 1)
    store.save_json("usage", usage)


def step_plan(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    print(f"plan: with {settings.model_for('agent')}")
    plan = plan_topic(llm, topic.topic, topic.audience)
    store.save_json("plan", plan.model_dump(mode="json"))
    for q in plan.sub_questions:
        print(f"  {q.question_id}: {q.text}")
    print(f"  {len(plan.queries)} queries: " + "; ".join(q.text for q in plan.queries))


def step_search(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    """Search all sources in parallel and screen each paper as soon as it arrives, so screening
    overlaps the (rate-limited) searching instead of waiting for it."""
    plan = Plan.model_validate(store.load_json("plan"))
    sources = "arXiv, OpenAlex" + (", Semantic Scholar" if settings.semantic_scholar_api_key else "")
    print(f"search: {len(plan.queries)} queries x {sources}; screening as results arrive")
    screener = StreamScreener(llm, topic.topic, plan.sub_questions)
    try:
        cands, report = search_all(plan.queries, settings.data_dir / "raw" / "search",
                                   settings.semantic_scholar_api_key, settings.openalex_api_key,
                                   on_hits=screener.feed)
    except BaseException:
        screener.pool.shutdown(wait=False, cancel_futures=True)
        raise
    store.save_models("candidates", cands)
    store.save_json("search_report", report)
    failed = [(r["query_id"], k) for r in report for k, v in r.items() if isinstance(v, str) and v.startswith("failed")]
    print(f"  {len(cands)} unique papers, {sum(c.parseable for c in cands)} with full text we can parse"
          + (f"; {len(failed)} source requests failed" if failed else ""))
    store.save_models("screened", rank(screener.finish(cands)))


def step_screen(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    plan = Plan.model_validate(store.load_json("plan"))
    cands = store.load_models("candidates", Candidate)
    to_screen, rest = cands[:args.max_screen], cands[args.max_screen:]
    print(f"screen: {len(to_screen)} papers" + (f" ({len(rest)} lower-ranked papers not screened)" if rest else ""))
    screened = screen_two_stage(llm, topic.topic, plan.sub_questions, to_screen)
    rest = [c.model_copy(update={"screen_reason": "not screened: below the rank cut-off"}) for c in rest]
    store.save_models("screened", screened + rest)


def step_expand(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    """Citation chaining from the kept papers, then a second round of queries built from the best
    kept papers. New candidates are screened like the first round's."""
    plan = Plan.model_validate(store.load_json("plan"))
    cands = store.load_models("screened", Candidate)
    cache_dir = settings.data_dir / "raw" / "search"
    print("expand: citation chaining through OpenAlex reference lists")
    t0 = time.perf_counter()
    updated, chained, report = chain(cands, SearchCache(cache_dir), settings.openalex_api_key)
    print(f"  chaining took {time.perf_counter() - t0:.0f}s")

    top = sorted([c for c in updated if c.screen_label == "keep"], key=importance)[:12]
    new_queries: list[Query] = refine_queries(llm, plan, [(c.title, c.abstract) for c in top]) if top else []
    print(f"  second round: {len(new_queries)} queries: " + "; ".join(q.text for q in new_queries))
    found: list[Candidate] = []
    t0 = time.perf_counter()
    if new_queries:
        found, _ = search_all(new_queries, cache_dir, settings.semantic_scholar_api_key,
                              settings.openalex_api_key, log=lambda *_: None, use_arxiv=False)

    print(f"  second-round search took {time.perf_counter() - t0:.0f}s (OpenAlex only)")
    combined = dedupe(updated + chained + found)  # earlier records first, so their screening is kept
    need = report.get("min_citing_seeds", 2)
    unscreened = [c for c in combined if c.screen_label is None]
    central = [c for c in unscreened if "chain" in c.query_ids or c.cited_in_set >= need]
    round2 = rank([c for c in unscreened if c not in central and any(q.startswith("r") for q in c.query_ids)])
    to_screen = central + round2[:MAX_SCREEN_ROUND2]
    print(f"  screening {len(to_screen)} new papers ({len(central)} from citations, "
          f"{min(len(round2), MAX_SCREEN_ROUND2)} from second-round queries)")
    screened = {c.key: c for c in screen_two_stage(llm, topic.topic, plan.sub_questions, to_screen)} if to_screen else {}
    out = rank([screened.get(c.key, c) for c in combined])
    store.save_models("screened", out)
    new_kept = [c for c in screened.values() if c.screen_label == "keep"]
    store.save_json("expansion", {**report, "queries": [q.model_dump() for q in new_queries],
                                  "screened": len(to_screen), "kept": len(new_kept)})
    for c in sorted(new_kept, key=importance)[:10]:
        how = f"cited by {c.cited_in_set} kept papers" if c.cited_in_set else "second-round query"
        print(f"  + kept: {c.title[:70]} ({how})")


def step_replan(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    """Sub-questions from what the literature found is actually about (the first plan is a guess)."""
    cands = store.load_models("screened", Candidate)
    print(f"replan: sub-questions from the central kept papers, with {settings.model_for('agent')}")
    questions, assigned = replan(llm, topic.topic, cands)
    store.save_json("facets", {"sub_questions": [q.model_dump(mode="json") for q in questions],
                               "assigned": assigned})


def step_scout(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    """One scout sub-agent per re-planned sub-question, in parallel, each searching until it saturates."""
    questions = [SubQuestion.model_validate(q) for q in store.load_json("facets")["sub_questions"]]
    cands = store.load_models("screened", Candidate)
    print(f"scout: {len(questions)} scouts in parallel ({settings.model_for('collector')}, OpenAlex tools)")
    found, report = scout_all(llm, topic.topic, questions, cands, SearchCache(settings.data_dir / "raw" / "search"),
                              settings.openalex_api_key)
    store.save_models("screened", rank(dedupe(cands + found)))  # earlier records first: their screening is kept
    store.save_json("scouts", report)


def step_rescreen(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    """Screening judged every paper against the first plan, which drifts: for QKV it dropped vLLM and H2O
    as "not about query, key and value vectors". Papers screening did not keep but that matter (maybe
    papers, and dropped papers cited by kept papers) are screened again against the re-planned sub-questions."""
    questions = [SubQuestion.model_validate(q) for q in store.load_json("facets")["sub_questions"]]
    cands = store.load_models("screened", Candidate)
    need = (store.load_json("expansion") or {}).get("min_citing_seeds", 2)
    redo = sorted([c for c in cands if c.abstract.strip() and (
        c.screen_label == "maybe" or (c.screen_label == "drop" and c.cited_in_set >= need))],
        key=importance)[:MAX_RESCREEN]
    print(f"rescreen: {len(redo)} maybe and central dropped papers against the re-planned sub-questions")
    again = {c.key: c for c in screen_two_stage(llm, topic.topic, questions, redo)}
    changed = [(c, again[c.key]) for c in redo if again[c.key].screen_label != c.screen_label]
    out = []
    for c in cands:
        n = again.get(c.key)
        out.append(c if n is None else c.model_copy(update={
            "screen_label": n.screen_label, "question_ids": n.question_ids,
            "screen_reason": f"re-screened against the re-planned sub-questions: {n.screen_reason}"[:400]}))
    store.save_models("screened", out)
    store.save_json("rescreen", {"screened": len(redo), "changed": [
        {"title": a.title, "from": a.screen_label, "to": b.screen_label} for a, b in changed]})
    for a, b in sorted(changed, key=lambda p: importance(p[0]))[:8]:
        print(f"  {a.screen_label} -> {b.screen_label}: {a.title[:70]}")


def step_rerank(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    facets = store.load_json("facets")
    questions = [SubQuestion.model_validate(q) for q in facets["sub_questions"]]
    cands = store.load_models("screened", Candidate)
    need = (store.load_json("expansion") or {}).get("min_citing_seeds", 2)
    pool = sorted(rerank_pool(cands, need), key=lambda c: (c.screen_label != "keep", *importance(c)))[:MAX_RERANK]
    print(f"rerank: {len(pool)} papers x {len(questions)} sub-questions with {settings.model_for('verify')}")
    scores = rerank(llm, topic.topic, questions, pool, assigned=facets.get("assigned"))
    store.save_json("rerank", scores)


def auto_max_papers(n_questions: int) -> int:
    return min(10, max(6, n_questions + 2))


def step_select(settings: Settings, topic: Topic, store: RunStore, llm: LLM, args) -> None:
    plan = Plan.model_validate(store.load_json("plan"))
    cands = store.load_models("screened", Candidate)
    facets, scores = store.load_json("facets"), store.load_json("rerank")
    questions = ([SubQuestion.model_validate(q) for q in facets["sub_questions"]]
                 if facets and scores else plan.sub_questions)
    max_papers = args.max_papers or auto_max_papers(len(questions))
    auto_name = f"{topic.name}-auto"
    how = "round-robin over the re-planned sub-questions" if scores else "coverage, then importance"
    print(f"select: up to {max_papers} papers with parseable full text ({how}) -> topic {auto_name}")
    papers, nodes, cands = select_and_parse(cands, settings.data_dir / "raw", max_papers, args.min_keep,
                                            question_ids=[q.question_id for q in questions],
                                            scores=scores or None)
    store.save_models("screened", cands)

    corpus = Corpus(settings, auto_name)
    for pid, ns in nodes.items():
        corpus.save_nodes(pid, ns)
    corpus.store.save_models("papers", papers)
    refs = [PaperRef(paper_id=p.paper_id, source="arxiv" if p.arxiv_id else "pmc",
                     id=p.arxiv_id or (p.url or "").rstrip("/").split("/")[-1]) for p in papers]
    auto = Topic(name=auto_name, topic=topic.topic, audience=topic.audience, sub_questions=questions,
                 papers=refs, origin="auto", source_topic=topic.name)
    path = save_topic(auto)
    print(f"  {len(papers)} papers selected; topic written to {path}")


def known_keys(topic: Topic) -> dict[str, str]:
    """Hand-picked papers as candidate keys: {key: 'P01 arxiv:...'}."""
    out = {}
    for ref in topic.papers:
        if ref.source == "arxiv":
            out[f"arxiv:{normalize_arxiv_id(ref.id)}"] = f"{ref.paper_id} arxiv:{ref.id}"
        else:
            out[f"pmc:{normalize_pmcid(ref.id)}"] = f"{ref.paper_id} pmc:{ref.id}"
    return out


def write_screen_sheet(path, cands: list[Candidate]) -> None:
    """One row per screened paper; a person fills `your_label` (keep/maybe/drop). Earlier marks are kept."""
    old = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            old = {r["key"]: r.get("your_label", "") for r in csv.DictReader(f)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "title", "year", "label", "reason", "questions", "selected", "your_label"])
        for c in cands:
            if c.screen_label is None:
                continue
            w.writerow([c.key, c.title, c.year or "", c.screen_label, c.screen_reason, " ".join(c.question_ids),
                        c.selected_as or "", old.get(c.key, "")])


def cmd_score(settings: Settings, name: str) -> None:
    topic = load_topic(name)
    store = _store(settings, name)
    cands = store.load_models("screened", Candidate) or store.load_models("candidates", Candidate)
    if not cands:
        sys.exit(f"No search results for {name}. Run `phase3 run {name}` first.")
    known = known_keys(topic)
    by_key = {}
    for c in cands:
        if c.arxiv_id:
            by_key[f"arxiv:{c.arxiv_id}"] = c
        if c.pmcid:
            by_key[f"pmc:{c.pmcid}"] = c

    rank = {c.key: i + 1 for i, c in enumerate(cands)}
    plan = store.load_json("plan", {})
    expansion = store.load_json("expansion", {})
    qtext = {q["query_id"]: (f"title \"{q['text']}\"" if q.get("kind") == "title" else q["text"])
             for q in plan.get("queries", []) + expansion.get("queries", [])}
    qtext["chain"] = "citation chaining"
    print(f"Search for {name}: {len(cands)} unique papers")
    counts = {k: sum(c.screen_label == k for c in cands) for k in ("keep", "maybe", "drop")}
    print(f"Screened: {counts['keep']} keep, {counts['maybe']} maybe, {counts['drop']} drop; "
          f"selected {sum(bool(c.selected_as) for c in cands)}")
    found = screened_in = selected = 0
    if known:
        print(f"\nImportant papers (hand-picked in topic.json): {len(known)}")
        for key, label in known.items():
            c = by_key.get(key)
            if c is None:
                print(f"  {label}: NOT FOUND by search")
                continue
            found += 1
            screened_in += c.screen_label == "keep"
            selected += bool(c.selected_as)
            queries = ", ".join(qtext.get(q, q) for q in c.query_ids[:3])
            cited = f"; cited by {c.cited_in_set} kept papers" if c.cited_in_set else ""
            print(f"  {label}: found (rank {rank[c.key]}, {'/'.join(c.sources)}; by {queries}{cited})\n"
                  f"      screen: {c.screen_label} - {c.screen_reason}\n"
                  f"      selected: {c.selected_as or 'no'}{' - ' + c.parse_note if c.parse_note else ''}")
        n = len(known)
        print(f"\nFound {found}/{n} ({found / n:.0%}), kept by screening {screened_in}/{n}, selected {selected}/{n}")
    else:
        print("No hand-picked papers in topic.json, so search recall cannot be measured.")

    sheet = (topic_dir(name) or TOPICS_DIR) / name / "reviews" / "screening.csv"
    write_screen_sheet(sheet, cands)
    marks = {}
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        marks = {r["key"]: r["your_label"].strip().lower() for r in csv.DictReader(f) if r["your_label"].strip()}
    agree = sum(1 for c in cands if c.key in marks and marks[c.key] == c.screen_label)
    print(f"\nScreening agreement needs a person: fill `your_label` (keep/maybe/drop) in\n  {sheet}\n"
          + (f"Agreement so far: {agree}/{len(marks)} ({agree / len(marks):.0%})" if marks else "(no rows marked yet)"))
    usage = store.load_json("usage", {})
    cost = sum(v.get("cost_usd", 0) for k, v in usage.items() if not k.startswith("_"))
    print(f"Model cost for planning and screening: ~${cost:.4f}")
    store.save_json("score", {"known": len(known), "found": found, "kept": screened_in, "selected": selected,
                              "candidates": len(cands), **counts})


def cmd_run(settings: Settings, name: str, args) -> None:
    topic = load_topic(name)
    if not settings.openalex_api_key:
        print("warning: no OPENALEX_API_KEY. Without a key OpenAlex shares a small daily budget per IP address "
              "(about 100 searches), which one run nearly uses up. A free key: https://openalex.org/settings/api\n")
    store = _store(settings, name)
    outputs = {"plan": "plan", "search": "screened", "screen": "screened", "expand": "expansion",
               "replan": "facets", "scout": "scouts", "rescreen": "rescreen", "rerank": "rerank", "select": None}
    funcs = {"plan": step_plan, "search": step_search, "screen": step_screen, "expand": step_expand,
             "replan": step_replan, "scout": step_scout, "rescreen": step_rescreen, "rerank": step_rerank,
             "select": step_select}
    v2 = ("replan", "scout", "rescreen", "rerank")
    # Scouts are opt-in: on both test topics they cost ~1 min and ~$0.04 for 1 new paper in total.
    no_rerank, no_scouts = getattr(args, "no_rerank", False), not getattr(args, "scouts", False)
    redo_from = STEPS.index(args.redo) if args.redo else len(STEPS)
    for s in v2:  # stale outputs must not steer selection after a redo or when skipped
        if STEPS.index(s) >= redo_from or no_rerank or (s == "scout" and no_scouts):
            store.delete(outputs[s])
    ran: set[str] = set()
    for i, step in enumerate(STEPS):
        out = outputs[step]
        if step == "screen" and "search" in ran:
            continue  # search screened its results as they arrived
        if (step in v2 and no_rerank) or (step == "scout" and no_scouts):
            continue
        if out and store.load_json(out) is not None and i < redo_from:
            print(f"{step}: done already, skipped")
            continue
        ran.add(step)
        llm = LLM(settings, run_id=f"{name}/search/{step}")
        t0 = time.perf_counter()
        funcs[step](settings, topic, store, llm, args)
        _add_usage(store, llm, step, time.perf_counter() - t0)
        print(f"  {time.perf_counter() - t0:.0f}s" + (f", ~${llm.totals.cost_usd:.4f}" if llm.totals.calls else ""))
    print()
    cmd_score(settings, name)


def cmd_new(name: str, text: str, audience: str) -> None:
    path = save_topic(Topic(name=name, topic=text, audience=audience))
    print(f"Created {path}. Add hand-picked papers under \"papers\" to measure search recall, then run:\n"
          f"  python -m scripts.phase3 run {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("topic")
    p.add_argument("--max-papers", type=int, default=None, help="default: 6-10, from the number of sub-questions")
    p.add_argument("--min-keep", type=int, default=3, help="reopen `maybe` papers if fewer kept papers parse")
    p.add_argument("--max-screen", type=int, default=400, help="(--redo screen only) screen at most this many")
    p.add_argument("--no-rerank", action="store_true", help="skip replan/scout/rerank; select as before")
    p.add_argument("--scouts", action="store_true",
                   help="run scout sub-agents per sub-question (off by default: little gain when search saturates)")
    p.add_argument("--redo", choices=STEPS)
    p = sub.add_parser("score")
    p.add_argument("topic")
    p = sub.add_parser("new")
    p.add_argument("name")
    p.add_argument("text")
    p.add_argument("--audience", default="curious non-specialist")
    args = ap.parse_args()
    if args.cmd == "new":
        cmd_new(args.name, args.text, args.audience)
        return
    settings = load_settings()
    if args.cmd == "run":
        cmd_run(settings, args.topic, args)
    else:
        cmd_score(settings, args.topic)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    with tracing.command("phase3 " + " ".join(sys.argv[1:])):
        main()
