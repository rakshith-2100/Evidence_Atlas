"""Phase 5: the full evidence page, from a topic to one traceable page.

  python -m scripts.phase5 run    <topic> [--reader auto|whole|agent] [--from RUN] [--search]
                                          [--run PAGE_RUN] [--redo STEP] [--writer MODEL]
  python -m scripts.phase5 render <topic> [--run PAGE_RUN]
  python -m scripts.phase5 trace  <topic> [--run PAGE_RUN]

`run` does everything still missing, in order:
  --search          plan, search and screen papers first (phase 3); the page is then built
                    for <topic>-auto
  read              claims from the latest run of the chosen reader, or a new one:
                    whole = read each paper whole (phase 1), agent = Deep Agents with search (phase 4),
                    auto  = the architecture's routing rule: whole if at most 12 papers and each
                            under 60k tokens (was 10 and 20k), else agent
  verify, compare   as in phase 2
  fill              each open gap gets a scout sub-agent; the best new paper per gap is parsed, read
                    whole and verified, then compare runs again (at most 2 rounds; only with --fill)
  evidence          evidence balance + gap map + study types, every judgement checked by the verifier
  concepts          the terms the reader needs, each explained from a quoted passage and verified
  write             the design agent plans the layout (concepts, figures, tables, key numbers; the
                    article-design skill), then the writer follows the plan
  check             as in phase 2: every sentence, table cell and key number checked
  page              render, then check in code that every clickable item traces to a passage

Steps already done in a page run are skipped; --run resumes one, --redo STEP redoes a
step and the ones after it.
"""
from __future__ import annotations

import argparse
import sys
import time
from argparse import Namespace
from collections import Counter

from app import tracing
from app.config import Settings, load_settings
from app.corpus import Corpus, PaperRef, build_corpus, load_topic, parse_ref, save_topic
from app.concepts import build_concepts
from app.design import FigureAsset, figure_assets, plan_article, plan_text
from app.evidence import build_evidence
from app.llm import LLM
from app.read_whole import read_all
from app.render.page import render_page
from app.schemas import Article, Claim, Concept, EvidenceView, Gap, Node, Paper, SubQuestion
from app.scout import scout_all
from app.screen import _meta, _ref
from app.search import Candidate, SearchCache
from app.store import RunStore
from app.traceability import claim_trace, trace_page
from app.verify.claim_verifier import verify_claims
from app.write import units, write_article
from scripts import phase2
from scripts.phase1 import _runs_dir, cmd_extract

STEPS = ["verify", "compare", "fill", "evidence", "concepts", "write", "check"]
OUTPUTS = {**phase2.OUTPUTS, "fill": ["fill"], "evidence": ["evidence"], "concepts": ["concepts"],
           "write": ["plan", "article_draft"]}
# Routing: whole-paper reading up to 12 papers of up to 60k tokens each (was 10 and 20k). On qkv-llm-auto
# one 30k-token paper sent the topic to the agent, which got 22 supported claims in ~20 min; whole-paper
# reading of the same papers got 143 in ~6 min for $0.19. DeepSeek reads 60k tokens without trouble.
ROUTE_MAX_PAPERS, ROUTE_MAX_TOKENS = 12, 60_000
READER_SUFFIX = {"whole": "whole-paper", "agent": "agentic"}


def choose_reader(papers: list[Paper], nodes: dict[str, list[Node]]) -> tuple[str, str]:
    """Routing rule (architecture section 2). Returns (reader, why)."""
    sizes = {p.paper_id: sum(n.token_count for n in nodes.get(p.paper_id, [])) for p in papers}
    biggest = max(sizes.values(), default=0)
    if len(papers) <= ROUTE_MAX_PAPERS and biggest < ROUTE_MAX_TOKENS:
        return "whole", f"{len(papers)} papers, largest {biggest:,} tokens: short enough to read whole"
    return "agent", (f"{len(papers)} papers, largest {biggest:,} tokens: over the limit "
                     f"({ROUTE_MAX_PAPERS} papers, {ROUTE_MAX_TOKENS:,} tokens each), so search and read parts")


def latest(settings: Settings, name: str, reader: str) -> str | None:
    runs = sorted(p.name for p in _runs_dir(settings, name).glob(f"*-{READER_SUFFIX[reader]}")
                  if (p / "claims.json").exists())
    return runs[-1] if runs else None


def stale_claims(corpus: Corpus, run: RunStore) -> str:
    """'' if every kept claim of the run still traces to the current corpus, else a short reason."""
    nodes = {n.node_id: n for p in corpus.papers() for n in corpus.nodes(p.paper_id)}
    kept = [c for c in run.load_models("claims", Claim) if c.status == "kept"]
    bad = Counter(c.paper_id for c in kept if claim_trace(c, nodes))
    if not bad:
        return ""
    return (f"{sum(bad.values())} of {len(kept)} kept claims no longer trace to the corpus, from "
            + ", ".join(f"{p} ({n})" for p, n in sorted(bad.items())))


def read_claims(settings: Settings, name: str, reader: str) -> str:
    """A claims run for this reader: the latest one, or a new one."""
    corpus = Corpus(settings, name)
    if not corpus.papers():
        topic = load_topic(name)
        if not topic.papers:
            sys.exit(f"{name} has no papers. Add them to topic.json, or use --search.")
        build_corpus(settings, topic)
    if reader == "auto":
        papers = corpus.papers()
        reader, why = choose_reader(papers, {p.paper_id: corpus.nodes(p.paper_id) for p in papers})
        print(f"reader: {reader} ({why})")
    run = latest(settings, name, reader)
    if run:
        stale = stale_claims(corpus, RunStore(_runs_dir(settings, name) / run))
        if not stale:
            print(f"read: using claims from {run}")
            return run
        # The corpus changed since that run (phase 3 re-selected papers, or --fill added some): its claims
        # point at passages that are gone or different, and would not trace on the page.
        print(f"read: {run} is stale ({stale}); reading again")
    print(f"read: no {reader} run yet, reading now")
    if reader == "whole":
        return cmd_extract(settings, name, workers=2)
    from scripts.phase4 import cmd_run as agent_run  # noqa: PLC0415  (loads Deep Agents only when used)
    from app.agent.deep import Budget  # noqa: PLC0415
    b = Budget()
    return agent_run(settings, name, None, b.max_steps, b.workers, b.max_runs)


def open_run(settings: Settings, name: str, run_id: str | None, from_run: str | None, reader: str,
             writer: str | None) -> RunStore:
    if run_id:
        store = RunStore(_runs_dir(settings, name) / run_id)
        if store.load_json("source") is None:
            sys.exit(f"{store.run_dir} is not a page run")
        return store
    from_run = from_run or read_claims(settings, name, reader)
    store = RunStore.create(_runs_dir(settings, name), "page")
    store.save_json("source", {"claims_run": from_run, "writer": writer or settings.model_for("write")})
    return store


def step_evidence(ctx: phase2.Ctx, llm: LLM) -> None:
    print(f"evidence: balance and gap map with {ctx.settings.model_for('agent')}, "
          f"checked by {ctx.settings.model_for('verify')}")
    groups, gaps = phase2._groups_gaps(ctx)
    view = build_evidence(llm, ctx.topic.sub_questions, ctx.claims(), ctx.paper_by_id, gaps)
    ctx.store.save_json("evidence", view.model_dump(mode="json"))
    for r in view.removed:
        print(f"  removed {r.what}: {r.text[:90]} -- {r.problem[:90]}")


FILL_ROUNDS = 2         # gap -> search -> read -> compare loops
FILL_MAX_GAPS = 4       # open gaps searched per round
FILL_PER_ROUND = 3      # new papers added per round at most


def _as_candidate(p: Paper) -> Candidate:
    return Candidate(key=p.paper_id, title=p.title, arxiv_id=p.arxiv_id, doi=p.doi)


def fill_round(ctx: phase2.Ctx, llm: LLM, gaps: list[Gap], log=print,
               extra_questions: list[SubQuestion] | None = None) -> list[str]:
    """One round: a scout per open gap, the best new paper per gap is parsed, read and verified.
    Returns the new paper IDs (empty when nothing was added). `extra_questions`: also read the new
    papers for these (the chat's deep dive passes the reader's question)."""
    s = ctx.settings
    by_q = {q.question_id: q for q in ctx.topic.sub_questions}
    asks = [SubQuestion(question_id=g.question_id,
                        text=f"{g.description} (part of: {by_q[g.question_id].text})" if g.question_id in by_q
                        else g.description) for g in gaps[:FILL_MAX_GAPS]]
    log(f"  scouting {len(asks)} open gaps: " + "; ".join(g.description[:60] for g in gaps[:FILL_MAX_GAPS]))
    found, _ = scout_all(llm, ctx.topic.topic, asks, [_as_candidate(p) for p in ctx.papers],
                         SearchCache(s.data_dir / "raw" / "search"), s.openalex_api_key, log=log)
    have = {k for p in ctx.papers for k in (p.arxiv_id, p.doi) if k}
    per_gap: dict[str, list[Candidate]] = {}
    for c in found:
        if c.parseable and not ({c.arxiv_id, c.doi} & have):
            per_gap.setdefault(c.question_ids[0], []).append(c)
    picks: list[Candidate] = []
    for cs in per_gap.values():  # the most cited shortlisted paper per gap first
        for c in sorted(cs, key=lambda c: -(c.citations or 0)):
            if c.key not in {x.key for x in picks}:
                picks.append(c)
                break
    corpus = Corpus(s, ctx.name)
    new: list[Paper] = []
    next_n = max((int(p.paper_id[1:]) for p in ctx.papers), default=0) + 1
    for c in picks[:FILL_PER_ROUND]:
        pid = f"P{next_n:02d}"
        try:
            paper, ns, _ = parse_ref(s.data_dir / "raw", _ref(c, pid), "keep", c.screen_reason, meta=_meta(c))
        except Exception as e:
            log(f"  skip {c.title[:60]}: {str(e)[:80]}")
            continue
        if paper.parse_quality == "poor":
            log(f"  skip {c.title[:60]}: parse too poor")
            continue
        corpus.save_nodes(pid, ns)
        ctx.nodes[pid] = ns
        new.append(paper)
        next_n += 1
        log(f"  + {pid} {paper.title[:70]} ({c.screen_reason[:60]})")
    if not new:
        return []
    ctx.papers += new
    ctx.paper_by_id.update({p.paper_id: p for p in new})
    corpus.store.save_models("papers", ctx.papers)
    topic = ctx.topic.model_copy(update={"papers": ctx.topic.papers + [
        PaperRef(paper_id=p.paper_id, source="arxiv" if p.arxiv_id else "pmc",
                 id=p.arxiv_id or (p.url or "").rstrip("/").split("/")[-1]) for p in new]})
    save_topic(topic)
    ctx.topic = topic

    claims = ctx.claims()
    first = max((int(c.claim_id[1:]) for c in claims), default=0) + 1
    new_claims, new_cov = read_all(llm, new, {p.paper_id: ctx.nodes[p.paper_id] for p in new},
                                   ctx.topic.sub_questions + (extra_questions or []), workers=3, first_id=first,
                                   cache_dir=ctx.store.run_dir / "extracted")
    checked = verify_claims(llm, new_claims, ctx.paper_by_id, ctx.nodes)
    ctx.store.save_models("claims", claims + checked)
    ctx.coverage = {**ctx.coverage, **new_cov}
    ctx.store.save_json("coverage", ctx.coverage)
    log(f"  read {len(new)} new papers: {len(checked)} claims, "
        f"{sum(c.status == 'kept' for c in checked)} kept after verification")
    return [p.paper_id for p in new]


def step_fill(ctx: phase2.Ctx, llm: LLM) -> None:
    """Close the loop from gaps back to search (like a researcher who notices a hole and goes looking)."""
    report = []
    for rnd in range(1, FILL_ROUNDS + 1):
        _, gaps = phase2._groups_gaps(ctx)
        open_gaps = [g for g in gaps if g.status == "open"]
        if not open_gaps:
            print(f"fill: no open gaps" + (" left" if rnd > 1 else ""))
            break
        print(f"fill: round {rnd}, {len(open_gaps)} open gaps")
        added = fill_round(ctx, llm, open_gaps)
        report.append({"round": rnd, "open_gaps": len(open_gaps), "added": added})
        if not added:
            print("  no new papers found for the gaps")
            break
        phase2.step_compare(ctx, llm, reuse=True)
    ctx.store.save_json("fill", report)


def step_concepts(ctx: phase2.Ctx, llm: LLM) -> None:
    """Terms the reader needs, each explained from a passage of the papers and verified."""
    print(f"concepts: terms with {ctx.settings.model_for('agent')}, checked by {ctx.settings.model_for('verify')}")
    concepts, dropped = build_concepts(llm, ctx.topic.topic, ctx.topic.audience, ctx.topic.sub_questions,
                                       ctx.claims(), ctx.paper_by_id, ctx.nodes)
    ctx.store.save_models("concepts", concepts)
    ctx.store.save_json("concepts_dropped", dropped)
    print(f"  {len(concepts)} concepts explained from the papers, {len(dropped)} terms dropped")


def load_figures(ctx: phase2.Ctx) -> list[FigureAsset]:
    return [FigureAsset.model_validate(f) for f in ctx.store.load_json("figures", [])]


def step_write(ctx: phase2.Ctx, llm: LLM) -> None:
    """The design agent plans the layout (sections, concepts, figures, tables, key numbers), then the
    writer writes to the plan. Every ID in the plan and the article is checked in code."""
    groups, gaps = phase2._groups_gaps(ctx)
    open_gaps = [g for g in gaps if g.status == "open"]
    concepts = ctx.store.load_models("concepts", Concept)
    figures = figure_assets(ctx.claims(), ctx.paper_by_id, ctx.nodes, ctx.settings.data_dir / "raw")
    ctx.store.save_json("figures", [f.model_dump(mode="json") for f in figures])
    print(f"design: layout with {ctx.settings.model_for('agent')} ({len(concepts)} concepts, {len(figures)} figures, "
          f"{sum(f.may_show for f in figures)} may be shown)")
    plan = plan_article(llm, ctx.topic.topic, ctx.topic.audience, ctx.topic.sub_questions, ctx.claims(), groups,
                        open_gaps, concepts, figures, ctx.paper_by_id)
    ctx.store.save_json("plan", plan.model_dump(mode="json"))
    print("  " + plan_text(plan).replace("\n", "\n  "))
    print(f"write: with {ctx.settings.model_for('write')}, following the plan")
    dropped: list[dict] = []
    article = write_article(llm, ctx.topic.topic, ctx.topic.audience, ctx.topic.sub_questions, ctx.claims(),
                            groups, gaps, ctx.paper_by_id, dropped=dropped, plan=plan_text(plan),
                            concepts=concepts, figures=figures)
    ctx.store.save_json("article_draft", article.model_dump(mode="json"))
    ctx.store.save_json("write_dropped", dropped)
    kinds = [b.type for b in article.blocks]
    print(f"  {len(units(article))} checkable units, {len(article.cited_claim_ids())} claims cited; "
          f"{kinds.count('figure')} figures, {kinds.count('table')} tables, {kinds.count('key_number')} key numbers"
          + (f"; {len(dropped)} uncited sentences dropped" if dropped else ""))


FUNCS = {"verify": phase2.step_verify, "compare": phase2.step_compare, "fill": step_fill,
         "evidence": step_evidence, "concepts": step_concepts, "write": step_write, "check": phase2.step_check}


def cmd_page(ctx: phase2.Ctx) -> dict:
    html, trace = build_page(ctx)
    path = ctx.store.run_dir / "page.html"
    path.write_text(html, encoding="utf-8")
    status = "all traced" if not trace["problems"] else f"{len(trace['problems'])} NOT traced"
    print(f"traceability: {trace['traced']}/{trace['items']} clickable items lead to a checked passage "
          f"({status}); {trace['transitions']} transitions")
    for p in trace["problems"]:
        print(f"  not traced: {p['where']}: {p['problem'][:120]}")
    print(f"page: {path}")
    return trace


def build_page(ctx: phase2.Ctx, chat: bool = False) -> tuple[str, dict]:
    """The page HTML and its traceability result. chat=True adds the chat drawer (scripts/chat.py)."""
    article = Article.model_validate(ctx.store.load_json("article"))
    groups, gaps = phase2._groups_gaps(ctx)
    evidence = EvidenceView.model_validate(ctx.store.load_json("evidence", {}))
    receipt = phase2.build_receipt(ctx)
    src = ctx.source.load_json("receipt", {})
    receipt["reader"] = src.get("mode", "")
    receipt["models"] = {**receipt["models"], "evidence": ctx.settings.model_for("agent"),
                         "study type": ctx.settings.model_for("screen")}
    receipt["seconds"] = ctx.store.load_json("timings", {})
    concepts = ctx.store.load_models("concepts", Concept)
    figures = load_figures(ctx)
    trace = trace_page(article, ctx.claims(), ctx.nodes, evidence, concepts=concepts, figures=figures,
                       papers=ctx.paper_by_id)
    ctx.store.save_json("trace", trace)
    ctx.store.save_json("receipt", receipt)
    floor = phase2.floor_sentences(ctx) + [
        {"text": f"Concept not explained: {d['term']}", "problem": d["problem"]}
        for d in ctx.store.load_json("concepts_dropped", [])]
    html = render_page(article, ctx.claims(), ctx.papers, ctx.nodes, groups, gaps, ctx.coverage, receipt,
                       floor, ctx.topic.topic, ctx.topic.sub_questions,
                       evidence=evidence, trace=trace, concepts=concepts, figures=figures, chat=chat)
    return html, trace


def cmd_run(settings: Settings, name: str, args: Namespace) -> None:
    if args.search:
        from scripts import phase3  # noqa: PLC0415
        phase3.cmd_run(settings, name, Namespace(max_papers=args.max_papers, min_keep=3, max_screen=400, redo=None,
                                                         no_rerank=False, scouts=False))
        name = f"{name}-auto"
        print(f"\nBuilding the page for {name}")
    store = open_run(settings, name, args.run_id, args.from_run, args.reader, args.writer)
    writer = args.writer or store.load_json("source", {}).get("writer")
    if writer:
        settings = phase2.with_writer(settings, writer)
    ctx = phase2.Ctx(settings, name, store)
    print(f"Page run {store.run_id} (claims from {ctx.source.run_id})")
    redo_from = STEPS.index(args.redo) if args.redo else len(STEPS)
    for i, step in enumerate(STEPS):
        if step == "fill" and not getattr(args, "fill", False):
            continue
        if all(store.load_json(n) is not None for n in OUTPUTS[step]) and i < redo_from:
            print(f"{step}: done already, skipped")
            continue
        llm = LLM(settings, run_id=f"{name}/{store.run_id}/{step}")
        t0 = time.perf_counter()
        FUNCS[step](ctx, llm)
        phase2._add_usage(store, llm, time.perf_counter() - t0, step)
        print(f"  {time.perf_counter() - t0:.0f}s, ~${llm.totals.cost_usd:.4f}")
    cmd_page(ctx)
    r = store.load_json("receipt")
    print(f"Total for the topic, reading included: ~${r['cost_usd']:.3f}, {r['calls']} calls. "
          f"Sentences: {r['sentences']['first_pass_pct']} supported on the first pass, "
          f"{r['sentences']['final_pct']} in the final check.")


def _page_run(settings: Settings, name: str, run_id: str | None) -> phase2.Ctx:
    if run_id is None:
        runs = sorted(p.name for p in _runs_dir(settings, name).glob("*-page") if (p / "article.json").exists())
        if not runs:
            sys.exit(f"No finished page run for {name}: run `phase5 run {name}` first.")
        run_id = runs[-1]
    return phase2.Ctx(settings, name, RunStore(_runs_dir(settings, name) / run_id))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("topic")
    p.add_argument("--reader", choices=["auto", "whole", "agent"], default="auto")
    p.add_argument("--from", dest="from_run", help="claims run to build from (default: latest of the reader)")
    p.add_argument("--search", action="store_true", help="find papers first (phase 3), then build <topic>-auto")
    p.add_argument("--max-papers", type=int, default=None,
                   help="with --search: papers to select (default 6-10, from the sub-questions)")
    p.add_argument("--run", dest="run_id", help="resume this page run")
    p.add_argument("--redo", choices=STEPS)
    p.add_argument("--writer")
    p.add_argument("--fill", action="store_true",
                   help="run the gap -> search -> read loop (off by default: on qkv it cost 2/3 of the page to close 2 gaps)")
    for c in ("render", "trace"):
        p = sub.add_parser(c)
        p.add_argument("topic")
        p.add_argument("--run", dest="run_id")
    args = ap.parse_args()
    settings = load_settings()
    if args.cmd == "run":
        cmd_run(settings, args.topic, args)
    else:
        trace = cmd_page(_page_run(settings, args.topic, args.run_id))
        if args.cmd == "trace" and trace["problems"]:
            sys.exit(1)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    with tracing.command("phase5 " + " ".join(sys.argv[1:])):
        main()
