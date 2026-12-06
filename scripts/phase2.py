"""Phase 2: claim verifier, comparer, writer, sentence verifier, simple page.

  python -m scripts.phase2 run     <topic> [--from RUN] [--run ARTICLE_RUN] [--writer MODEL] [--redo STEP]
  python -m scripts.phase2 render  <topic> [--run ARTICLE_RUN]
  python -m scripts.phase2 bakeoff <topic> [--run ARTICLE_RUN] [--writers a,b,c]

`run` starts from the latest phase 1 (whole-paper) run, or --from RUN, and makes
a new article run. Steps whose output already exists are skipped, so --run
resumes a run; --redo STEP (verify, compare, write, check) redoes a step and
everything after it.

`bakeoff` gives each writer candidate the same verified claims, groups and gaps,
and reports sentence support, length and cost (architecture section 3).
"""
from __future__ import annotations

import argparse
import dataclasses
import re
import sys
import time
from app import tracing
from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace
from datetime import datetime, timezone

from app.compare import check_gaps, compare_all, compare_basis
from app.config import WRITER_CANDIDATES, Settings, load_settings
from app.corpus import Corpus, load_topic
from app.llm import LLM
from app.render.page import render_page
from app.schemas import Article, Claim, ClaimGroup, Gap
from app.store import RunStore
from app.verify.claim_verifier import verify_claims
from app.verify.sentence_verifier import SentenceCheck, check_and_fix, check_units, support_rate
from app.write import units, write_article
from scripts.phase1 import _latest_run, _runs_dir, cmd_extract

STEPS = ["verify", "compare", "write", "check"]
OUTPUTS = {"verify": ["claims"], "compare": ["groups", "gaps"], "write": ["article_draft"],
           "check": ["article", "sentence_checks", "final_checks", "cut"]}


class Ctx:
    """Everything one article run needs, loaded once."""

    def __init__(self, settings: Settings, name: str, store: RunStore):
        self.settings, self.name, self.store = settings, name, store
        self.topic = load_topic(name)
        corpus = Corpus(settings, name)
        self.papers = corpus.papers()
        self.paper_by_id = {p.paper_id: p for p in self.papers}
        self.nodes = {p.paper_id: corpus.nodes(p.paper_id) for p in self.papers}
        src = store.load_json("source")
        self.source = RunStore(_runs_dir(settings, name) / src["claims_run"])
        # A page run that added papers (phase 5 fill) keeps its own, larger coverage.
        self.coverage = store.load_json("coverage") or self.source.load_json("coverage", {})

    def claims(self) -> list[Claim]:
        return self.store.load_models("claims", Claim)

    def kept(self) -> dict[str, Claim]:
        return {c.claim_id: c for c in self.claims() if c.status == "kept"}


def _has(store: RunStore, step: str) -> bool:
    return all(store.load_json(n) is not None for n in OUTPUTS[step])


def _add_usage(store: RunStore, llm: LLM, seconds: float, step: str) -> None:
    """usage.json: tokens and cost per model step; timings.json: seconds per pipeline step."""
    usage = store.load_json("usage", {})
    for s, u in llm.totals.by_step.items():
        prev = usage.get(s, {})
        usage[s] = {k: prev.get(k, 0) + u.get(k, 0) for k in ("calls", "input_tokens", "output_tokens", "cost_usd")}
    store.save_json("usage", usage)
    timings = store.load_json("timings", {})
    timings[step] = round(timings.get(step, 0) + seconds, 1)
    store.save_json("timings", timings)


# ------------------------------------------------------------------ steps

def step_verify(ctx: Ctx, llm: LLM) -> None:
    claims = ctx.source.load_models("claims", Claim)
    pending = sum(c.status == "pending" for c in claims)
    print(f"verify: {pending} claims with {ctx.settings.model_for('verify')}")
    out = verify_claims(llm, claims, ctx.paper_by_id, ctx.nodes)
    ctx.store.save_models("claims", out)
    counts = {v: sum(c.verdict == v for c in out) for v in ("supported", "partial", "unsupported")}
    print(f"  {counts['supported']} supported, {counts['partial']} partial, {counts['unsupported']} unsupported, "
          f"{sum(c.status == 'pending' for c in out)} not checked")
    for c in out:
        if c.verdict in ("partial", "unsupported"):
            print(f"  {c.claim_id} {c.verdict}: {c.claim[:70]} -- {c.verifier_note[:110]}")


def step_compare(ctx: Ctx, llm: LLM, reuse: bool = False) -> None:
    """reuse=True (phase 5 fill): questions whose kept claims did not change keep their earlier groups
    and gaps, so gap counts move only where new evidence arrived."""
    print(f"compare: with {ctx.settings.model_for('agent')}")
    previous = None
    if reuse and ctx.store.load_json("compare_basis") is not None:
        previous = (*_groups_gaps(ctx), ctx.store.load_json("compare_basis"))
    claims = ctx.claims()
    groups, gaps = compare_all(llm, ctx.topic.sub_questions, claims, ctx.paper_by_id, ctx.coverage,
                               previous=previous)
    kept_keys = {(g.question_id, g.description) for g in previous[1]} if previous else set()
    fresh = [g for g in gaps if (g.question_id, g.description) not in kept_keys]
    print(f"  checking {len(fresh)} gaps against paper outlines with {ctx.settings.model_for('verify')}")
    checked = {g.gap_id: g for g in check_gaps(llm, fresh, ctx.paper_by_id, ctx.nodes)} if fresh else {}
    gaps = [checked.get(g.gap_id, g) for g in gaps]
    ctx.store.save_json("compare_basis", compare_basis(claims))
    print(f"  {sum(g.status == 'open' for g in gaps)} gaps open, "
          f"{sum(g.status == 'possibly_covered' for g in gaps)} possibly covered (likely extraction misses)")
    ctx.store.save_models("groups", groups)
    ctx.store.save_models("gaps", gaps)


def _groups_gaps(ctx: Ctx) -> tuple[list[ClaimGroup], list[Gap]]:
    return ctx.store.load_models("groups", ClaimGroup), ctx.store.load_models("gaps", Gap)


def step_write(ctx: Ctx, llm: LLM) -> None:
    groups, gaps = _groups_gaps(ctx)
    print(f"write: with {ctx.settings.model_for('write')}")
    dropped: list[dict] = []
    article = write_article(llm, ctx.topic.topic, ctx.topic.audience, ctx.topic.sub_questions,
                            ctx.claims(), groups, gaps, ctx.paper_by_id, dropped=dropped)
    ctx.store.save_json("article_draft", article.model_dump(mode="json"))
    ctx.store.save_json("write_dropped", dropped)
    print(f"  {len(units(article))} sentences, {len(article.cited_claim_ids())} claims cited"
          + (f"; {len(dropped)} uncited sentences dropped" if dropped else ""))


def floor_sentences(ctx: Ctx) -> list[dict]:
    """Sentences for the cutting room floor: cut after checking, plus uncited ones dropped from the draft."""
    cut = [c.model_dump() for c in ctx.store.load_models("cut", SentenceCheck)]
    return cut + list(ctx.store.load_json("write_dropped", []))


def check_article(llm: LLM, draft: Article, kept: dict[str, Claim]) -> tuple[Article, list, list, list]:
    """First pass + up to 2 rewrite rounds; then a full pass on the final text. The verifier is not
    fully consistent, so sentences that pass flags get their own rewrite rounds. A last full pass
    is the reported number; it is measured, not acted on."""
    final, history, cut = check_and_fix(llm, draft, kept)
    gate = check_units(llm, units(final), kept, round_no=98)
    history += gate
    if any(c.verdict == "unsupported" for c in gate):
        print(f"  full re-check flagged {sum(c.verdict == 'unsupported' for c in gate)} more sentences")
        final, more, more_cut = check_and_fix(llm, final, kept, initial=gate)
        history += more
        cut += more_cut
    final_checks = check_units(llm, units(final), kept, round_no=99)
    return final, history, cut, final_checks


def step_check(ctx: Ctx, llm: LLM) -> None:
    draft = Article.model_validate(ctx.store.load_json("article_draft"))
    print(f"check: sentences with {ctx.settings.model_for('verify')}, rewrites with {ctx.settings.model_for('write')}")
    final, history, cut, final_checks = check_article(llm, draft, ctx.kept())
    ctx.store.save_json("article", final.model_dump(mode="json"))
    ctx.store.save_models("sentence_checks", history)
    ctx.store.save_models("final_checks", final_checks)
    ctx.store.save_models("cut", cut)
    bad = [c for c in final_checks if c.verdict == "unsupported"]
    print(f"  final pass: {len(final_checks) - len(bad)}/{len(final_checks)} supported")
    for c in bad:
        print(f"  still flagged {c.ref}: {c.text[:80]} -- {c.problem[:100]}")


# ------------------------------------------------------------------ receipt + page

def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def sentence_stats(history: list[SentenceCheck], cut: list[SentenceCheck], final: list[SentenceCheck]) -> dict:
    first = [c for c in history if c.round == 0]
    gate = [c for c in history if c.round == 98]
    fixed = sum(1 for c in history if 0 < c.round < 98 and c.verdict == "supported")
    flagged = sum(c.verdict == "unsupported" for c in first + gate)
    return {
        "checked": len(first), "first_pass_supported": sum(c.verdict == "supported" for c in first),
        "first_pass_pct": _pct(support_rate(first)), "flagged": flagged, "fixed": fixed,
        "deleted": max(flagged - fixed - len(cut), 0), "cut": len(cut),
        "final": len(final), "final_pct": _pct(support_rate(final)),
    }


def build_receipt(ctx: Ctx) -> dict:
    claims = ctx.claims()
    src = ctx.source.load_json("receipt", {})
    usage = ctx.store.load_json("usage", {})
    steps = {"extract": {k: src.get(k, 0) for k in ("calls", "input_tokens", "output_tokens", "cost_usd")}, **usage}
    history = ctx.store.load_models("sentence_checks", SentenceCheck)
    final = ctx.store.load_models("final_checks", SentenceCheck)
    cut = ctx.store.load_models("cut", SentenceCheck)
    return {
        "date": datetime.now(timezone.utc).strftime("%d %b %Y"),
        "claims_run": ctx.source.run_id,
        # Whole-paper runs record "agent"; phase 4 agent runs record "collector".
        "models": {"extract": (src.get("models", {}).get("agent") or src.get("models", {}).get("collector")
                               or ctx.settings.model_for("agent")),
                   "verify": ctx.settings.model_for("verify"), "compare": ctx.settings.model_for("agent"),
                   "write": ctx.store.load_json("source", {}).get("writer", ctx.settings.model_for("write"))},
        "calls": sum(int(s.get("calls", 0)) for s in steps.values()),
        "input_tokens": sum(int(s.get("input_tokens", 0)) for s in steps.values()),
        "output_tokens": sum(int(s.get("output_tokens", 0)) for s in steps.values()),
        "cost_usd": round(sum(float(s.get("cost_usd", 0)) for s in steps.values()), 5),
        "by_step": steps,
        "claims": {
            "extracted": len(claims),
            "failed_quote_check": sum(c.status == "rejected" and c.verdict is None for c in claims),
            "unsupported": sum(c.verdict == "unsupported" for c in claims),
            "partial": sum(c.verdict == "partial" for c in claims),
            "kept": sum(c.status == "kept" for c in claims),
            "unverified": sum(c.status == "pending" for c in claims),
        },
        "sentences": sentence_stats(history, cut, final),
    }


def cmd_render(ctx: Ctx) -> None:
    article = Article.model_validate(ctx.store.load_json("article"))
    groups, gaps = _groups_gaps(ctx)
    receipt = build_receipt(ctx)
    receipt["seconds"] = ctx.store.load_json("timings", {})
    ctx.store.save_json("receipt", receipt)
    html = render_page(article, ctx.claims(), ctx.papers, ctx.nodes, groups, gaps, ctx.coverage, receipt,
                       floor_sentences(ctx), ctx.topic.topic, ctx.topic.sub_questions)
    path = ctx.store.run_dir / "article.html"
    path.write_text(html, encoding="utf-8")
    print(f"page: {path}")


# ------------------------------------------------------------------ commands

def _open_run(settings: Settings, name: str, run_id: str | None, from_run: str | None, writer: str | None) -> RunStore:
    if run_id:
        store = RunStore(_runs_dir(settings, name) / run_id)
        if store.load_json("source") is None:
            sys.exit(f"{store.run_dir} is not an article run")
        return store
    if from_run is None:
        try:
            from_run = _latest_run(settings, name)
        except SystemExit:
            print("No phase 1 run yet: extracting claims first.")
            from_run = cmd_extract(settings, name, workers=2)
    store = RunStore.create(_runs_dir(settings, name), "article")
    store.save_json("source", {"claims_run": from_run, "writer": writer or settings.model_for("write")})
    return store


def with_writer(settings: Settings, writer: str) -> Settings:
    s = dataclasses.replace(settings, models={**settings.models, "write": writer})
    s.check()
    return s


def cmd_run(settings: Settings, name: str, run_id: str | None, from_run: str | None,
            writer: str | None, redo: str | None) -> None:
    store = _open_run(settings, name, run_id, from_run, writer)
    writer = writer or store.load_json("source", {}).get("writer")
    if writer:
        settings = with_writer(settings, writer)
    ctx = Ctx(settings, name, store)
    print(f"Article run {store.run_id} (claims from {ctx.source.run_id})")
    redo_from = STEPS.index(redo) if redo else len(STEPS)
    funcs = {"verify": step_verify, "compare": step_compare, "write": step_write, "check": step_check}
    for i, step in enumerate(STEPS):
        if _has(store, step) and i < redo_from:
            print(f"{step}: done already, skipped")
            continue
        llm = LLM(settings, run_id=f"{name}/{store.run_id}/{step}")
        t0 = time.perf_counter()
        funcs[step](ctx, llm)
        _add_usage(store, llm, time.perf_counter() - t0, step)
        print(f"  {time.perf_counter() - t0:.0f}s, ~${llm.totals.cost_usd:.4f}")
    cmd_render(ctx)
    r = store.load_json("receipt")
    print(f"Total for the topic, extraction included: ~${r['cost_usd']:.3f}, {r['calls']} calls. "
          f"Sentences: {r['sentences']['first_pass_pct']} supported on the first pass, "
          f"{r['sentences']['final_pct']} in the final check.")


def _readability(article: Article) -> dict:
    texts = [u.text for u in units(article)]
    words = [len(t.split()) for t in texts]
    long_words = sum(1 for t in texts for w in re.findall(r"[A-Za-z]+", t) if len(w) >= 12)
    return {"sentences": len(texts), "words": sum(words),
            "avg_sentence_words": round(sum(words) / len(words), 1) if words else 0,
            "long_words": long_words}


def cmd_bakeoff(settings: Settings, name: str, run_id: str | None, writers: list[str]) -> None:
    """Same verified claims, groups and gaps for every writer; compare support, length and cost."""
    if run_id is None:
        done = sorted(p.name for p in _runs_dir(settings, name).glob("*-article*") if (p / "gaps.json").exists())
        if not done:
            sys.exit("No article run with verified claims yet: run `phase2 run <topic>` first.")
        run_id = done[-1]
    store = RunStore(_runs_dir(settings, name) / run_id)
    base = Ctx(settings, name, store)
    groups, gaps = _groups_gaps(base)
    kept = base.kept()
    bake = RunStore(store.run_dir / "bakeoff")
    print(f"Bake-off on {run_id}: {len(kept)} kept claims, {len(groups)} groups, {len(gaps)} gaps")

    def one(writer: str) -> dict:
        s = with_writer(settings, writer)
        llm = LLM(s, run_id=f"{name}/{run_id}/bakeoff/{writer}")
        t0 = time.perf_counter()
        try:
            draft = write_article(llm, base.topic.topic, base.topic.audience, base.topic.sub_questions,
                                  base.claims(), groups, gaps, base.paper_by_id)
            write_s = time.perf_counter() - t0
            final, history, cut, final_checks = check_article(llm, draft, kept)
        except Exception as e:
            return {"writer": writer, "error": str(e)[:300]}
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", writer)
        bake.save_json(f"{slug}-draft", draft.model_dump(mode="json"))
        bake.save_json(f"{slug}-article", final.model_dump(mode="json"))
        stats = sentence_stats(history, cut, final_checks)
        write_cost = sum(v["cost_usd"] for k, v in llm.totals.by_step.items() if k in ("write", "rewrite"))
        return {"writer": writer, "slug": slug, **_readability(draft),
                "first_pass_pct": stats["first_pass_pct"], "flagged": stats["flagged"], "fixed": stats["fixed"],
                "cut": stats["cut"], "final_pct": stats["final_pct"], "write_seconds": round(write_s),
                "writer_cost_usd": round(write_cost, 4), "total_cost_usd": round(llm.totals.cost_usd, 4),
                "cut_sentences": [c.model_dump() for c in cut]}

    with ThreadPoolExecutor(max_workers=len(writers)) as pool:
        new = list(pool.map(one, writers))
    # Merge with earlier bake-off results on the same run, so writers can be rerun one at a time.
    results = [r for r in bake.load_json("results", []) if r["writer"] not in writers] + new
    bake.save_json("results", results)

    print(f"\n{'writer':40} {'sent':>4} {'words':>5} {'avg w':>5} {'1st pass':>8} {'flag':>4} {'fixed':>5} "
          f"{'cut':>3} {'final':>5} {'write s':>7} {'$ writer':>8}")
    for r in results:
        if "error" in r:
            print(f"{r['writer']:40} FAILED: {r['error']}")
            continue
        print(f"{r['writer']:40} {r['sentences']:>4} {r['words']:>5} {r['avg_sentence_words']:>5} "
              f"{r['first_pass_pct']:>8} {r['flagged']:>4} {r['fixed']:>5} {r['cut']:>3} {r['final_pct']:>5} "
              f"{r['write_seconds']:>7} {r['writer_cost_usd']:>8.4f}")
        receipt = build_receipt(base)
        receipt["models"]["write"] = r["writer"]
        receipt["sentences"] = {"checked": r["sentences"], "first_pass_pct": r["first_pass_pct"],
                                "fixed": r["fixed"], "deleted": "-", "cut": r["cut"], "final_pct": r["final_pct"]}
        _render_bakeoff_page(base, bake, r, receipt)
    print(f"\nRead the pages in {bake.run_dir} and judge readability yourself; the numbers only cover support and cost.")


def _render_bakeoff_page(ctx: Ctx, bake: RunStore, r: dict, receipt: dict) -> None:
    article = Article.model_validate(bake.load_json(f"{r['slug']}-article"))
    groups, gaps = _groups_gaps(ctx)
    html = render_page(article, ctx.claims(), ctx.papers, ctx.nodes, groups, gaps, ctx.coverage, receipt,
                       r["cut_sentences"], ctx.topic.topic, ctx.topic.sub_questions)
    (bake.run_dir / f"{r['slug']}.html").write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("topic")
    p.add_argument("--from", dest="from_run", help="phase 1 run to take claims from (default: latest)")
    p.add_argument("--run", dest="run_id", help="resume this article run")
    p.add_argument("--writer", help="writer model ID (default: MODEL_WRITE or the config default)")
    p.add_argument("--redo", choices=STEPS, help="redo this step and every step after it")
    p = sub.add_parser("render")
    p.add_argument("topic")
    p.add_argument("--run", dest="run_id")
    p = sub.add_parser("bakeoff")
    p.add_argument("topic")
    p.add_argument("--run", dest="run_id")
    p.add_argument("--writers", default=",".join(WRITER_CANDIDATES))
    args = ap.parse_args()
    settings = load_settings()

    if args.cmd == "run":
        cmd_run(settings, args.topic, args.run_id, args.from_run, args.writer, args.redo)
    elif args.cmd == "render":
        run_id = args.run_id or sorted(p.name for p in _runs_dir(settings, args.topic).glob("*-article*"))[-1]
        cmd_render(Ctx(settings, args.topic, RunStore(_runs_dir(settings, args.topic) / run_id)))
    elif args.cmd == "bakeoff":
        cmd_bakeoff(settings, args.topic, args.run_id, [w.strip() for w in args.writers.split(",") if w.strip()])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    with tracing.command("phase2 " + " ".join(sys.argv[1:])):
        main()
