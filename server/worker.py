"""One job of the web app, in its own process. The server reads its output line by line.

  python -m server.worker build   <base_name> [--max-papers N] [--fill] [--resume]
  python -m server.worker chat    <page_topic> <page_run>        (the message comes on stdin)
  python -m server.worker restore <page_topic> <page_run> <version>

Every printed line is a progress line; the last line is `@@RESULT <json>`.
A spending cap (ATLAS_JOB_CAP_USD, and what is left of today's limit, ATLAS_DAY_LEFT_USD) stops the job:
once it is reached, every further model call fails at once, so no more money is spent.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
from argparse import Namespace

from app import tracing
from app.config import load_settings
from app.llm import LLM, LLMError

RESULT = "@@RESULT "


class BudgetExceeded(LLMError):
    pass


class Budget:
    """Counts the cost of every model call in this process and refuses calls past the cap."""

    def __init__(self, cap: float | None):
        self.cap, self.spent, self.tripped = cap, 0.0, False
        self.lock = threading.Lock()

    def install(self) -> None:
        budget = self
        record, call, invoke = LLM._record, LLM.call, LLM.invoke_json

        def _record(self, step, r):
            record(self, step, r)
            with budget.lock:
                budget.spent += r.cost_usd or 0.0

        def guard():
            if budget.cap is not None and budget.spent >= budget.cap:
                budget.tripped = True
                raise BudgetExceeded(f"spending cap reached (${budget.spent:.2f} of ${budget.cap:.2f}); "
                                     "the job was stopped. Raise the cap in Settings and resume.")

        def _call(self, *a, **k):
            guard()
            return call(self, *a, **k)

        def _invoke(self, *a, **k):
            guard()
            return invoke(self, *a, **k)

        LLM._record, LLM.call, LLM.invoke_json = _record, _call, _invoke  # type: ignore[method-assign]


def _cap() -> float | None:
    caps = [float(v) for v in (os.environ.get("ATLAS_JOB_CAP_USD"), os.environ.get("ATLAS_DAY_LEFT_USD")) if v]
    return min(caps) if caps else None


def say(line: str) -> None:
    print(line, file=sys.__stdout__, flush=True)


def build(args, budget: Budget) -> dict:
    from scripts import phase5  # noqa: PLC0415
    from scripts.phase1 import _runs_dir  # noqa: PLC0415
    settings = load_settings()
    page_topic = f"{args.name}-auto"
    run_id = None
    if args.resume:  # continue the unfinished page run (finished steps are skipped)
        unfinished = sorted(p.name for p in _runs_dir(settings, page_topic).glob("*-page")
                            if (p / "source.json").exists() and not (p / "article.json").exists())
        run_id = unfinished[-1] if unfinished else None
        if run_id:
            say(f"resuming page run {run_id}")
    phase5.cmd_run(settings, args.name, Namespace(
        search=True, max_papers=args.max_papers, run_id=run_id, from_run=None, reader="auto", writer=None,
        redo=None, fill=args.fill))
    runs = sorted(p.name for p in _runs_dir(settings, page_topic).glob("*-page") if (p / "article.json").exists())
    if not runs:
        raise RuntimeError("the pipeline finished without a page")
    article = json.loads((_runs_dir(settings, page_topic) / runs[-1] / "article.json").read_text(encoding="utf-8"))
    return {"page_topic": page_topic, "page_run": runs[-1], "title": article.get("title", "")}


def chat(args, budget: Budget) -> dict:
    from scripts.chat import Session  # noqa: PLC0415
    message = sys.stdin.read().strip()
    if not message:
        raise ValueError("empty message")
    session = Session(load_settings(), args.topic, args.run)
    try:
        return session.handle(message, say)
    except Exception as e:
        # The conversation shows the failure instead of losing the message.
        session.messages.append({"role": "assistant", "kind": "text", "at": _now(),
                                 "text": f"Something failed: {type(e).__name__}: {str(e)[:300]}"})
        session._save()
        raise


def restore(args, budget: Budget) -> dict:
    from scripts.chat import Session  # noqa: PLC0415
    session = Session(load_settings(), args.topic, args.run)
    known = {v["n"]: v for v in session.state["versions"]}
    if args.version not in known:
        raise ValueError(f"no version {args.version}")
    session.restore(args.version)
    session.messages.append({"role": "assistant", "kind": "page", "version": args.version, "at": _now(),
                             "text": f"Switched to version {args.version} ({known[args.version]['label']})."})
    session._save()
    return {"kind": "page", "version": args.version}


def _now() -> str:
    from datetime import datetime, timezone  # noqa: PLC0415
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("name")
    p.add_argument("--max-papers", type=int, default=None)
    p.add_argument("--fill", action="store_true")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("chat")
    p.add_argument("topic")
    p.add_argument("run")
    p = sub.add_parser("restore")
    p.add_argument("topic")
    p.add_argument("run")
    p.add_argument("version", type=int)
    args = ap.parse_args()

    budget = Budget(_cap())
    budget.install()
    func = {"build": build, "chat": chat, "restore": restore}[args.cmd]
    try:
        with tracing.command(f"web {args.cmd}", {"args": vars(args)}):
            result = func(args, budget)
        if budget.tripped:  # a step swallowed the error and carried on: the result is not trustworthy
            raise BudgetExceeded(f"spending cap reached (${budget.spent:.2f} of ${budget.cap:.2f})")
        say(RESULT + json.dumps({"ok": True, "cost_usd": round(budget.spent, 4), "result": result},
                                ensure_ascii=False, default=str))
    except BaseException as e:  # noqa: BLE001  reported to the server, which shows it
        if not isinstance(e, (BudgetExceeded, KeyboardInterrupt)):
            traceback.print_exc(file=sys.__stdout__)
        say(RESULT + json.dumps({"ok": False, "cost_usd": round(budget.spent, 4),
                                 "error": f"{type(e).__name__}: {str(e)[:500]}",
                                 "budget": isinstance(e, BudgetExceeded) or budget.tripped}))
        sys.exit(1)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    main()
