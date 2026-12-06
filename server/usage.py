"""Model usage: data/usage.jsonl (one line per model call, written by app/llm.py) copied into SQLite
for the usage page, and the spending limits checked before a job starts.

The log is read from where the last read stopped. A line that is not valid JSON (two processes appended
at once) is skipped.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from server.db import DB

ACTIVITIES = ["Finding papers", "Reading", "Checking claims", "Comparing", "Writing", "Checking the article",
              "Chat", "Other"]


def activity(run_id: str | None) -> str:
    """'qkv/search/plan' -> Finding papers; '<topic>/<run>-page/check' -> Checking the article; ..."""
    parts = (run_id or "").split("/")
    if len(parts) < 2:
        return "Other"
    if parts[1] == "search":
        return "Finding papers"
    if parts[1].endswith(("-agentic", "-whole-paper")) or parts[1] == "index":
        return "Reading"
    last = parts[2] if len(parts) > 2 else ""
    return {"verify": "Checking claims", "compare": "Comparing", "fill": "Comparing", "evidence": "Comparing",
            "concepts": "Writing", "write": "Writing", "bakeoff": "Writing", "check": "Checking the article",
            "chat": "Chat"}.get(last, "Other")


def _local_day(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d")
    except ValueError:
        return iso[:10]


def ingest(db: DB, log: Path) -> int:
    """Copy new usage lines into the database. Returns how many were added."""
    if not log.exists():
        return 0
    size = log.stat().st_size
    offset = int(db.meta("usage_offset", "0") or 0)
    if size < offset:  # the log was replaced: start again
        db.run("delete from usage")
        offset = 0
    if size == offset:
        return 0
    rows = []
    with log.open("rb") as f:
        f.seek(offset)
        data = f.read()
    # Only whole lines: a worker may be writing the last one right now.
    end = data.rfind(b"\n") + 1
    for raw in data[:end].splitlines():
        try:
            r = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        rid = r.get("run_id")
        rows.append((r.get("time", ""), _local_day(r.get("time", "")), rid, (rid or "").split("/")[0] or None,
                     r.get("step"), r.get("model_id"), int(r.get("input_tokens") or 0),
                     int(r.get("output_tokens") or 0), float(r.get("cost_usd") or 0), float(r.get("latency_s") or 0)))
    if rows:
        db.many("insert into usage(time, day, run_id, topic, step, model_id, input_tokens, output_tokens, cost_usd,"
                " latency_s) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    db.set_meta("usage_offset", str(offset + end))
    return len(rows)


def _scope(topics: set[str] | None) -> tuple[str, tuple]:
    """SQL condition limiting usage rows to some topics (None: all rows)."""
    if topics is None:
        return "1 = 1", ()
    if not topics:
        return "1 = 0", ()
    return f"topic in ({', '.join('?' * len(topics))})", tuple(sorted(topics))


def spent(db: DB, topics: set[str] | None = None) -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    month = today[:7]
    w, a = _scope(topics)
    t = db.one(f"select coalesce(sum(cost_usd), 0) c from usage where day = ? and {w}", (today, *a))["c"]
    m = db.one(f"select coalesce(sum(cost_usd), 0) c from usage where substr(day, 1, 7) = ? and {w}", (month, *a))["c"]
    al = db.one(f"select coalesce(sum(cost_usd), 0) c, count(*) n from usage where {w}", a)
    return {"today": t, "month": m, "all": al["c"], "calls": al["n"]}


def limit_problem(db: DB, settings: dict) -> str:
    """'' if a new job may start, else why not (a daily or monthly limit is reached)."""
    s = spent(db)
    day, month = settings.get("daily_budget_usd"), settings.get("monthly_budget_usd")
    if day and s["today"] >= day:
        return f"Today's spending limit is reached (${s['today']:.2f} of ${day:.2f}). Raise it in Settings."
    if month and s["month"] >= month:
        return f"This month's spending limit is reached (${s['month']:.2f} of ${month:.2f}). Raise it in Settings."
    return ""


def summary(db: DB, research: list[dict], settings: dict, days: int = 30,
            topics: set[str] | None = None) -> dict:
    """topics: only usage for these topic folders (one user's research); None: everything."""
    s = spent(db, topics)
    w, wa = _scope(topics)
    start = (datetime.now() - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    by_day = {r["day"]: r for r in db.q(
        "select day, sum(cost_usd) cost, count(*) calls, sum(input_tokens) input_tokens, "
        f"sum(output_tokens) output_tokens from usage where day >= ? and {w} group by day", (start, *wa))}
    daily = []
    for i in range(days):
        d = (datetime.now() - timedelta(days=days - 1 - i)).strftime("%Y-%m-%d")
        r = by_day.get(d, {})
        daily.append({"day": d, "cost": round(r.get("cost") or 0, 4), "calls": r.get("calls") or 0})
    models = db.q(f"select model_id, count(*) calls, sum(input_tokens) input_tokens, sum(output_tokens) output_tokens, "
                  f"sum(cost_usd) cost from usage where {w} group by model_id order by cost desc", wa)
    acts: dict[str, dict] = {a: {"activity": a, "calls": 0, "cost": 0.0} for a in ACTIVITIES}
    for r in db.q(f"select run_id, count(*) calls, sum(cost_usd) cost from usage where {w} group by run_id", wa):
        a = acts[activity(r["run_id"])]
        a["calls"] += r["calls"]
        a["cost"] += r["cost"] or 0
    topics = {r["topic"]: r for r in db.q(
        "select topic, count(*) calls, sum(cost_usd) cost, max(time) last from usage group by topic")}
    per_research = []
    for item in research:
        names = {item["base_name"], item.get("page_topic")} - {None}
        rows = [topics[n] for n in names if n in topics]
        per_research.append({"id": item["id"], "title": item["title"],
                             "calls": sum(r["calls"] for r in rows),
                             "cost": round(sum(r["cost"] or 0 for r in rows), 4),
                             "last": max((r["last"] for r in rows), default=None)})
    per_research.sort(key=lambda r: -r["cost"])
    return {
        "spent": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()},
        "limits": {k: settings.get(k) for k in ("daily_budget_usd", "monthly_budget_usd", "job_cap_usd")},
        "daily": daily,
        "models": [{**m, "cost": round(m["cost"] or 0, 4)} for m in models],
        "activities": [{**a, "cost": round(a["cost"], 4)} for a in acts.values() if a["calls"]],
        "research": per_research,
        "note": "Costs are estimates from token counts and list prices (app/llm.py), not your AWS bill.",
    }
