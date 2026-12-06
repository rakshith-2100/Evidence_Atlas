"""SQLite store for the web app: research items, jobs, job progress lines, settings, model usage.

Article content, claims, chat messages and versions stay in the run folders (data/topics/...), where the
command-line tools also read them; the database indexes them and holds what only the app needs.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
create table if not exists research(
  id          text primary key,
  title       text not null,
  topic       text not null,
  audience    text not null,
  base_name   text not null,          -- topic folder the search runs on
  page_topic  text,                   -- topic folder the page was built for (<base>-auto after a search)
  page_run    text,                   -- page run shown (data/topics/<page_topic>/runs/<page_run>)
  status      text not null,          -- building | ready | failed | stopped | interrupted
  options     text not null default '{}',
  error       text,
  imported    integer not null default 0,
  created_at  text not null,
  updated_at  text not null
);
create table if not exists jobs(
  id          text primary key,
  research_id text not null,
  kind        text not null,          -- build | chat | restore
  status      text not null,          -- running | done | failed | stopped | interrupted
  message     text,
  stage       text,
  pid         integer,
  result      text,
  error       text,
  cost_usd    real not null default 0,
  started_at  text not null,
  finished_at text
);
create index if not exists jobs_research on jobs(research_id, started_at);
create table if not exists job_events(
  id     integer primary key autoincrement,
  job_id text not null,
  at     text not null,
  line   text not null
);
create index if not exists job_events_job on job_events(job_id, id);
create table if not exists settings(key text primary key, value text not null);
create table if not exists usage(
  id            integer primary key autoincrement,
  time          text not null,
  day           text not null,        -- local date, YYYY-MM-DD
  run_id        text,
  topic         text,
  step          text,
  model_id      text,
  input_tokens  integer not null default 0,
  output_tokens integer not null default 0,
  cost_usd      real not null default 0,
  latency_s     real not null default 0
);
create index if not exists usage_day on usage(day);
create index if not exists usage_topic on usage(topic);
create table if not exists meta(key text primary key, value text not null);
create table if not exists users(
  id              text primary key,
  email           text not null unique,  -- stored lower-case
  name            text not null,
  password_hash   text not null,
  status          text not null,         -- unverified | pending | approved | rejected | disabled
  role            text not null default 'user',  -- user | admin
  daily_limit_usd real,                  -- null: the default for users (Settings)
  created_at      text not null,
  verified_at     text,
  approved_at     text,
  last_login      text
);
create table if not exists sessions(
  token_hash text primary key,
  user_id    text not null,
  created_at text not null,
  expires_at text not null
);
create table if not exists tokens(
  token_hash text primary key,
  user_id    text not null,
  kind       text not null,              -- verify | reset
  expires_at text not null
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("pragma journal_mode=wal")
        self.conn.executescript(SCHEMA)
        # Added with accounts: who owns a research item (null = the admin; items from before accounts).
        cols = {r["name"] for r in self.q("pragma table_info(research)")}
        if "owner_id" not in cols:
            self.conn.execute("alter table research add column owner_id text")

    # ------------------------------------------------------------ basics
    def q(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql: str, args: tuple = ()) -> dict | None:
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def run(self, sql: str, args: tuple = ()) -> int:
        with self.lock:
            cur = self.conn.execute(sql, args)
            return cur.lastrowid or 0

    def many(self, sql: str, rows: list[tuple]) -> None:
        with self.lock:
            self.conn.execute("begin")
            try:
                self.conn.executemany(sql, rows)
                self.conn.execute("commit")
            except BaseException:
                self.conn.execute("rollback")
                raise

    # ------------------------------------------------------------ research
    def research(self, rid: str) -> dict | None:
        r = self.one("select * from research where id = ?", (rid,))
        if r:
            r["options"] = json.loads(r["options"] or "{}")
        return r

    def research_list(self) -> list[dict]:
        rows = self.q("select * from research order by updated_at desc")
        for r in rows:
            r["options"] = json.loads(r["options"] or "{}")
        return rows

    def add_research(self, **f: Any) -> None:
        f.setdefault("created_at", now())
        f.setdefault("updated_at", f["created_at"])
        f["options"] = json.dumps(f.get("options") or {})
        cols = ", ".join(f)
        self.run(f"insert into research({cols}) values ({', '.join('?' * len(f))})", tuple(f.values()))

    def update_research(self, rid: str, touch: bool = True, **f: Any) -> None:
        if "options" in f:
            f["options"] = json.dumps(f["options"])
        if touch:
            f["updated_at"] = now()
        if not f:
            return
        sets = ", ".join(f"{k} = ?" for k in f)
        self.run(f"update research set {sets} where id = ?", (*f.values(), rid))

    # ------------------------------------------------------------ jobs
    def job(self, jid: str) -> dict | None:
        j = self.one("select * from jobs where id = ?", (jid,))
        if j and j.get("result"):
            j["result"] = json.loads(j["result"])
        return j

    def add_event(self, jid: str, line: str) -> None:
        self.run("insert into job_events(job_id, at, line) values (?, ?, ?)", (jid, now(), line[:1000]))

    def events(self, jid: str, after: int = 0, limit: int = 500) -> list[dict]:
        return self.q("select id, at, line from job_events where job_id = ? and id > ? order by id limit ?",
                      (jid, after, limit))

    # ------------------------------------------------------------ settings and meta
    def get_setting(self, key: str, default: Any = None) -> Any:
        r = self.one("select value from settings where key = ?", (key,))
        return json.loads(r["value"]) if r else default

    def set_setting(self, key: str, value: Any) -> None:
        self.run("insert into settings(key, value) values (?, ?) on conflict(key) do update set value = excluded.value",
                 (key, json.dumps(value)))

    def meta(self, key: str, default: str = "") -> str:
        r = self.one("select value from meta where key = ?", (key,))
        return r["value"] if r else default

    def set_meta(self, key: str, value: str) -> None:
        self.run("insert into meta(key, value) values (?, ?) on conflict(key) do update set value = excluded.value",
                 (key, value))
