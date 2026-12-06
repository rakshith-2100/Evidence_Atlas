"""Job runner: each job is a worker process (server/worker.py); its output lines go into the database.

One job at a time per research item, and at most MAX_BUILDS builds at once (Bedrock throttles parallel
long calls). Jobs still marked running when the server starts were cut off by a restart: they are marked
interrupted and can be resumed (a build skips the steps it finished).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import uuid
from typing import Callable

from app.config import ROOT
from server.db import DB, now

MAX_BUILDS = int(os.environ.get("ATLAS_MAX_BUILDS") or 2)  # 1 on a small server
RESULT = "@@RESULT "

# Build stages, from the step names the pipeline prints at the start of a line ("plan: ...").
STAGES = [
    ("find", "Finding papers", ("plan", "search", "screen", "expand", "replan", "scout", "rescreen", "rerank",
                                "select")),
    ("read", "Reading the papers", ("reader", "read")),
    ("verify", "Checking every claim", ("verify",)),
    ("compare", "Comparing the findings", ("compare", "fill", "evidence")),
    ("write", "Designing and writing", ("concepts", "design", "write")),
    ("check", "Checking the article", ("check", "traceability", "page")),
]
_STEP_STAGE = {step: key for key, _, steps in STAGES for step in steps}
_STEP_LINE = re.compile(r"^([a-z]+):")


class Busy(Exception):
    pass


def stage_of(line: str) -> str | None:
    m = _STEP_LINE.match(line)
    return _STEP_STAGE.get(m.group(1)) if m else None


class Jobs:
    def __init__(self, db: DB, env: Callable[[str], dict], on_finish: Callable[[dict, dict], None]):
        """env(kind) -> extra environment for a worker (model choices, spending caps)."""
        self.db, self.env, self.on_finish = db, env, on_finish
        self.procs: dict[str, subprocess.Popen] = {}
        self.lock = threading.Lock()

    def recover(self) -> None:
        for j in self.db.q("select id, research_id, kind from jobs where status = 'running'"):
            self.db.run("update jobs set status = 'interrupted', finished_at = ?, error = ? where id = ?",
                        (now(), "the server stopped while this job was running", j["id"]))
            if j["kind"] == "build":
                self.db.update_research(j["research_id"], status="interrupted",
                                        error="The server stopped during the build. Resume to continue.")

    def active(self, rid: str) -> dict | None:
        return self.db.one("select * from jobs where research_id = ? and status = 'running' "
                           "order by started_at desc limit 1", (rid,))

    def start(self, rid: str, kind: str, argv: list[str], stdin: str | None = None,
              message: str | None = None, extra_env: dict | None = None) -> str:
        with self.lock:
            if self.active(rid):
                raise Busy("This research is still working on something. Wait for it, or stop it.")
            if kind == "build":
                n = self.db.one("select count(*) n from jobs where kind = 'build' and status = 'running'")["n"]
                if n >= MAX_BUILDS:
                    raise Busy(f"{n} research items are being built already. Start this one when one finishes.")
            jid = uuid.uuid4().hex[:12]
            self.db.run("insert into jobs(id, research_id, kind, status, message, started_at) values (?, ?, ?, ?, ?, ?)",
                        (jid, rid, kind, "running", message, now()))
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", **self.env(kind),
                   **(extra_env or {})}
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "server.worker", *argv], cwd=ROOT, env=env,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                creationflags=flags)
            self.procs[jid] = proc
            self.db.run("update jobs set pid = ? where id = ?", (proc.pid, jid))
        if stdin is not None:
            assert proc.stdin is not None
            proc.stdin.write(stdin)
            proc.stdin.close()
        threading.Thread(target=self._follow, args=(jid, proc), daemon=True).start()
        return jid

    def _follow(self, jid: str, proc: subprocess.Popen) -> None:
        result: dict | None = None
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith(RESULT):
                try:
                    result = json.loads(line[len(RESULT):])
                except json.JSONDecodeError:
                    pass
                continue
            self.db.add_event(jid, line)
            stage = stage_of(line)
            if stage:
                self.db.run("update jobs set stage = ? where id = ?", (stage, jid))
        code = proc.wait()
        with self.lock:
            self.procs.pop(jid, None)
            job = self.db.job(jid) or {}
            stopped = job.get("status") == "stopped"
        if stopped:
            status, error = "stopped", "stopped by you"
        elif result and result.get("ok"):
            status, error = "done", None
        else:
            status = "failed"
            error = (result or {}).get("error") or f"the worker exited with code {code}"
        self.db.run("update jobs set status = ?, error = ?, result = ?, cost_usd = ?, finished_at = ? where id = ?",
                    (status, error, json.dumps((result or {}).get("result")), (result or {}).get("cost_usd", 0),
                     now(), jid))
        try:
            self.on_finish(self.db.job(jid) or {}, result or {})
        except Exception as e:  # noqa: BLE001  never lose the job record over a follow-up error
            self.db.add_event(jid, f"(after the job) {type(e).__name__}: {e}")

    def stop(self, jid: str) -> bool:
        with self.lock:
            proc = self.procs.get(jid)
            if not proc:
                return False
            self.db.run("update jobs set status = 'stopped' where id = ?", (jid,))
        proc.terminate()
        return True

    def stop_all(self) -> None:
        for jid in list(self.procs):
            self.stop(jid)
