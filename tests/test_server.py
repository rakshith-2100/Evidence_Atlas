"""Web app backend: usage ingest and limits, build stages, settings validation, the API on an empty data dir."""
import json
import re
import os
from datetime import datetime, timezone

import pytest

from server import usage as usage_mod
from server.db import DB
from server.jobs import stage_of
from server.main import _slug
from server.views import _plain, _run_rank


def test_activity_from_run_id():
    a = usage_mod.activity
    assert a("qkv/search/plan") == "Finding papers"
    assert a("qkv-auto/20261205-103853-whole-paper") == "Reading"
    assert a("qkv-auto/20261205-100005-agentic") == "Reading"
    assert a("qkv-auto/20261205-120352-page/verify") == "Checking claims"
    assert a("qkv-auto/20261205-120352-page/check") == "Checking the article"
    assert a("qkv-auto/20261205-120352-page/chat") == "Chat"
    assert a(None) == "Other"


def test_ingest_skips_bad_lines_and_partial_tail(tmp_path):
    db = DB(tmp_path / "a.db")
    log = tmp_path / "usage.jsonl"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row = {"time": now, "run_id": "t/search/plan", "step": "plan", "model_id": "m", "input_tokens": 10,
           "output_tokens": 5, "cost_usd": 0.5, "latency_s": 1}
    log.write_text(json.dumps(row) + "\n" + '{"broken": 1}{"x"\n' + json.dumps(row)[:20], encoding="utf-8")
    assert usage_mod.ingest(db, log) == 1  # the broken line is skipped, the unfinished last line waits
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row)[20:] + "\n")
    # The rest of the line arrives; its first half was never consumed, so the whole line is read now.
    assert usage_mod.ingest(db, log) == 1
    assert usage_mod.spent(db)["today"] == pytest.approx(1.0)
    assert usage_mod.ingest(db, log) == 0


def test_limits_block_new_jobs(tmp_path):
    db = DB(tmp_path / "a.db")
    log = tmp_path / "usage.jsonl"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log.write_text(json.dumps({"time": now, "run_id": "t/x/chat", "cost_usd": 2.0}) + "\n", encoding="utf-8")
    usage_mod.ingest(db, log)
    assert usage_mod.limit_problem(db, {"daily_budget_usd": 5}) == ""
    assert "Today's spending limit" in usage_mod.limit_problem(db, {"daily_budget_usd": 2})
    assert "month" in usage_mod.limit_problem(db, {"daily_budget_usd": None, "monthly_budget_usd": 1})


def test_stage_of_pipeline_lines():
    assert stage_of("plan: with deepseek.v3.2") == "find"
    assert stage_of("rerank: 120 papers x 5 sub-questions") == "find"
    assert stage_of("read: no whole run yet, reading now") == "read"
    assert stage_of("verify: 183 claims with qwen") == "verify"
    assert stage_of("design: layout with deepseek") == "write"
    assert stage_of("traceability: 80/80 clickable items") == "check"
    assert stage_of("  P01 read 12 claims") is None  # indented detail lines do not move the stage
    assert stage_of("Total for the topic: ~$0.4") is None


def test_slug_and_plain_titles():
    assert _slug("Does intermittent fasting improve insulin sensitivity?") == "does-intermittent-fasting-improve"
    assert _slug("???") == "research"
    assert _plain(r"\textsc{H}_{2}\textsc{O}: Heavy-Hitter Oracle") == "H2O: Heavy-Hitter Oracle"


def test_run_rank_prefers_fully_traced_then_newest(tmp_path):
    def run(name, problems, mtime):
        d = tmp_path / name
        d.mkdir()
        (d / "article.json").write_text("{}")
        (d / "trace.json").write_text(json.dumps({"problems": [1] * problems}))
        os.utime(d / "article.json", (mtime, mtime))
        return d
    old_ok = run("20261205-120000-page", 0, 1000)
    new_bad = run("20261205-180000-page", 3, 3000)  # a later-looking name with untraced items
    new_ok = run("20261205-130000-page", 0, 2000)
    assert max([old_ok, new_bad, new_ok], key=_run_rank) == new_ok


H = {"X-Atlas": "1"}


def _app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCE_ATLAS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EVIDENCE_ATLAS_USER_TOPICS", str(tmp_path / "user_topics"))
    monkeypatch.setenv("ADMIN_EMAIL", "admin@example.com")
    monkeypatch.setenv("PUBLIC_URL", "http://testserver")
    monkeypatch.setenv("ATLAS_MAIL", "outbox")  # never send mail from tests


def _link_token(mail: dict) -> str:
    return re.search(r"token=(\S+)", mail["text"]).group(1)


def _join(c, outbox, email, name="Someone", password="correct horse"):
    """Sign up and confirm; returns the confirmed status."""
    assert c.post("/api/auth/signup", headers=H, json={"email": email, "name": name, "password": password}).status_code == 200
    mail = outbox[-1]
    assert mail["to"] == email.lower() and "Confirm" in mail["subject"]
    return c.post("/api/auth/verify", headers=H, json={"token": _link_token(mail)}).json()["status"]


def _login(c, email, password="correct horse"):
    return c.post("/api/auth/login", headers=H, json={"email": email, "password": password})


def test_signup_approval_and_ownership(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    _app_env(tmp_path, monkeypatch)
    from server.main import STATE, app
    with TestClient(app) as c:
        outbox = STATE["accounts"].mailer.sent
        # Nothing without an account; changes need the header as well.
        assert c.get("/api/research").status_code == 401
        assert c.post("/api/auth/login", json={"email": "a@b.co", "password": "x"}).status_code == 403
        assert c.get("/api/auth/me").json() == {"user": None, "signup_open": True}

        # The admin address is approved as soon as it is confirmed.
        assert _join(c, outbox, "Admin@Example.com", "Admin") == "approved"
        assert _login(c, "admin@example.com", "wrong password").status_code == 401
        assert _login(c, "admin@example.com").json()["user"]["role"] == "admin"
        assert c.get("/api/me").json()["admin"] is True
        c.post("/api/auth/logout", headers=H)
        assert c.get("/api/me").status_code == 401

        # Anyone else waits; the admin gets a mail pointing at the Admin page.
        assert _join(c, outbox, "user@example.com", "User") == "pending"
        assert outbox[-1]["to"] == "admin@example.com" and "/admin?user=" in outbox[-1]["text"]
        uid = re.search(r"user=(\w+)", outbox[-1]["text"]).group(1)
        assert _login(c, "user@example.com").status_code == 200
        assert c.get("/api/auth/me").json()["user"]["status"] == "pending"
        assert c.get("/api/research").status_code == 403  # signed in, but not approved yet
        # Signing up again with a taken address reveals nothing and sends nothing.
        n = len(outbox)
        assert c.post("/api/auth/signup", headers=H, json={"email": "user@example.com", "name": "X",
                                                           "password": "another one"}).status_code == 200
        assert len(outbox) == n
        # A user cannot approve themselves.
        assert c.post(f"/api/admin/users/{uid}/status", headers=H, json={"status": "approved"}).status_code == 403

        _login(c, "admin@example.com")
        users = c.get("/api/admin/users").json()["users"]
        assert [u["status"] for u in users if u["id"] == uid] == ["pending"]
        assert c.get("/api/me").json()["pending"] == 1
        r = c.post(f"/api/admin/users/{uid}/status", headers=H, json={"status": "approved"})
        assert r.json()["user"]["status"] == "approved"
        assert outbox[-1]["to"] == "user@example.com" and "approved" in outbox[-1]["subject"]
        assert c.patch(f"/api/admin/users/{uid}", headers=H, json={"daily_limit_usd": 0.5}).json()["user"]["daily_limit_usd"] == 0.5
        # An item of the admin's (owner null, as for items from before accounts).
        STATE["db"].add_research(id="adm1", title="Admin's", topic="t", audience="a", base_name="b",
                                 status="failed")

        _login(c, "user@example.com")
        me = c.get("/api/me").json()
        assert me["admin"] is False and me["limit_usd"] == 0.5
        assert c.get("/api/research").json() == []           # the admin's item is not listed
        assert c.get("/api/research/adm1").status_code == 404  # nor reachable
        assert c.get("/api/settings").status_code == 403
        assert c.get("/api/system").status_code == 403
        assert c.get("/api/usage").json()["limits"]["daily_budget_usd"] == 0.5

        # Disabling signs the user out at once.
        _login(c, "admin@example.com")
        c.post(f"/api/admin/users/{uid}/status", headers=H, json={"status": "disabled"})
        assert _login(c, "user@example.com").status_code == 403


def test_password_reset(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    _app_env(tmp_path, monkeypatch)
    from server.main import STATE, app
    with TestClient(app) as c:
        outbox = STATE["accounts"].mailer.sent
        _join(c, outbox, "admin@example.com", "Admin")
        n = len(outbox)
        assert c.post("/api/auth/forgot", headers=H, json={"email": "nobody@example.com"}).status_code == 200
        assert len(outbox) == n  # same answer, no mail
        c.post("/api/auth/forgot", headers=H, json={"email": "admin@example.com"})
        token = _link_token(outbox[-1])
        assert c.post("/api/auth/reset", headers=H, json={"token": token, "password": "short"}).status_code == 400
        assert c.post("/api/auth/reset", headers=H, json={"token": token, "password": "a new password"}).status_code == 200
        assert c.post("/api/auth/reset", headers=H, json={"token": token, "password": "a new password"}).status_code == 400
        assert _login(c, "admin@example.com", "a new password").status_code == 200


def test_password_hashing():
    from server.auth import check_password, hash_password
    h = hash_password("secret pass")
    assert h.startswith("scrypt$") and "secret" not in h
    assert check_password("secret pass", h) and not check_password("secret pasS", h)
    assert not check_password("x", "garbage")


def test_api_on_empty_data_dir(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    _app_env(tmp_path, monkeypatch)
    from server.main import STATE, app
    with TestClient(app) as c:
        _join(c, STATE["accounts"].mailer.sent, "admin@example.com", "Admin")
        _login(c, "admin@example.com")
        assert c.get("/api/research").json() == []
        assert c.get("/api/research/nope").status_code == 404
        assert c.get("/api/jobs/nope").status_code == 404
        s = c.get("/api/settings").json()
        roles = {r["role"]: r for r in s["roles"]}
        body = {k: s[k] for k in ("audience", "max_papers", "fill", "daily_budget_usd", "monthly_budget_usd",
                                  "job_cap_usd", "user_daily_usd")}
        # The verifier may not share a family with the writer (no model checks its own work).
        bad = c.put("/api/settings", headers=H, json={**body, "models": {"verify": roles["write"]["value"]}})
        assert bad.status_code == 422 and "family" in bad.json()["detail"]
        ok = c.put("/api/settings", headers=H,
                   json={**body, "daily_budget_usd": 3, "models": {"screen": "amazon.nova-lite-v1:0"}})
        assert ok.status_code == 200
        assert ok.json()["models"] == {"screen": "amazon.nova-lite-v1:0"}
        assert ok.json()["daily_budget_usd"] == 3
        assert c.put("/api/settings", json=body).status_code == 403  # no header
        sysinfo = c.get("/api/system").json()
        assert all(isinstance(v, bool) for v in sysinfo["configured"].values())  # never the values
        assert c.get("/api/usage").json()["spent"]["calls"] == 0
