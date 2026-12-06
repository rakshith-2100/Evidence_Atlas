"""The web app's HTTP API (FastAPI) and the built frontend (web/dist).

Everything under /api needs a signed-in, approved account (server/auth.py), except the sign-in endpoints
under /api/auth. Each user sees only their own research and has a daily spending limit; the admin sees
everything and manages settings and users. Requests that change something must carry the header
"X-Atlas: 1" (a page on another site cannot add it, so it cannot act with your cookie).
Secrets are never sent to the browser; the system endpoint says only whether each key is configured.
"""
from __future__ import annotations

import dataclasses
import re
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import tracing
from app.config import DEFAULT_MODELS, ROOT, load_settings
from app.corpus import USER_TOPICS_DIR, Topic, save_topic, topic_dir
from app.llm import PRICES
from scripts import phase5
from server import usage as usage_mod
from server.auth import SESSION_COOKIE, SESSION_DAYS, Accounts, AuthError, load_config
from server.db import DB
from server.jobs import STAGES, Busy, Jobs
from server.views import Sessions, brief, chat_view, import_existing, run_dir

WEB_DIST = ROOT / "web" / "dist"

DEFAULTS = {
    "models": {},                     # role -> model id; empty means the default (from .env or app/config.py)
    "audience": "curious non-specialist",
    "max_papers": None,               # None: 6-10, from the number of sub-questions
    "fill": False,                    # gap -> search -> read loop during a build
    "daily_budget_usd": 5.0,
    "monthly_budget_usd": 50.0,
    "job_cap_usd": 1.5,               # one build or one chat turn stops past this
    "user_daily_usd": 1.0,            # each user's daily limit, unless set for that user (Admin)
}
_CHAT_MODELS = [m for m in PRICES if not m.startswith(("cohere.embed", "amazon.titan-embed"))]
ROLES = {
    "write": ("Writer", "Writes the article and chat answers.", _CHAT_MODELS),
    "agent": ("Reader", "Reads papers, compares findings, plans and routes chat messages.", _CHAT_MODELS),
    "verify": ("Verifier", "Checks every claim and sentence. Must be a different family from the reader "
                           "and the writer.", _CHAT_MODELS),
    "screen": ("Screening", "Screens thousands of abstracts: a cheap model.", _CHAT_MODELS),
    "collector": ("Agent collectors", "Used only for long papers read part by part.", _CHAT_MODELS),
    "summary": ("Summaries", "Short summaries.", _CHAT_MODELS),
    "vision": ("Figures", "Reads charts in figures.", ["amazon.nova-lite-v1:0", "qwen.qwen3-vl-235b-a22b"]),
    "embed": ("Embeddings", "Passage search for long papers.", ["amazon.titan-embed-text-v2:0", "cohere.embed-v4:0"]),
    "rerank": ("Reranking", "Optional; turns itself off if the account cannot use it.", ["cohere.rerank-v3-5:0", "none"]),
}
assert set(ROLES) == set(DEFAULT_MODELS)

STATE: dict = {"port": 8000}


def db() -> DB:
    return STATE["db"]


def accounts() -> Accounts:
    return STATE["accounts"]


def settings_dict() -> dict:
    return {k: db().get_setting(k, v) for k, v in DEFAULTS.items()}


def worker_env(kind: str) -> dict:
    s = settings_dict()
    env = {f"MODEL_{role.upper()}": model for role, model in s["models"].items() if model}
    if s.get("job_cap_usd"):
        env["ATLAS_JOB_CAP_USD"] = str(s["job_cap_usd"])
    if s.get("daily_budget_usd"):
        left = max(0.0, s["daily_budget_usd"] - usage_mod.spent(db())["today"])
        env["ATLAS_DAY_LEFT_USD"] = f"{left:.4f}"
    return env


def on_finish(job: dict, result: dict) -> None:
    rid = job["research_id"]
    usage_mod.ingest(db(), STATE["base"].usage_log)
    STATE["sessions"].drop(rid)
    if job["kind"] == "build":
        if job["status"] == "done":
            r = result.get("result") or {}
            db().update_research(rid, status="ready", page_topic=r["page_topic"], page_run=r["page_run"],
                                 title=(r.get("title") or "")[:200] or None, error=None)
        else:
            db().update_research(rid, status="stopped" if job["status"] == "stopped" else "failed",
                                 error=job.get("error"))
    else:
        db().update_research(rid)


@asynccontextmanager
async def lifespan(app: FastAPI):
    base = load_settings()
    STATE.update(base=base, db=DB(base.data_dir / "atlas.db"), sessions=Sessions(base))
    STATE["jobs"] = Jobs(db(), worker_env, on_finish)
    STATE["accounts"] = Accounts(db(), load_config(STATE["port"]))
    STATE["jobs"].recover()
    import_existing(db(), base)
    usage_mod.ingest(db(), base.usage_log)
    yield
    STATE["jobs"].stop_all()


app = FastAPI(title="Evidence Atlas", lifespan=lifespan)


@app.middleware("http")
async def require_header(request: Request, call_next):
    """Blocks cross-site requests: a form or script on another site cannot set this header."""
    if (request.method in ("POST", "PUT", "PATCH", "DELETE") and request.url.path.startswith("/api/")
            and request.headers.get("x-atlas") != "1"):
        return JSONResponse({"detail": "Missing the X-Atlas header."}, 403)
    return await call_next(request)


@app.exception_handler(AuthError)
async def auth_error(_request: Request, e: AuthError):
    return JSONResponse({"detail": str(e)}, e.code)


# ------------------------------------------------------------------ who is asking

def current_user(request: Request) -> dict:
    u = accounts().session_user(request.cookies.get(SESSION_COOKIE))
    if not u:
        raise HTTPException(401, "Sign in first.")
    if u["status"] != "approved":
        raise HTTPException(403, "Your account is waiting for the admin's approval.")
    return u


def admin_user(u: dict = Depends(current_user)) -> dict:
    if u["role"] != "admin":
        raise HTTPException(403, "Only the admin can do this.")
    return u


def is_admin(u: dict) -> bool:
    return u["role"] == "admin"


def user_topics(uid: str) -> set[str]:
    """Topic folders of one user's research, the names usage is logged under."""
    out: set[str] = set()
    for r in db().q("select base_name, page_topic from research where owner_id = ?", (uid,)):
        out |= {r["base_name"], f"{r['base_name']}-auto"} | ({r["page_topic"]} if r["page_topic"] else set())
    return out


def user_limit(u: dict) -> float | None:
    if is_admin(u):
        return None
    return u["daily_limit_usd"] if u["daily_limit_usd"] is not None else settings_dict()["user_daily_usd"]


def _item(rid: str, user: dict) -> dict:
    item = db().research(rid)
    # Items without an owner date from before accounts and belong to the admin.
    if not item or not (is_admin(user) or item.get("owner_id") == user["id"]):
        raise HTTPException(404, "No such research.")
    return item


def _ready(item: dict) -> dict:
    if not run_dir(STATE["base"], item):
        raise HTTPException(409, "This research has no article yet.")
    return item


def _start(rid: str, kind: str, argv: list[str], user: dict, stdin: str | None = None,
           message: str | None = None) -> dict:
    s = settings_dict()
    problem = usage_mod.limit_problem(db(), s)
    if problem:
        if not is_admin(user):
            problem = "The app's shared spending limit is reached for now. Try again later or ask the admin."
        raise HTTPException(402, problem)
    extra = {}
    limit = user_limit(user)
    if limit is not None:
        mine = usage_mod.spent(db(), user_topics(user["id"]))["today"]
        if mine >= limit:
            raise HTTPException(402, f"You reached your daily limit (${mine:.2f} of ${limit:.2f}). It resets "
                                     "tomorrow; the admin can raise it.")
        left = limit - mine
        if s.get("daily_budget_usd"):
            left = min(left, max(0.0, s["daily_budget_usd"] - usage_mod.spent(db())["today"]))
        extra["ATLAS_DAY_LEFT_USD"] = f"{left:.4f}"
    try:
        jid = STATE["jobs"].start(rid, kind, argv, stdin=stdin, message=message, extra_env=extra)
    except Busy as e:
        raise HTTPException(409, str(e)) from None
    return {"job": jid}


def _job_view(job: dict | None) -> dict | None:
    if not job:
        return None
    out = {k: job[k] for k in ("id", "kind", "status", "message", "stage", "error", "cost_usd", "started_at",
                               "finished_at")}
    if job["kind"] == "build":
        keys = [k for k, _, _ in STAGES]
        at = keys.index(job["stage"]) if job.get("stage") in keys else -1
        done_all = job["status"] == "done"
        out["stages"] = [{"key": k, "label": label,
                          "state": "done" if done_all or i < at else ("active" if i == at else "pending")}
                         for i, (k, label, _) in enumerate(STAGES)]
    return out


# ------------------------------------------------------------------ research

class NewResearch(BaseModel):
    topic: str = Field(min_length=8, max_length=600)
    audience: str | None = Field(default=None, max_length=120)
    max_papers: int | None = Field(default=None, ge=3, le=12)
    fill: bool | None = None


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    slug = ""
    for w in words:
        if len(slug) + len(w) + 1 > 36:
            break
        slug = f"{slug}-{w}" if slug else w
    return slug or "research"


def _visible(user: dict) -> list[dict]:
    rows = db().research_list()
    return rows if is_admin(user) else [r for r in rows if r.get("owner_id") == user["id"]]


@app.get("/api/research")
def list_research(user: dict = Depends(current_user)) -> list[dict]:
    jobs = STATE["jobs"]
    names = {u["id"]: u["name"] for u in db().q("select id, name from users")} if is_admin(user) else {}
    out = []
    for r in _visible(user):
        active = jobs.active(r["id"])
        owner = r.get("owner_id")
        out.append({k: r[k] for k in ("id", "title", "topic", "status", "updated_at", "created_at", "imported")}
                   | {"busy": bool(active), "busy_kind": active["kind"] if active else None,
                      # for the admin: whose it is (None: the admin's own)
                      "owner": names.get(owner, "unknown") if owner and owner != user["id"] else None})
    return out


@app.post("/api/research")
def create_research(body: NewResearch, user: dict = Depends(current_user)) -> dict:
    s = settings_dict()
    rid = uuid.uuid4().hex[:10]
    base = f"{_slug(body.topic)}-{rid[:4]}"
    if topic_dir(base):
        raise HTTPException(409, "A topic with this name exists already; try again.")
    audience = (body.audience or s["audience"]).strip() or DEFAULTS["audience"]
    save_topic(Topic(name=base, topic=body.topic.strip(), audience=audience), USER_TOPICS_DIR)
    options = {"max_papers": body.max_papers if body.max_papers is not None else s["max_papers"],
               "fill": body.fill if body.fill is not None else s["fill"]}
    title = body.topic.strip()
    db().add_research(id=rid, title=title[:80] + ("…" if len(title) > 80 else ""), topic=body.topic.strip(),
                      audience=audience, base_name=base, status="building", options=options,
                      owner_id=None if is_admin(user) else user["id"])
    try:
        started = _start(rid, "build", _build_argv(base, options), user, message=body.topic.strip())
    except HTTPException:
        db().run("delete from research where id = ?", (rid,))
        raise
    return {"id": rid, **started}


def _build_argv(base: str, options: dict, resume: bool = False) -> list[str]:
    argv = ["build", base]
    if options.get("max_papers"):
        argv += ["--max-papers", str(options["max_papers"])]
    if options.get("fill"):
        argv.append("--fill")
    if resume:
        argv.append("--resume")
    return argv


@app.get("/api/research/{rid}")
def get_research(rid: str, user: dict = Depends(current_user)) -> dict:
    item = _item(rid, user)
    jobs = db().q("select * from jobs where research_id = ? order by started_at desc limit 1", (rid,))
    return {**item, "job": _job_view(jobs[0] if jobs else None),
            "has_page": run_dir(STATE["base"], item) is not None}


class Rename(BaseModel):
    title: str = Field(min_length=1, max_length=200)


@app.patch("/api/research/{rid}")
def rename_research(rid: str, body: Rename, user: dict = Depends(current_user)) -> dict:
    _item(rid, user)
    db().update_research(rid, touch=False, title=body.title.strip())
    return {"ok": True}


@app.delete("/api/research/{rid}")
def delete_research(rid: str, user: dict = Depends(current_user)) -> dict:
    """Removes the item from the app. Its files stay in data/ (nothing is deleted from disk)."""
    _item(rid, user)
    if STATE["jobs"].active(rid):
        raise HTTPException(409, "Stop the running job first.")
    db().run("delete from job_events where job_id in (select id from jobs where research_id = ?)", (rid,))
    db().run("delete from jobs where research_id = ?", (rid,))
    db().run("delete from research where id = ?", (rid,))
    STATE["sessions"].drop(rid)
    return {"ok": True}


@app.post("/api/research/{rid}/resume")
def resume_research(rid: str, user: dict = Depends(current_user)) -> dict:
    item = _item(rid, user)
    if item["status"] == "ready":
        raise HTTPException(409, "This research is finished.")
    out = _start(rid, "build", _build_argv(item["base_name"], item["options"], resume=True), user,
                 message=item["topic"])
    db().update_research(rid, status="building", error=None)
    return out


@app.get("/api/research/{rid}/page")
def get_page(rid: str, user: dict = Depends(current_user)):
    item = _ready(_item(rid, user))
    path = run_dir(STATE["base"], item) / "page.html"
    if not path.exists():
        phase5.cmd_page(STATE["sessions"].get(item).ctx)
    return FileResponse(path, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/api/research/{rid}/brief")
def get_brief(rid: str, user: dict = Depends(current_user)) -> dict:
    return brief(STATE["sessions"].get(_ready(_item(rid, user))))


@app.get("/api/research/{rid}/chat")
def get_chat(rid: str, user: dict = Depends(current_user)) -> dict:
    item = _ready(_item(rid, user))
    view = chat_view(STATE["sessions"].get(item))
    active = STATE["jobs"].active(rid)
    view["job"] = _job_view(active) if active and active["kind"] != "build" else None
    return view


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@app.post("/api/research/{rid}/chat")
def post_chat(rid: str, body: ChatIn, user: dict = Depends(current_user)) -> dict:
    item = _ready(_item(rid, user))
    if item["status"] != "ready":
        raise HTTPException(409, "The article is still being built.")
    msg = body.message.strip()
    return _start(rid, "chat", ["chat", item["page_topic"], item["page_run"]], user, stdin=msg, message=msg)


@app.post("/api/research/{rid}/versions/{n}")
def restore_version(rid: str, n: int, user: dict = Depends(current_user)) -> dict:
    item = _ready(_item(rid, user))
    return _start(rid, "restore", ["restore", item["page_topic"], item["page_run"], str(n)], user,
                  message=f"version {n}")


# ------------------------------------------------------------------ jobs

def _job(jid: str, user: dict) -> dict:
    job = db().job(jid)
    if not job:
        raise HTTPException(404, "No such job.")
    _item(job["research_id"], user)
    return job


@app.get("/api/jobs/{jid}")
def get_job(jid: str, after: int = 0, user: dict = Depends(current_user)) -> dict:
    job = _job(jid, user)
    events = db().events(jid, after)
    return {**(_job_view(job) or {}), "research_id": job["research_id"], "result": job.get("result"),
            "events": events}


@app.post("/api/jobs/{jid}/stop")
def stop_job(jid: str, user: dict = Depends(current_user)) -> dict:
    _job(jid, user)
    if not STATE["jobs"].stop(jid):
        raise HTTPException(409, "That job is not running.")
    return {"ok": True}


# ------------------------------------------------------------------ usage, settings, system

@app.get("/api/usage")
def get_usage(user: dict = Depends(current_user)) -> dict:
    usage_mod.ingest(db(), STATE["base"].usage_log)
    s = settings_dict()
    if not is_admin(user):
        out = usage_mod.summary(db(), _visible(user), s, topics=user_topics(user["id"]))
        out["limits"] = {"daily_budget_usd": user_limit(user), "monthly_budget_usd": None,
                         "job_cap_usd": s["job_cap_usd"]}
        out["scope"] = "you"
        return out
    out = usage_mod.summary(db(), db().research_list(), s)
    out["scope"] = "everyone"
    out["users"] = _users_view()
    return out


class SettingsIn(BaseModel):
    models: dict[str, str] = {}
    audience: str = Field(min_length=2, max_length=120)
    max_papers: int | None = Field(default=None, ge=3, le=12)
    fill: bool = False
    daily_budget_usd: float | None = Field(default=None, ge=0, le=1000)
    monthly_budget_usd: float | None = Field(default=None, ge=0, le=10000)
    job_cap_usd: float | None = Field(default=None, ge=0.05, le=100)
    user_daily_usd: float | None = Field(default=None, ge=0, le=1000)


@app.get("/api/settings")
def get_settings(_admin: dict = Depends(admin_user)) -> dict:
    s = settings_dict()
    base = STATE["base"]
    return {**s, "roles": [{"role": r, "label": label, "help": help_, "choices": choices,
                            "default": base.models[r], "value": s["models"].get(r) or base.models[r]}
                           for r, (label, help_, choices) in ROLES.items()],
            "prices": {m: {"input": p[0], "output": p[1]} for m, p in PRICES.items()}}


@app.put("/api/settings")
def put_settings(body: SettingsIn, admin: dict = Depends(admin_user)) -> dict:
    base = STATE["base"]
    models = {}
    for role, model in body.models.items():
        if role not in ROLES:
            raise HTTPException(422, f"Unknown role {role}.")
        if model == base.models[role]:
            continue  # the default: store nothing, so a later default change applies
        if model not in ROLES[role][2]:
            raise HTTPException(422, f"{model} is not offered for {ROLES[role][0]}.")
        models[role] = model
    try:
        dataclasses.replace(base, models={**base.models, **models}).check()
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    for k, v in body.model_dump().items():
        db().set_setting(k, models if k == "models" else v)
    return get_settings(admin)


@app.get("/api/system")
def get_system(_admin: dict = Depends(admin_user)) -> dict:
    base = STATE["base"]
    running = db().q("select kind, count(*) n from jobs where status = 'running' group by kind")
    return {
        "configured": {  # yes/no only: values never leave the server
            "AWS keys in .env": bool(base.aws_access_key_id),
            "OpenAlex key": bool(base.openalex_api_key),
            "Semantic Scholar key": bool(base.semantic_scholar_api_key),
            "LangSmith tracing": tracing.enabled(),
        },
        "region": base.region,
        "limits": [
            {"name": "OpenAlex", "text": ("Key set: about 10,000 credits a day; one new research uses about 600."
                                          if base.openalex_api_key else
                                          "No key: a small shared daily budget per IP address, which one "
                                          "research nearly uses up.")},
            {"name": "Semantic Scholar", "text": "Used only with a key (without one it refuses most requests)."},
            {"name": "Parallel builds", "text": "At most 2 research items are built at once; Bedrock throttles "
                                                "more parallel long calls."},
            {"name": "Typical cost", "text": "A new research: about $0.30-0.60 and 10-25 minutes. A question: "
                                             "about $0.01. A rewrite: about $0.10. A deep dive: about $0.06 "
                                             "and several minutes."},
        ],
        "running": {r["kind"]: r["n"] for r in running},
        "mail": ("Gmail/SMTP configured: sign-up mails are sent." if accounts().cfg.can_send else
                 "SMTP is not configured: sign-up mails are printed in the server console instead."),
        "admin_configured": bool(accounts().cfg.admin_email),
        "data_dir": str(base.data_dir),
        "database": str(db().path),
    }


# ------------------------------------------------------------------ accounts

def _ip(request: Request) -> str:
    return request.client.host if request.client else ""


def _set_session(response: Response, token: str) -> None:
    response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, samesite="lax",
                        secure=accounts().cfg.secure_cookie, path="/")


class SignupIn(BaseModel):
    email: str = Field(max_length=200)
    name: str = Field(max_length=80)
    password: str = Field(max_length=200)


class LoginIn(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class TokenIn(BaseModel):
    token: str = Field(max_length=200)


class ForgotIn(BaseModel):
    email: str = Field(max_length=200)


class ResetIn(BaseModel):
    token: str = Field(max_length=200)
    password: str = Field(max_length=200)


@app.get("/api/auth/me")
def auth_me(request: Request) -> dict:
    """Who is signed in (also for a pending account), and whether sign-up is open."""
    u = accounts().session_user(request.cookies.get(SESSION_COOKIE))
    return {"user": accounts().public(u) if u else None, "signup_open": bool(accounts().cfg.admin_email)}


@app.post("/api/auth/signup")
def auth_signup(body: SignupIn, request: Request) -> dict:
    accounts().signup(body.email, body.name, body.password, _ip(request))
    return {"ok": True, "message": "Check your inbox: we sent a link to confirm your email address."}


@app.post("/api/auth/verify")
def auth_verify(body: TokenIn) -> dict:
    u = accounts().verify(body.token)
    return {"status": u["status"], "role": u["role"]}


@app.post("/api/auth/login")
def auth_login(body: LoginIn, request: Request, response: Response) -> dict:
    token, u = accounts().login(body.email, body.password, _ip(request))
    _set_session(response, token)
    return {"user": u}


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response) -> dict:
    accounts().logout(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"ok": True}


@app.post("/api/auth/forgot")
def auth_forgot(body: ForgotIn, request: Request) -> dict:
    accounts().forgot(body.email, _ip(request))
    return {"ok": True, "message": "If that address has an account, a reset link is on its way."}


@app.post("/api/auth/reset")
def auth_reset(body: ResetIn) -> dict:
    accounts().reset(body.token, body.password)
    return {"ok": True, "message": "Password changed. Sign in with the new one."}


@app.get("/api/me")
def get_me(user: dict = Depends(current_user)) -> dict:
    s = settings_dict()
    out = {"user": accounts().public(user), "admin": is_admin(user),
           "defaults": {k: s[k] for k in ("audience", "max_papers", "fill")},
           "limit_usd": user_limit(user),
           "spent_today": round(usage_mod.spent(db(), None if is_admin(user) else user_topics(user["id"]))["today"], 4)}
    if is_admin(user):
        out["pending"] = db().one("select count(*) n from users where status = 'pending'")["n"]
    return out


# ------------------------------------------------------------------ admin: users

def _users_view() -> list[dict]:
    default = settings_dict()["user_daily_usd"]
    counts = {r["owner_id"]: r["n"] for r in db().q("select owner_id, count(*) n from research group by owner_id")}
    out = []
    for u in db().q("select * from users order by case status when 'pending' then 0 else 1 end, created_at desc"):
        sp = usage_mod.spent(db(), user_topics(u["id"]))
        out.append({**accounts().public(u), "research": counts.get(u["id"], 0),
                    "spent_today": round(sp["today"], 4), "spent_all": round(sp["all"], 4),
                    "limit_usd": None if u["role"] == "admin" else
                    (u["daily_limit_usd"] if u["daily_limit_usd"] is not None else default)})
    return out


@app.get("/api/admin/users")
def admin_users(_admin: dict = Depends(admin_user)) -> dict:
    return {"users": _users_view(), "default_limit_usd": settings_dict()["user_daily_usd"]}


class StatusIn(BaseModel):
    status: Literal["approved", "rejected", "disabled"]


@app.post("/api/admin/users/{uid}/status")
def admin_set_status(uid: str, body: StatusIn, _admin: dict = Depends(admin_user)) -> dict:
    return {"user": accounts().set_status(uid, body.status)}


class LimitIn(BaseModel):
    daily_limit_usd: float | None = Field(default=None, ge=0, le=1000)  # None: the default


@app.patch("/api/admin/users/{uid}")
def admin_set_limit(uid: str, body: LimitIn, _admin: dict = Depends(admin_user)) -> dict:
    return {"user": accounts().set_limit(uid, body.daily_limit_usd)}


# ------------------------------------------------------------------ frontend

if (WEB_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    if path.startswith("api/"):
        return JSONResponse({"detail": "Not found"}, 404)
    f = WEB_DIST / path
    if path and f.is_file() and WEB_DIST in f.resolve().parents:
        return FileResponse(f)
    index = WEB_DIST / "index.html"
    if index.exists():
        return FileResponse(index, headers={"Cache-Control": "no-store"})
    return HTMLResponse("<h1>Evidence Atlas</h1><p>The frontend is not built yet: run <code>npm install</code> "
                        "and <code>npm run build</code> in <code>web/</code>, or <code>npm run dev</code> "
                        "for development.</p>")


def serve(port: int, host: str = "127.0.0.1") -> None:  # used by server/__main__.py
    import uvicorn  # noqa: PLC0415
    STATE["port"] = port
    # Behind a reverse proxy (Caddy/nginx on the same machine) trust its X-Forwarded-For for client IPs.
    uvicorn.run(app, host=host, port=port, log_level="warning", proxy_headers=True,
                forwarded_allow_ips="127.0.0.1")
