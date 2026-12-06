"""Phase 7: chat with an evidence page. Ask questions, dig deeper, and rewrite the article.

  python -m scripts.chat <topic> [--run PAGE_RUN] [--port 8765]

Opens a local page: the article, with a chat drawer beside it. Each message is routed (app/chat.py):
a question is answered from verified claims (then from the papers' own passages, then, only if you say
yes, from new papers); style, focus and section edits make a new version of the article, checked like
the first one; "add that to the page" turns the last answer into a section; "undo" goes back.

Versions live in <page run>/chat/versions/vNNN/ and the conversation in <page run>/chat/messages.json.
page.html in the run is always the current version, without the chat (the shareable page).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import threading
import time
import uuid
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app import tracing
from app.chat import (CHAT_QID, Answer, add_answer, answer_question, check_changed, edit_article, read_passages,
                      route, search_passages)
from app.config import Settings, load_settings
from app.design import plan_article, plan_text
from app.llm import LLM
from app.render.page import claim_view, reference_numbers, short_name
from app.schemas import Article, Concept, Gap, Sentence, SubQuestion
from app.verify.sentence_verifier import SentenceCheck
from app.write import write_article
from scripts import phase2, phase5

COVER_RANK = {"no": 0, "partly": 1, "yes": 2}
VERSION_FILES = ("article", "final_checks", "cut")


class Session:
    def __init__(self, settings: Settings, name: str, run_id: str | None):
        self.settings, self.name = settings, name
        self.ctx = phase5._page_run(settings, name, run_id)
        self.store = self.ctx.store
        self.dir = self.store.run_dir / "chat"
        (self.dir / "versions").mkdir(parents=True, exist_ok=True)
        self.state = self._load("state", {"version": 0, "versions": [], "offer": None, "last_answer": None})
        self.messages: list[dict] = self._load("messages", [])
        if not self.state["versions"]:
            self._snapshot(0)
            self.state["versions"] = [{"n": 0, "label": "the original page", "at": _now()}]
            self._save()

    # ------------------------------------------------------------ persistence
    def _load(self, name: str, default):
        p = self.dir / f"{name}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def _save(self) -> None:
        # Atomic: the web app (server/) reads these while a worker process writes them.
        for name, data in (("state", self.state), ("messages", self.messages)):
            tmp = self.dir / f"{name}.json.tmp"
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.dir / f"{name}.json")

    def _snapshot(self, n: int) -> None:
        d = self.dir / "versions" / f"v{n:03d}"
        d.mkdir(parents=True, exist_ok=True)
        for f in VERSION_FILES:
            src = self.store.run_dir / f"{f}.json"
            if src.exists():
                shutil.copy(src, d / f"{f}.json")

    def article(self) -> Article:
        return Article.model_validate(self.store.load_json("article"))

    def concepts(self) -> list[Concept]:
        return self.store.load_models("concepts", Concept)

    def commit(self, article: Article, label: str, history: list[SentenceCheck], cut: list[SentenceCheck],
               final_checks: list[SentenceCheck], log=print) -> int:
        """A new version: saved, re-rendered and traced. Versions after the current one (undone) are dropped."""
        self.store.save_json("article", article.model_dump(mode="json"))
        self.store.save_models("final_checks", final_checks)
        self.store.save_models("cut", self.store.load_models("cut", SentenceCheck) + cut)
        self.store.save_models("sentence_checks", self.store.load_models("sentence_checks", SentenceCheck) + history)
        keep = [v for v in self.state["versions"] if v["n"] <= self.state["version"]]
        n = max(v["n"] for v in self.state["versions"]) + 1
        self._snapshot(n)
        self.state["versions"] = keep + [{"n": n, "label": label, "at": _now()}]
        self.state["version"] = n
        trace = phase5.cmd_page(self.ctx)
        log(f"  version {n} saved; traceability {trace['traced']}/{trace['items']}")
        return n

    def restore(self, n: int) -> None:
        d = self.dir / "versions" / f"v{n:03d}"
        for f in VERSION_FILES:
            if (d / f"{f}.json").exists():
                shutil.copy(d / f"{f}.json", self.store.run_dir / f"{f}.json")
        self.state["version"] = n
        phase5.cmd_page(self.ctx)

    # ------------------------------------------------------------ views for the browser
    def claim_views(self, ids: set[str]) -> dict:
        claims = {c.claim_id: c for c in self.ctx.claims()}
        concepts = {c.concept_id: c for c in self.concepts()}
        figs = {f.node_id: f.paper_id for f in phase5.load_figures(self.ctx)}
        refnum = reference_numbers(self.article(), {k: c.paper_id for k, c in claims.items()}, concepts, figs)
        nodes = {n.node_id: n for ns in self.ctx.nodes.values() for n in ns}
        out = {}
        for cid in ids:
            c = claims.get(cid)
            if c and c.paper_id in self.ctx.paper_by_id:
                v = claim_view(c, self.ctx.paper_by_id[c.paper_id], nodes)
                v["ref"] = refnum.get(c.paper_id)
                out[cid] = v
        return out

    def view_messages(self) -> tuple[list[dict], dict]:
        ids = {i for m in self.messages for s in m.get("sentences", []) for i in s["claim_ids"]}
        views = self.claim_views(ids)
        out = []
        for m in self.messages:
            m = dict(m)
            if m.get("sentences"):
                m["sentences"] = [{**s, "chips": _chips(s["claim_ids"], views)} for s in m["sentences"]]
            out.append(m)
        return out, views

    # ------------------------------------------------------------ one turn
    def handle(self, message: str, log=print) -> dict:
        llm = LLM(self.settings, run_id=f"{self.name}/{self.store.run_id}/chat")
        t0 = time.perf_counter()
        history = list(self.messages)
        self.messages.append({"role": "user", "text": message, "at": _now()})
        intent = route(llm, message, history, self.state.get("offer"))
        log(f"understood as: {intent.kind}" + (f" ({intent.instruction})" if intent.instruction else ""))
        reply = getattr(self, f"do_{intent.kind}")(llm, intent.instruction or message, intent, log)
        phase2._add_usage(self.store, llm, time.perf_counter() - t0, "chat")
        reply.update({"role": "assistant", "intent": intent.kind, "cost": round(llm.totals.cost_usd, 4),
                      "at": _now()})
        self.messages.append(reply)
        self._save()
        return reply

    def _answer(self, llm: LLM, question: str, log) -> Answer:
        ans, _ = answer_question(llm, question, self.ctx.claims(), self.concepts(), self.ctx.topic.audience,
                                 self.messages[:-1])
        log(f"answer from the verified claims: covered = {ans.covered}, {len(ans.sentences)} sentences passed the check")
        return ans

    def do_question(self, llm: LLM, question: str, intent, log) -> dict:
        ans = self._answer(llm, question, log)
        if ans.covered != "yes":
            log("looking deeper: searching the papers' own passages for this question")
            passages = search_passages(f"{question} {ans.missing}", self.ctx.nodes)
            claims = self.ctx.claims()
            first = max((int(c.claim_id[1:]) for c in claims), default=0) + 1
            new = read_passages(llm, question, passages, self.ctx.paper_by_id, self.ctx.nodes, first, log=log)
            if any(c.status == "kept" for c in new):
                self.store.save_models("claims", claims + new)
                again = self._answer(llm, question, log)
                if COVER_RANK[again.covered] >= COVER_RANK[ans.covered]:
                    ans = again
        offer = question if ans.covered != "yes" else None
        self.state["offer"] = offer
        sentences = [s.model_dump() for s in ans.sentences]
        self.state["last_answer"] = {"question": question, "sentences": sentences} if sentences else None
        text = " ".join(s["text"] for s in sentences) or "The papers in this set do not answer that."
        return {"kind": "answer", "text": text, "sentences": sentences, "covered": ans.covered,
                "missing": ans.missing, "offer": bool(offer)}

    def do_deep_dive(self, llm: LLM, question: str, intent, log) -> dict:
        question = question or self.state.get("offer") or ""
        self.state["offer"] = None
        log(f"deep dive: a scout searches for new papers on: {question}")
        gap = Gap(gap_id="G99", question_id=CHAT_QID, description=question)
        added = phase5.fill_round(self.ctx, llm, [gap], log=log,
                                  extra_questions=[SubQuestion(question_id=CHAT_QID, text=question)])
        if not added:
            return {"kind": "text", "text": "I searched for new papers but found none that could be read and "
                                            "that answer this. The answer above stands as it is."}
        names = ", ".join(short_name(self.ctx.paper_by_id[p]) for p in added)
        reply = self.do_question(llm, question, intent, log)
        reply["note"] = f"Added and read: {names}."
        return reply

    def _rewrite(self, llm: LLM, instruction: str, kind: str, log) -> dict:
        groups, gaps = phase2._groups_gaps(self.ctx)
        figures = phase5.load_figures(self.ctx)
        concepts = self.concepts()
        log(f"re-planning the article: {instruction}")
        plan = plan_article(llm, self.ctx.topic.topic, self.ctx.topic.audience, self.ctx.topic.sub_questions,
                            self.ctx.claims(), groups, [g for g in gaps if g.status == "open"], concepts, figures,
                            self.ctx.paper_by_id, instruction=instruction)
        log("writing to the new plan")
        draft = write_article(llm, self.ctx.topic.topic, self.ctx.topic.audience, self.ctx.topic.sub_questions,
                              self.ctx.claims(), groups, gaps, self.ctx.paper_by_id, plan=plan_text(plan),
                              concepts=concepts, figures=figures, instruction=instruction)
        log("checking every sentence, cell and number")
        with contextlib.redirect_stdout(_Log(log)):
            final, history, cut, final_checks = phase2.check_article(llm, draft, self.ctx.kept())
        n = self.commit(final, f"{kind}: {instruction}", history, cut, final_checks, log)
        return {"kind": "page", "version": n, "text": f"Rewritten ({kind}): {instruction}",
                "cut": len(cut)}

    def do_style(self, llm, instruction, intent, log):
        return self._rewrite(llm, instruction, "style", log)

    def do_focus(self, llm, instruction, intent, log):
        return self._rewrite(llm, instruction, "focus", log)

    def do_edit(self, llm: LLM, instruction: str, intent, log) -> dict:
        _, gaps = phase2._groups_gaps(self.ctx)
        log(f"editing: {instruction}")
        draft = edit_article(llm, self.article(), instruction, self.ctx.claims(),
                             {g.gap_id for g in gaps if g.status == "open"}, self.concepts(),
                             phase5.load_figures(self.ctx), self.ctx.topic.audience)
        previous = self.store.load_models("final_checks", SentenceCheck)
        final, history, cut, final_checks = check_changed(llm, draft, self.ctx.kept(), previous, log=log)
        n = self.commit(final, f"edit: {instruction}", history, cut, final_checks, log)
        return {"kind": "page", "version": n, "text": f"Edited: {instruction}", "cut": len(cut)}

    def do_add_answer(self, llm: LLM, instruction: str, intent, log) -> dict:
        last = self.state.get("last_answer")
        if not last:
            return {"kind": "text", "text": "There is no answer to add yet: ask a question first."}
        sentences = [Sentence.model_validate(s) for s in last["sentences"]]
        article = add_answer(self.article(), last["question"], sentences)
        # The answer's sentences already passed the verifier, so nothing needs checking again.
        previous = self.store.load_models("final_checks", SentenceCheck) + [
            SentenceCheck(round=0, ref="A", kind=s.kind, text=s.text, claim_ids=s.claim_ids, verdict="supported")
            for s in sentences]
        final, history, cut, final_checks = check_changed(llm, article, self.ctx.kept(), previous, log=log)
        n = self.commit(final, f"added: {last['question']}", history, cut, final_checks, log)
        self.state["last_answer"] = None
        return {"kind": "page", "version": n, "text": f"Added a section: {last['question']}"}

    def do_undo(self, llm, instruction, intent, log) -> dict:
        older = [v["n"] for v in self.state["versions"] if v["n"] < self.state["version"]]
        if not older:
            return {"kind": "text", "text": "This is the original page; there is nothing to undo."}
        self.restore(older[-1])
        return {"kind": "page", "version": older[-1], "text": f"Back to version {older[-1]}."}

    def do_other(self, llm, instruction, intent, log) -> dict:
        return {"kind": "text", "text": intent.reply or (
            "Ask me about the topic, ask for a simpler, shorter or more technical version, a new focus, or a "
            "change to a section; say \"add that to the page\" to keep an answer, or \"undo\".")}


def _chips(ids: list[str], views: dict) -> list[dict]:
    out: dict = {}
    for cid in ids:
        v = views.get(cid)
        label = str(v["ref"]) if v and v.get("ref") else (v["paper"][:24] if v else cid)
        g = out.setdefault(label, {"label": label, "ids": [], "partial": False})
        g["ids"].append(cid)
        g["partial"] |= bool(v and v["verdict"] == "partial")
    return list(out.values())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _Log:
    """File-like: printed lines go to the job log (pipeline steps print their progress)."""

    def __init__(self, log):
        self.log, self.buf = log, ""

    def write(self, s: str) -> int:
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.log(line)
        return len(s)

    def flush(self) -> None:
        pass


# ------------------------------------------------------------------ server

class App:
    def __init__(self, session: Session):
        self.session = session
        self.jobs: dict[str, dict] = {}
        self.busy = threading.Lock()

    def start(self, message: str) -> str | None:
        if not self.busy.acquire(blocking=False):
            return None
        jid = uuid.uuid4().hex[:8]
        job = {"status": "running", "log": [], "result": None, "message": message}
        self.jobs[jid] = job

        def log(line: str) -> None:
            job["log"].append(str(line)[:300])
            print(line, file=sys.__stdout__, flush=True)

        def run() -> None:
            try:
                with contextlib.redirect_stdout(_Log(log)):
                    job["result"] = self.session.handle(message, log)
                job["status"] = "done"
            except Exception as e:  # shown in the chat, not hidden
                job["status"], job["error"] = "error", f"{type(e).__name__}: {str(e)[:400]}"
                self.session.messages.append({"role": "assistant", "kind": "text", "at": _now(),
                                              "text": f"Something failed: {job['error']}"})
                self.session._save()
            finally:
                self.busy.release()

        threading.Thread(target=run, daemon=True).start()
        return jid


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: str | bytes, ctype: str = "application/json") -> None:
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False))

        def do_GET(self):  # noqa: N802
            s = app.session
            if self.path in ("/", "/index.html"):
                html, _ = phase5.build_page(s.ctx, chat=True)
                self._send(200, html, "text/html")
            elif self.path == "/api/state":
                messages, views = s.view_messages()
                self._json({"messages": messages, "claims": views, "version": s.state["version"],
                            "versions": s.state["versions"], "busy": app.busy.locked()})
            elif self.path.startswith("/api/job/"):
                job = app.jobs.get(self.path.rsplit("/", 1)[-1])
                self._json(job or {"status": "unknown"}, 200 if job else 404)
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):  # noqa: N802
            if self.path != "/api/chat":
                return self._send(404, "not found", "text/plain")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad JSON"}, 400)
            message = str(body.get("message", "")).strip()[:2000]
            if not message:
                return self._json({"error": "empty message"}, 400)
            jid = app.start(message)
            if jid is None:
                return self._json({"error": "still working on the last message"}, 409)
            self._json({"job": jid})

        def log_message(self, fmt, *args):  # keep the console for progress lines
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("topic")
    ap.add_argument("--run", dest="run_id", help="page run (default: the latest finished one)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    session = Session(load_settings(), args.topic, args.run_id)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(App(session)))  # local only
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Chat with {args.topic} ({session.store.run_id}) at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    with tracing.command("chat " + " ".join(sys.argv[1:])):
        main()
