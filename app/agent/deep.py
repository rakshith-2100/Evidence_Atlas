"""The agentic RAG step (architecture section 5), built on Deep Agents.

  lead agent (create_deep_agent): keeps a to-do list, sends each sub-question to its own
      collector with the `task` tool, reads each collector's report, and may send a
      collector back once with specific instructions.
  collector-Qn (one sub-agent per sub-question): searches, reads and saves claims with the
      tools in app/agent/tools.py. Code (CollectorMiddleware) shows a status block before
      every turn, refuses to stop while coverage rules fail, gives one wrap-up turn when the
      budget is used up, and writes the report the lead agent receives.
  Old tool results are cleared from what a collector sees (LangChain ContextEditingMiddleware).

Output: the same Claim records as the whole-paper reader, plus per-paper coverage,
agent-reported gaps and a trace per question. Every model call is logged in the usage log
and, when LangSmith is configured, traced there.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (AgentMiddleware, ContextEditingMiddleware,
                                         ModelCallLimitMiddleware, ModelRetryMiddleware, TodoListMiddleware,
                                         hook_config)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from app.agent.tools import ClaimStore, ToolBox, langchain_tools
from app.llm import LLM
from app.prompts import load_prompt
from app.retrieval.index import Index
from app.schemas import Claim, Node, Paper, SubQuestion

# Prompts are Markdown files in app/prompts/; skills (SKILL.md files the collectors read when needed)
# are in app/skills/<name>/.
COLLECTOR_PROMPT = load_prompt("collector")
LEAD_PROMPT = load_prompt("lead")
SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"

WRAP_UP = ("BUDGET USED UP. Save any claims you have read evidence for now (save_claims), report gaps, "
           "then call finish. Other tools no longer work.")
SAVE_NUDGE = ("NO CLAIMS SAVED YET. Save the findings you have already read now (save_claims, quotes copied "
              "from the passages), then keep searching. If the papers do not answer the question, mark them "
              "not relevant and report the gap instead of reading on.")

_LEAKED_TOOL_CALL = re.compile(r"tool[▁_ ]?calls?[▁_ ]?begin|<｜tool|function<", re.I)


@dataclass
class TrimContext:
    """What a collector sees of its past (the stored conversation is unchanged):
    - tool results, newest first, are kept while they fit in keep_tokens (at least keep_min of them);
      older ones become a one-line placeholder. Skill files (read_file) are always kept.
    - the arguments of every save_claims call except the latest are cut: the claims are stored, and
      the status block reports them. The latest is kept so rejected claims can be fixed and resent.
    Each turn resends the whole conversation, so this is where most of the token cost is decided."""

    keep_tokens: int = 4_000
    keep_min: int = 2
    placeholder: str = "[old result cleared; read again if needed]"

    def apply(self, messages: list, *, count_tokens) -> None:
        used = kept = 0
        for i in reversed([i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]):
            m = messages[i]
            if m.name == "read_file" or (m.response_metadata or {}).get("context_editing", {}).get("cleared"):
                continue
            size = count_tokens([m])
            if kept < self.keep_min or used + size <= self.keep_tokens:
                used += size
                kept += 1
                continue
            messages[i] = m.model_copy(update={"content": self.placeholder, "artifact": None, "response_metadata": {
                **(m.response_metadata or {}), "context_editing": {"cleared": True}}})
        saves = [i for i, m in enumerate(messages)
                 if isinstance(m, AIMessage) and any(c["name"] == "save_claims" for c in m.tool_calls)]
        for i in saves[:-1]:
            m = messages[i]
            calls = [{**c, "args": {"claims": f"[{len((c.get('args') or {}).get('claims') or [])} claims sent; "
                                              f"see the result]"}} if c["name"] == "save_claims" else c
                     for c in m.tool_calls]
            messages[i] = m.model_copy(update={"tool_calls": calls})


@dataclass
class Budget:
    # The architecture's starting values were 12 turns and 100k tokens. On example-mistral (4 Dec 2026)
    # the agent ran out of turns before covering both papers, so the defaults are higher.
    max_steps: int = 20  # model turns per collector run (a second run gets half)
    max_input_tokens: int = 150_000  # per collector run, counting repeats
    keep_tokens: int = 4_000  # recent tool results kept in full (newest first); older ones are cleared
    max_runs: int = 2  # times the lead agent may send one collector
    workers: int = 2  # collectors running at the same time (parallel Bedrock streams stalled at 4)


def chat_model(llm: LLM, role: str = "collector", max_tokens: int = 8_000) -> BaseChatModel:
    """The role's Bedrock model as a LangChain chat model, with its own client: botocore retries
    throttling, and a read timeout bounds a stalled reply."""
    import boto3
    from botocore.config import Config
    from langchain_aws import ChatBedrockConverse

    s = llm.settings
    session = boto3.Session(aws_access_key_id=s.aws_access_key_id, aws_secret_access_key=s.aws_secret_access_key,
                            aws_session_token=s.aws_session_token, region_name=s.region)
    client = session.client("bedrock-runtime", config=Config(
        retries={"total_max_attempts": 6, "mode": "adaptive"}, read_timeout=300, connect_timeout=20))
    return ChatBedrockConverse(model=s.model_for(role), client=client, max_tokens=max_tokens, temperature=0)


def _model_id(model: BaseChatModel) -> str:
    return getattr(model, "model_id", None) or getattr(model, "model", None) or type(model).__name__


def _usage(llm: LLM, step: str, model_id: str, response, t0: float) -> tuple[AIMessage | None, int]:
    """Log one LangChain model call in the usage log; returns the reply and its input tokens."""
    ai = next((m for m in reversed(response.result) if isinstance(m, AIMessage)), None)
    u = (ai.usage_metadata or {}) if ai is not None else {}
    stop = (ai.response_metadata or {}).get("stopReason", "") if ai is not None else ""
    llm.record_usage(step, model_id, u.get("input_tokens", 0), u.get("output_tokens", 0),
                     time.perf_counter() - t0, stop)
    return ai, u.get("input_tokens", 0)


class UsageMiddleware(AgentMiddleware):
    """Logs the lead agent's model calls in the usage log and totals."""

    def __init__(self, llm: LLM, model_id: str, step: str):
        super().__init__()
        self.llm, self.model_id, self.step = llm, model_id, step

    def wrap_model_call(self, request, handler):
        t0 = time.perf_counter()
        response = handler(request)
        _usage(self.llm, self.step, self.model_id, response, t0)
        return response


class CollectorMiddleware(AgentMiddleware):
    """Code-side rules for one collector: status, budget, coverage, tool order, report."""

    def __init__(self, box: ToolBox, budget: Budget, llm: LLM, model_id: str):
        super().__init__()
        self.box, self.budget, self.llm, self.model_id = box, budget, llm, model_id
        self.runs = 0
        self.turns = self.max_steps = self.run_tokens = 0  # this run
        self.total_turns = self.input_tokens = 0
        self.seconds = 0.0
        self.steps: list[dict] = []
        self._order: list[str] = []  # tool call IDs of the current turn, in the model's order
        self._cv = threading.Condition()
        box.budget_left = lambda: not box.wrap_up

    # ------------------------------------------------------------ hooks

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state, runtime):
        self.runs += 1
        if self.runs > self.budget.max_runs:
            return {"messages": [AIMessage(f"Not run: this collector already had {self.budget.max_runs} runs.\n\n"
                                           + self.report())], "jump_to": "end"}
        self.turns = self.run_tokens = 0
        self.max_steps = self.budget.max_steps if self.runs == 1 else max(4, self.budget.max_steps // 2)
        self.box.finished = self.box.wrap_up = False
        return None

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if self.box.finished or self.box.wrap_up:  # finish accepted, or the wrap-up turn has run
            return self._end()
        return None

    def wrap_model_call(self, request, handler):
        self.turns += 1
        self.total_turns += 1
        self.box.step = self.total_turns
        if self.turns > self.max_steps or self.run_tokens >= self.budget.max_input_tokens:
            self.box.wrap_up = True
        left = max(self.max_steps - self.turns, 0)
        # Collectors often read for a whole run and save nothing (qkv-llm-auto: Q1, Q4 and Q5 each ended
        # their first 20-turn run with 0 claims), which costs a second run. Push to save early instead.
        nudge = (not self.box.wrap_up and not self.box.my_claims and self.turns >= max(3, self.max_steps // 3)
                 and (self.turns - max(3, self.max_steps // 3)) % 4 == 0)
        status = (f"STATUS before turn {self.turns}: {left} turns left after this one, about "
                  f"{self.run_tokens // 1000}k of {self.budget.max_input_tokens // 1000}k input tokens used.\n"
                  f"{self.box.status()}" + (f"\n\n{WRAP_UP}" if self.box.wrap_up else "")
                  + (f"\n\n{SAVE_NUDGE}" if nudge else ""))
        t0 = time.perf_counter()
        response = handler(request.override(messages=[*request.messages, HumanMessage(status)]))
        self.seconds += time.perf_counter() - t0
        ai, in_tok = _usage(self.llm, "agent", self.model_id, response, t0)
        self.run_tokens += in_tok
        self.input_tokens += in_tok
        calls = list(ai.tool_calls) if ai is not None else []
        with self._cv:
            self._order = [c["id"] for c in calls]
        self.steps.append({"step": self.total_turns, "run": self.runs, "thought": (ai.text if ai else "")[:400],
                           "tool_calls": [c["name"] if c["name"] != "read_file" else
                                          f"read_file {(c.get('args') or {}).get('file_path', '')}" for c in calls],
                           "input_tokens": in_tok,
                           "output_tokens": (ai.usage_metadata or {}).get("output_tokens", 0) if ai else 0})
        return response

    def wrap_tool_call(self, request, handler):
        """Run one turn's tool calls one at a time, in the order the model listed them
        (LangGraph runs them in parallel threads; a save must come after the read before it)."""
        cid = request.tool_call.get("id")
        with self._cv:
            self._cv.wait_for(lambda: not self._order or cid not in self._order or self._order[0] == cid,
                              timeout=600)
            try:
                return handler(request)
            finally:
                if cid in self._order:
                    self._order.remove(cid)
                self._cv.notify_all()

    @hook_config(can_jump_to=["model", "end"])
    def after_model(self, state, runtime):
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None
        if self.box.wrap_up or self.box.finished:
            return self._end()
        # The model stopped without finishing: code decides, not the model.
        if (last.response_metadata or {}).get("stopReason") == "max_tokens":
            hint = "Your reply was cut off. Make smaller tool calls (fewer claims per save_claims)."
        elif _LEAKED_TOOL_CALL.search(last.text or ""):
            hint = "Your tool call was not received: call it through the tool interface."
        else:
            hint = "Use a tool. If you are done, call finish."
        return {"messages": [HumanMessage(hint)], "jump_to": "model"}

    # ------------------------------------------------------------ report

    def _end(self) -> dict:
        b = self.box
        b.finished = True
        if b.wrap_up and not b.finish_reason:
            b.finish_reason = "budget used up"
        return {"messages": [AIMessage(self.report())], "jump_to": "end"}

    def report(self) -> str:
        """What the lead agent gets back: written by code from what was recorded, not by the model."""
        b = self.box
        qid = b.question.question_id
        per: dict[str, int] = {}
        for c in b.store.claims:
            if c.claim_id in b.my_claims:
                per[c.paper_id] = per.get(c.paper_id, 0) + 1
        problems = b.coverage_problems()
        lines = [f"{qid} collector report (written by code after run {self.runs}, {self.turns} turns):",
                 f"- claims saved: {len(b.my_claims)}" + (f" ({', '.join(f'{k}: {v}' for k, v in sorted(per.items()))})"
                                                          if per else ""),
                 "- coverage rules: " + ("met" if not problems else "NOT met: " + "; ".join(problems))]
        for p in b.readable:
            nodes = [n for n in b.nodes_by_paper[p.paper_id] if n.type != "section"]
            total = sum(n.token_count for n in nodes) or 1
            share = sum(n.token_count for n in nodes if n.node_id in b.seen) / total
            note = f"; marked not relevant: {b.not_relevant[p.paper_id]}" if p.paper_id in b.not_relevant else ""
            lines.append(f"- {p.paper_id}: read/seen {share:.0%} of its text, {per.get(p.paper_id, 0)} claims{note}")
        if b.gaps:
            lines.append("- gaps reported: " + " | ".join(b.gaps))
        if b.finish_reason:
            lines.append(f"- finish reason: {b.finish_reason}")
        return "\n".join(lines)

    def trace(self) -> dict:
        b = self.box
        return {
            "question_id": b.question.question_id, "finish_reason": b.finish_reason or ("never run" if not self.runs else ""),
            "runs": self.runs, "turns": self.total_turns, "input_tokens": self.input_tokens,
            "seconds": round(self.seconds, 1), "claims": list(b.my_claims), "rejected_saves": b.rejected,
            "coverage_problems": b.coverage_problems() if self.runs else ["never run"],
            "counter_searches": b.counter_searches, "not_relevant": b.not_relevant, "gaps": b.gaps,
            "notes": b.notes, "seen": sorted(b.seen), "searched_papers": sorted(b.searched_papers),
            "figure_readings": b.figure_readings, "steps": self.steps, "calls": b.calls,
            "skills_read": sorted({c.split(" ", 1)[1] for s in self.steps for c in s["tool_calls"]
                                   if c.startswith("read_file ")}),
        }


# ------------------------------------------------------------------ building the agents

def skills_middleware() -> list[AgentMiddleware]:
    """Deep Agents skills for a collector: the skill list goes in its system prompt, and it reads a
    SKILL.md with read_file when it needs it. read_file is the only file tool, and it can only see
    app/skills/ (virtual mode blocks paths outside it). Skill text stays in the conversation."""
    from deepagents.backends.filesystem import FilesystemBackend
    from deepagents.middleware.filesystem import FilesystemMiddleware
    from deepagents.middleware.skills import SkillsMiddleware

    backend = FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True)
    return [FilesystemMiddleware(backend=backend, tools=["read_file"], tool_token_limit_before_evict=None),
            SkillsMiddleware(backend=backend, sources=[("/", "Collector")], system_prompt=load_prompt("skills"))]


def _collector(model: BaseChatModel, box: ToolBox, budget: Budget, llm: LLM, topic: str,
               gate: threading.Semaphore, log) -> tuple[CollectorMiddleware, RunnableLambda]:
    q = box.question
    mw = CollectorMiddleware(box=box, budget=budget, llm=llm, model_id=_model_id(model))
    system = (f"{COLLECTOR_PROMPT}\n\nTopic: {topic}\nResearch question {q.question_id}: {q.text}\n"
              + (f"Useful fields: {', '.join(q.needed_fields)}\n" if q.needed_fields else "")
              + f"\nPapers:\n{box.t_list_papers(None)}")
    graph = create_agent(model, tools=langchain_tools(box), system_prompt=system, name=f"collector-{q.question_id}",
                         middleware=[mw, *skills_middleware(),
                                     ContextEditingMiddleware(edits=[TrimContext(keep_tokens=budget.keep_tokens)]),
                                     ModelRetryMiddleware(max_retries=3, on_failure="error")])

    def run(state: dict, config=None) -> dict:
        with gate:  # at most budget.workers collectors talk to Bedrock at once
            t0 = time.monotonic()
            try:
                out = graph.invoke(state, config)
            except Exception as e:  # report to the lead agent and keep the other questions going
                log(f"  {q.question_id}: collector FAILED: {str(e)[:300]}")
                box.finished = True
                box.finish_reason = f"failed: {str(e)[:200]}"
                return {"messages": [AIMessage(f"Collector failed: {str(e)[:300]}\n\n{mw.report()}")]}
        problems = box.coverage_problems()
        log(f"  {q.question_id} run {mw.runs}: {len(box.my_claims)} claims after {mw.total_turns} turns, "
            f"~{mw.input_tokens // 1000}k input tokens, {time.monotonic() - t0:.0f}s"
            + (f", {len(box.rejected)} rejected saves" if box.rejected else "")
            + (f"; coverage gaps: {'; '.join(problems)}" if problems else "; coverage rules met"))
        return out

    return mw, RunnableLambda(run, name=f"collector-{q.question_id}")


def _lead_profile(model: BaseChatModel) -> None:
    """The lead agent only needs task and write_todos: hide Deep Agents' file and shell tools and
    its general-purpose sub-agent, which would add tokens to every call."""
    from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, register_harness_profile
    from deepagents._models import get_model_identifier, get_model_provider

    provider, ident = get_model_provider(model), get_model_identifier(model)
    if not (provider and ident):
        return
    register_harness_profile(f"{provider}:{ident}", HarnessProfile(
        excluded_tools=frozenset({"execute", "ls", "read_file", "write_file", "edit_file", "glob", "grep"}),
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)))


def run_all(llm: LLM, topic: str, questions: list[SubQuestion], papers: list[Paper],
            nodes_by_paper: dict[str, list[Node]], index: Index, raw_dir,
            budget: Budget | None = None, model: BaseChatModel | None = None,
            log=print) -> tuple[list[Claim], dict, list[dict], dict]:
    """Run the lead agent over all sub-questions. Returns claims, per-paper coverage,
    one trace per question, and the lead agent's trace."""
    from deepagents import CompiledSubAgent, create_deep_agent

    budget = budget or Budget()
    model = model or chat_model(llm)
    store = ClaimStore()
    gate = threading.Semaphore(budget.workers)
    collectors: dict[str, tuple[CollectorMiddleware, RunnableLambda]] = {}
    for q in questions:
        box = ToolBox(question=q, papers=papers, nodes_by_paper=nodes_by_paper, index=index, store=store,
                      llm=llm, raw_dir=raw_dir, log=log)
        collectors[q.question_id] = _collector(model, box, budget, llm, topic, gate, log)

    _lead_profile(model)
    prompt = LEAD_PROMPT.format(
        topic=topic, max_runs=budget.max_runs,
        questions="\n".join(f"{q.question_id}: {q.text}" for q in questions),
        papers="\n".join(f"{p.paper_id}: {p.title}" + ("" if nodes_by_paper.get(p.paper_id) else " (not parsed)")
                         for p in papers),
        names=", ".join(f"collector-{q.question_id}" for q in questions))
    subagents = [CompiledSubAgent(name=f"collector-{q.question_id}",
                                  description=f"Collects evidence for {q.question_id}: {q.text}",
                                  runnable=collectors[q.question_id][1]) for q in questions]
    lead = create_deep_agent(model=model, system_prompt=prompt, subagents=subagents, name="lead",
                             middleware=[TodoListMiddleware(), UsageMiddleware(llm, _model_id(model), "lead"),
                                         ModelCallLimitMiddleware(run_limit=3 * len(questions) + 6, exit_behavior="end"),
                                         ModelRetryMiddleware(max_retries=3, on_failure="error")])
    t0 = time.monotonic()
    result = lead.invoke({"messages": [HumanMessage("Start.")]}, {"run_name": "lead"})
    final = next((m.text for m in reversed(result["messages"]) if isinstance(m, AIMessage) and m.text), "")

    # Code, not the lead agent, guarantees every question is collected at least once.
    for qid, (mw, runner) in collectors.items():
        if mw.runs == 0:
            log(f"  {qid}: the lead agent never sent its collector; running it from code")
            q = mw.box.question
            runner.invoke({"messages": [HumanMessage(f"Collect evidence for {qid}: {q.text}")]})

    traces = [mw.trace() for mw, _ in collectors.values()]
    lead_trace = {"final_message": final, "todos": result.get("todos", []), "seconds": round(time.monotonic() - t0, 1),
                  "messages": [{"type": m.type, "text": (m.text or "")[:1500],
                                "tool_calls": [{"name": c["name"], "args": c["args"]} for c in getattr(m, "tool_calls", [])]}
                               for m in result["messages"]]}
    claims = sorted(store.claims, key=lambda c: c.claim_id)
    return claims, paper_coverage(papers, nodes_by_paper, claims, traces), traces, lead_trace


def paper_coverage(papers: list[Paper], nodes_by_paper: dict[str, list[Node]], claims: list[Claim],
                   traces: list[dict]) -> dict:
    """Honest per-paper coverage: how much of each paper the agents actually read or saw."""
    seen = {nid for t in traces for nid in t.get("seen", [])}
    cov = {}
    for p in papers:
        nodes = [n for n in nodes_by_paper.get(p.paper_id, []) if n.type != "section"]
        if not nodes:
            cov[p.paper_id] = {"read": "not_read", "reason": p.screen_reason or "not parsed"}
            continue
        total = sum(n.token_count for n in nodes) or 1
        got = [n for n in nodes if n.node_id in seen]
        share = sum(n.token_count for n in got) / total
        not_addressed = sorted(t["question_id"] for t in traces if p.paper_id in t.get("not_relevant", {}))
        cov[p.paper_id] = {
            "read": "full" if share >= 0.9 else "partial" if got else "not_read",
            "share_read": round(share, 2), "nodes_seen": len(got), "nodes": len(nodes),
            "claims": sum(c.paper_id == p.paper_id for c in claims), "not_addressed": not_addressed,
        }
    return cov
