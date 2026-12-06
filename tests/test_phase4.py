"""Phase 4 offline tests: index, tools, coverage rules, the Deep Agents run (scripted model)."""
import io
import json

import numpy as np
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.agent.deep import Budget, TrimContext, run_all
from app.agent.tools import ClaimStore, ToolBox
from app.config import Settings
from app.llm import LLM
from app.parse.arxiv_html import parse_arxiv_html
from app.prompts import PROMPTS_DIR
from app.retrieval.index import BM25, Index, load_or_embed, tokenize
from app.schemas import Node, Paper, SubQuestion, TableData


def nodes_p(pid, extra_text=""):
    return [
        Node(node_id=f"{pid}/abstract", paper_id=pid, type="abstract", path="Abstract",
             text=f"We present model {pid}. It is fast. {extra_text}", next=f"{pid}/s1/p1"),
        Node(node_id=f"{pid}/s1", paper_id=pid, type="section", path="Results", text="Results"),
        Node(node_id=f"{pid}/s1/p1", paper_id=pid, type="paragraph", path="Results", parent=f"{pid}/s1",
             text="Sliding window attention reduces memory by 50% at 16k tokens.", prev=f"{pid}/abstract",
             links=[f"{pid}/table1"]),
        Node(node_id=f"{pid}/table1", paper_id=pid, type="table", path="Results", parent=f"{pid}/s1",
             text="Table 1: Scores\nModel | MMLU\nA | 60.1%",
             table=TableData(caption="Table 1: Scores", headers=["Model", "MMLU"], rows=[["A", "60.1%"]])),
        Node(node_id=f"{pid}/fig1", paper_id=pid, type="figure", path="Results", parent=f"{pid}/s1",
             text="Figure 1: Accuracy of model A across benchmarks.", image_url="https://arxiv.org/html/x/a.png"),
        Node(node_id=f"{pid}/s2", paper_id=pid, type="section", path="Limitations", text="Limitations"),
        Node(node_id=f"{pid}/s2/p1", paper_id=pid, type="paragraph", path="Limitations", parent=f"{pid}/s2",
             text="Our evaluation covers English benchmarks only."),
    ]


def papers():
    return [Paper(paper_id="P1", title="Paper one", abstract="We present model P1. It is fast."),
            Paper(paper_id="P2", title="Paper two", abstract="A survey of chatbots.")]


def corpus():
    return {"P1": nodes_p("P1"), "P2": nodes_p("P2", "Chatbots are popular.")}


def make_box(tmp_path, llm=None):
    nodes = corpus()
    idx = Index([n for ns in nodes.values() for n in ns])
    llm = llm or LLM(settings=Settings(), client=object(), usage_log=None)
    return ToolBox(question=SubQuestion(question_id="Q1", text="Is it efficient?"), papers=papers(),
                   nodes_by_paper=nodes, index=idx, store=ClaimStore(), llm=llm, raw_dir=tmp_path)


# ------------------------------------------------------------------ index

def test_bm25_prefers_exact_terms():
    docs = [tokenize("sliding window attention memory"), tokenize("bananas and apples"), tokenize("attention")]
    s = BM25(docs).scores(tokenize("sliding window"))
    assert s.argmax() == 0 and s[1] == 0


def test_search_filters_and_caps_per_paper():
    idx = Index([n for ns in corpus().values() for n in ns])
    hits = idx.search("sliding window attention memory table scores", k=10, per_paper=2)
    per = {}
    for h in hits:
        per[h.node.paper_id] = per.get(h.node.paper_id, 0) + 1
    assert max(per.values()) <= 2
    assert all(h.node.paper_id == "P2" for h in idx.search("memory", paper_id="P2"))
    assert all(h.node.paper_id != "P1" for h in idx.search("memory", exclude_papers={"P1"}))
    assert all(h.node.type == "table" for h in idx.search("scores", node_type="table"))
    assert not any(h.node.type == "section" for h in idx.search("results limitations"))


class FakeEmbedder:
    model_id = "fake.embed"

    def __init__(self):
        self.calls = 0

    def embed(self, texts, input_type):
        self.calls += 1
        rng = np.random.default_rng(len(texts))
        m = rng.normal(size=(len(texts), 8)).astype(np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_embeddings_are_cached(tmp_path):
    emb = FakeEmbedder()
    a = load_or_embed(["one", "two"], tmp_path, emb)
    b = load_or_embed(["two", "one"], tmp_path, emb)
    assert emb.calls == 1
    assert np.allclose(a[0], b[1])
    load_or_embed(["one", "three"], tmp_path, emb)
    assert emb.calls == 2


def test_rerank_reorders_and_failure_falls_back():
    class Rr:
        def rerank(self, q, docs):
            return [(i, 1.0 - i / 10) for i in reversed(range(len(docs)))]
    idx = Index([n for n in nodes_p("P1")], reranker=Rr())
    plain = Index([n for n in nodes_p("P1")]).search("memory attention scores", k=3)
    rr = idx.search("memory attention scores", k=3)
    assert plain and rr and [h.node.node_id for h in rr] != [h.node.node_id for h in plain]

    class Broken:
        def rerank(self, q, docs):
            raise RuntimeError("denied")
    assert Index(nodes_p("P1"), reranker=Broken()).search("memory", k=2)


def test_arxiv_figure_image_url():
    html = ('<html><body><article><section id="S1"><h2>Results</h2>'
            '<figure class="ltx_figure" id="S1.F1"><img src="2310.06825v1/x1.png"/>'
            '<figcaption><span class="ltx_tag">Figure 1:</span> Bars.</figcaption></figure></section></article></body></html>')
    doc = parse_arxiv_html(html)
    fig = doc.sections[0].blocks[0]
    assert fig.image == "https://arxiv.org/html/2310.06825v1/x1.png"


# ------------------------------------------------------------------ tools

def claim_input(node_id="P1/s1/p1", quote="reduces memory by 50% at 16k tokens", **kw):
    return {"claims": [{"paper_id": "P1", "claim": "SWA reduces memory by 50% at 16k tokens.",
                        "evidence": [{"node_id": node_id, "quote": quote, **kw}]}]}


def test_save_requires_reading_and_exact_quote(tmp_path):
    box = make_box(tmp_path)
    out = box.execute("save_claims", claim_input())
    assert "REJECTED" in out and "have not read" in out
    box.execute("read_node", {"node_id": "P1/s1/p1"})
    out = box.execute("save_claims", claim_input(quote="reduces memory by 70%"))
    assert "REJECTED" in out and "quote" in out.lower()
    out = box.execute("save_claims", claim_input())
    assert "saved as C001" in out
    assert "already saved as C001" in box.execute("save_claims", claim_input())
    assert len(box.store.claims) == 1 and len(box.rejected) == 2


def test_table_cell_and_figure_reading(tmp_path, monkeypatch):
    box = make_box(tmp_path)
    box.execute("read_table", {"table_id": "P1/table1"})
    out = box.execute("save_claims", {"claims": [{"paper_id": "P1", "claim": "A scores 60.1% on MMLU.", "evidence": [
        {"node_id": "P1/table1", "quote": "60.1%", "evidence_type": "table", "table_cell": {"row": 0, "col": 1}}]}]})
    assert "saved" in out
    monkeypatch.setattr("app.agent.tools.view_figure", lambda llm, node, q, raw: "Bars at about 60%.")
    assert "ESTIMATED" in box.execute("view_figure", {"figure_id": "P1/fig1", "question": "accuracy?"})
    box.execute("save_claims", {"claims": [{"paper_id": "P1", "claim": "A reaches about 60% accuracy.", "evidence": [
        {"node_id": "P1/fig1", "quote": "Accuracy of model A across benchmarks", "evidence_type": "figure"}]}]})
    fig_claim = box.store.claims[-1]
    assert fig_claim.evidence[0].figure_reading == "Bars at about 60%."


def test_rereading_is_flagged_and_status_warns(tmp_path):
    box = make_box(tmp_path)
    box.step = 1
    assert not box.execute("read_node", {"node_id": "P1/s1/p1"}).startswith("(You already read")
    box.execute("read_node", {"node_id": "P1/abstract"})
    box.step = 3
    assert box.execute("read_node", {"node_id": "P1/s1/p1"}).startswith("(You already read this at turn 1")
    assert "WARNING: 3 reads since your last save" in box.status()
    box.execute("save_claims", claim_input())
    assert "WARNING" not in box.status()


def test_claims_sent_as_json_string_are_accepted(tmp_path):
    box = make_box(tmp_path)
    box.execute("read_node", {"node_id": "P1/s1/p1"})
    assert "saved as C001" in box.execute("save_claims", {"claims": json.dumps(claim_input()["claims"])})


def test_bad_tool_input_is_reported_not_raised(tmp_path):
    box = make_box(tmp_path)
    assert box.execute("read_node", {"node_id": "P9/x"}).startswith("ERROR")
    assert box.execute("expand", {"node_id": "P1/s1/p1", "direction": "sideways"}).startswith("ERROR")
    assert box.execute("nope", {}).startswith("ERROR")


def test_section_read_and_paging(tmp_path):
    box = make_box(tmp_path)
    big = Node(node_id="P1/table2", paper_id="P1", type="table", path="Results", parent="P1/s1",
               text="Table 2", table=TableData(caption="Table 2", headers=["a", "b"],
                                               rows=[[f"row{i}", "x" * 50] for i in range(400)]))
    box.nodes_by_paper["P1"].append(big)
    box.by_id[big.node_id] = big
    page1 = box.execute("read_table", {"table_id": "P1/table2"})
    assert "page 1 of" in page1 and len(page1) <= 8_100
    page2 = box.execute("read_table", {"table_id": "P1/table2", "page": 2})
    assert "row" in page2 and page2 != page1
    sec = box.execute("read_node", {"node_id": "P1/s1"})
    assert "Sliding window" in sec and "P1/s1/p1" in box.seen
    assert "Table 1" in box.execute("expand", {"node_id": "P1/s1/p1", "direction": "links"})


def test_coverage_rules_block_finish_until_met(tmp_path):
    box = make_box(tmp_path)
    box.execute("read_node", {"node_id": "P1/s1/p1"})
    box.execute("save_claims", claim_input())
    out = box.execute("finish", {"reason": "done"})
    assert out.startswith("REFUSED")
    assert "abstract" in out and "limitations" in out and "search_counter_evidence" in out and "P2" in out
    box.execute("read_node", {"node_id": "P1/abstract"})
    box.execute("search", {"query": "limitations", "paper_id": "P1"})
    box.execute("search_counter_evidence", {"claim_id": "C001"})
    box.execute("mark_not_relevant", {"paper_id": "P2", "reason": "about chatbots"})
    assert box.coverage_problems() == []
    assert box.execute("finish", {"reason": "done"}) == "finished" and box.finished


def test_finish_with_no_claims_needs_not_relevant_or_a_gap(tmp_path):
    box = make_box(tmp_path)
    box.execute("search", {"query": "memory", "paper_id": "P1"})
    box.execute("search", {"query": "memory", "paper_id": "P2"})
    assert "no claims saved" in box.execute("finish", {"reason": "done"})
    box.execute("report_gap", {"text": "No paper measures energy use."})
    assert box.execute("finish", {"reason": "done"}) == "finished"


def test_finish_allowed_when_budget_is_gone(tmp_path):
    box = make_box(tmp_path)
    box.budget_left = lambda: False
    assert box.execute("finish", {"reason": "out of budget"}).startswith("finished")


# ------------------------------------------------------------------ Deep Agents run with a scripted model

class ScriptedChat(BaseChatModel):
    """Plays fixed turns per agent: scripts["lead"] for the lead agent, scripts["Q1"] for collector-Q1.
    A turn is a list of (tool, args) or a plain string (a reply without tool calls)."""

    scripts: dict = Field(default_factory=dict)
    seen: dict = Field(default_factory=dict)  # agent -> list of message lists it was sent

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system = next((m.text for m in messages if isinstance(m, SystemMessage)), "")
        who = "lead" if "You lead evidence collection" in system else system.split("Research question ")[1][:2]
        self.seen.setdefault(who, []).append(messages)
        script = self.scripts.setdefault(who, [])
        turn = script.pop(0) if script else ("Done." if who == "lead" else [("finish", {"reason": "done"})])
        n = sum(len(v) for v in self.seen.values())
        usage = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
        if isinstance(turn, str):
            msg = AIMessage(content=turn, usage_metadata=usage)
        else:
            msg = AIMessage(content="Missing: evidence.", usage_metadata=usage, tool_calls=[
                {"name": name, "args": args, "id": f"c{n}-{i}", "type": "tool_call"} for i, (name, args) in enumerate(turn)])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def send(qid):
    return ("task", {"description": f"Collect evidence for {qid}.", "subagent_type": f"collector-{qid}"})


def run_deep(tmp_path, scripts, budget=None, questions=("Q1",)):
    nodes = corpus()
    model = ScriptedChat(scripts=scripts)
    llm = LLM(settings=Settings(), client=object(), usage_log=None)
    qs = [SubQuestion(question_id=q, text="Is it efficient?") for q in questions]
    claims, cov, traces, lead = run_all(llm, "topic", qs, papers(), nodes, Index([n for ns in nodes.values() for n in ns]),
                                        tmp_path, budget=budget or Budget(), model=model, log=lambda *_: None)
    return model, llm, claims, cov, {t["question_id"]: t for t in traces}, lead


def test_deep_agent_end_to_end(tmp_path):
    model, llm, claims, cov, traces, lead = run_deep(tmp_path, {
        "lead": [[("write_todos", {"todos": [{"content": "Q1", "status": "in_progress"}]}), send("Q1")], "All covered."],
        "Q1": [
            [("search", {"query": "memory sliding window", "paper_id": "P1"}), ("read_node", {"node_id": "P1/abstract"})],
            [("read_node", {"node_id": "P1/s1/p1"}), ("save_claims", claim_input())],  # same turn: read runs first
            [("finish", {"reason": "done"})],  # refused: limitations, counter search, P2
            [("search", {"query": "limitations", "paper_id": "P1"}), ("search_counter_evidence", {"claim_id": "C001"}),
             ("mark_not_relevant", {"paper_id": "P2", "reason": "off topic"})],
            [("finish", {"reason": "done"})],
        ]})
    t = traces["Q1"]
    assert [c.claim_id for c in claims] == ["C001"]
    assert t["finish_reason"] == "done" and t["coverage_problems"] == [] and t["runs"] == 1 and t["turns"] == 5
    assert "REFUSED" in next(c["result"] for c in t["calls"] if c["tool"] == "finish")
    # a status block is shown before every collector turn
    assert all("Coverage still missing" in msgs[-1].text for msgs in model.seen["Q1"])
    # the lead agent gets the report written by code, then finishes
    tool_msgs = [m for m in model.seen["lead"][-1] if isinstance(m, ToolMessage)]
    assert any("Q1 collector report" in m.text and "coverage rules: met" in m.text for m in tool_msgs)
    assert lead["final_message"] == "All covered."
    assert cov["P1"]["claims"] == 1 and cov["P2"]["not_addressed"] == ["Q1"]
    assert llm.totals.by_step["agent"]["calls"] == 5 and llm.totals.by_step["lead"]["calls"] == 2


def test_budget_end_gives_one_wrap_up_turn(tmp_path):
    model, _, claims, _, traces, _ = run_deep(tmp_path, {
        "lead": [[send("Q1")]],
        "Q1": [[("read_node", {"node_id": "P1/s1/p1"})], [("read_node", {"node_id": "P1/abstract"})],
               [("search", {"query": "x"}), ("save_claims", claim_input())]],  # wrap-up turn: search refused
    }, budget=Budget(max_steps=2))
    t = traces["Q1"]
    assert t["finish_reason"] == "budget used up" and t["claims"] == ["C001"] and t["coverage_problems"]
    assert t["turns"] == 3
    search = next(c for c in t["calls"] if c["tool"] == "search")
    assert search["result"].startswith("ERROR: the budget is used up")
    assert "BUDGET USED UP" in model.seen["Q1"][-1][-1].text


def test_stopping_without_finish_is_refused_by_code(tmp_path):
    model, _, _, _, traces, _ = run_deep(tmp_path, {
        "lead": [[send("Q1")]],
        "Q1": ["I think I am done.",
               [("mark_not_relevant", {"paper_id": "P1", "reason": "x"}), ("mark_not_relevant", {"paper_id": "P2", "reason": "y"})],
               [("finish", {"reason": "nothing relevant"})]],
    })
    assert traces["Q1"]["finish_reason"] == "nothing relevant"
    assert any("Use a tool" in m.text for m in model.seen["Q1"][1] if isinstance(m, HumanMessage))


def test_trim_context_keeps_recent_results_by_tokens_and_cuts_old_saves():
    def ai(i, name, args):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"t{i}", "type": "tool_call"}])

    def res(i, name, text):
        return ToolMessage(text, tool_call_id=f"t{i}", name=name)

    msgs = [HumanMessage("start"),
            ai(0, "read_file", {"file_path": "/x/SKILL.md"}), res(0, "read_file", "skill " * 300),
            ai(1, "save_claims", {"claims": [{"claim": "a"}, {"claim": "b"}]}), res(1, "save_claims", "#1 saved as C001"),
            ai(2, "read_node", {"node_id": "P1/s1"}), res(2, "read_node", "old " * 3000),
            ai(3, "read_node", {"node_id": "P1/s2"}), res(3, "read_node", "mid " * 600),
            ai(4, "save_claims", {"claims": [{"claim": "c"}]}), res(4, "save_claims", "#1 saved as C002"),
            ai(5, "search", {"query": "q"}), res(5, "search", "new " * 600)]
    TrimContext(keep_tokens=1_500).apply(msgs, count_tokens=lambda ms: sum(len(m.text) // 4 for m in ms))
    text = {m.tool_call_id: m.text for m in msgs if isinstance(m, ToolMessage)}
    assert text["t0"].startswith("skill")  # skills are kept
    assert text["t5"].startswith("new") and text["t4"].startswith("#1 saved")  # newest fit in the budget
    assert text["t2"].startswith("[old result cleared")  # the big old read is cleared
    assert msgs[3].tool_calls[0]["args"] == {"claims": "[2 claims sent; see the result]"}
    assert msgs[9].tool_calls[0]["args"] == {"claims": [{"claim": "c"}]}  # latest save kept


def test_collector_reads_skills_and_only_skills(tmp_path):
    model, _, _, _, traces, _ = run_deep(tmp_path, {
        "lead": [[send("Q1")]],
        "Q1": [[("read_file", {"file_path": "/reading-tables/SKILL.md"}),
                ("read_file", {"file_path": "/../prompts/collector.md"}),  # outside app/skills: refused
                ("read_file", {"file_path": str(PROMPTS_DIR / "lead.md")})],  # absolute path: refused
               [("mark_not_relevant", {"paper_id": "P1", "reason": "x"}),
                ("mark_not_relevant", {"paper_id": "P2", "reason": "y"})], [("finish", {"reason": "done"})]],
    })
    first = model.seen["Q1"][0]
    system = next(m.text for m in first if isinstance(m, SystemMessage))
    for skill in ("reading-tables", "reading-figures", "finding-limitations", "checking-counter-evidence"):
        assert skill in system
    results = [m for m in model.seen["Q1"][1] if isinstance(m, ToolMessage)]
    assert "# Reading tables" in results[0].text
    assert "You collect evidence" not in results[1].text, "read outside app/skills"
    assert "You lead evidence" not in results[2].text, "read outside app/skills"
    assert "/reading-tables/SKILL.md" in traces["Q1"]["skills_read"]
    # skill text is kept when old tool results are cleared
    assert any("# Reading tables" in m.text for m in model.seen["Q1"][-1] if isinstance(m, ToolMessage))


def test_code_runs_collectors_the_lead_skipped_and_caps_reruns(tmp_path):
    _, _, _, _, traces, _ = run_deep(tmp_path, {
        "lead": [[send("Q1")], [send("Q1")], [send("Q1")], "Done."],
        "Q1": [[("mark_not_relevant", {"paper_id": "P1", "reason": "x"}),
                ("mark_not_relevant", {"paper_id": "P2", "reason": "y"})], [("finish", {"reason": "r1"})],
               [("finish", {"reason": "r2"})]],
        "Q2": [[("mark_not_relevant", {"paper_id": "P1", "reason": "x"}),
                ("mark_not_relevant", {"paper_id": "P2", "reason": "y"})], [("finish", {"reason": "from code"})]],
    }, questions=("Q1", "Q2"))
    assert traces["Q1"]["runs"] == 3 and traces["Q1"]["finish_reason"] == "r2"  # third send refused by code
    assert traces["Q2"]["runs"] == 1 and traces["Q2"]["finish_reason"] == "from code"


# ------------------------------------------------------------------ invoke_json

def test_invoke_json_records_tokens_and_cost(tmp_path):
    class C:
        def invoke_model(self, modelId, body):
            return {"body": io.BytesIO(json.dumps({"embeddings": {"float": [[0.1, 0.2]]}}).encode()),
                    "ResponseMetadata": {"HTTPHeaders": {"x-amzn-bedrock-input-token-count": "1000000"}}}
    llm = LLM(settings=Settings(), client=C(), usage_log=tmp_path / "u.jsonl")
    out = llm.invoke_json("cohere.embed-v4:0", {"texts": ["a"]}, step="embed")
    assert out["embeddings"]["float"][0] == [0.1, 0.2]
    assert abs(llm.totals.cost_usd - 0.12) < 1e-9 and llm.totals.by_step["embed"]["input_tokens"] == 1_000_000
