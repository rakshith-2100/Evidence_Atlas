import json

from app.config import Settings
from app.evaluate import (GoldClaim, Match, match_by_quote, quote_overlap, read_review_marks, score,
                          write_review_sheet)
from app.llm import LLM
from app.read_whole import ExtractedClaim, _Counter, _section_groups, finalize, read_all, render_node
from app.schemas import Node, Paper, SubQuestion, TableData

NODES = [
    Node(node_id="P1/abstract", paper_id="P1", type="abstract", text="Sleep helps motor memory.", token_count=10),
    Node(node_id="P1/s1", paper_id="P1", type="section", text="Results", token_count=1),
    Node(node_id="P1/s1/p1", paper_id="P1", type="paragraph", parent="P1/s1", path="Results",
         text="Tapping speed improved by 21% after sleep in 48 adults.", token_count=50),
    Node(node_id="P1/table1", paper_id="P1", type="table", parent="P1/s1", path="Results", text="Table 1",
         table=TableData(caption="Table 1: Taps", headers=["Group", "Taps"], rows=[["Sleep", "21.3"]]),
         token_count=20),
    Node(node_id="P1/s2", paper_id="P1", type="section", text="Limitations", token_count=1),
    Node(node_id="P1/s2/p1", paper_id="P1", type="paragraph", parent="P1/s2", path="Limitations",
         text="The sample was small and all participants were young.", token_count=40),
]


def test_render_table_shows_row_and_column_numbers():
    out = render_node(NODES[3])
    assert "columns: C0 Group | C1 Taps" in out and "R0: C0 Sleep | C1 21.3" in out


def test_section_groups_keep_abstract_and_whole_sections():
    groups = _section_groups(NODES, budget=80)
    assert len(groups) == 2
    assert all(g[0].node_id == "P1/abstract" for g in groups)
    assert [n.node_id for n in groups[1]] == ["P1/abstract", "P1/s2/p1"]
    assert len(_section_groups(NODES, budget=10_000)) == 1


def test_finalize_checks_quotes():
    extracted = [
        ExtractedClaim(question_id="Q1", claim="Sleep improved tapping by 21%",
                       evidence=[{"node_id": "s1/p1", "quote": "Tapping speed improved by 21% after sleep"}]),
        ExtractedClaim(question_id="Q1", claim="Invented", evidence=[{"node_id": "P1/s1/p1", "quote": "improved by 35%"}]),
        ExtractedClaim(question_id="Q1", claim="Partly ok", evidence=[
            {"node_id": "P1/s1/p1", "quote": "in 48 adults"},
            {"node_id": "P1/s2/p1", "quote": "the sample was large"}]),
        ExtractedClaim(question_id="Q1", claim="Table value", evidence=[
            {"node_id": "P1/table1", "quote": "21.3", "evidence_type": "table", "table_cell": {"row": 0, "col": 1}}]),
        ExtractedClaim(question_id="Q1", claim="Labelled cell", evidence=[
            {"node_id": "P1/table1", "quote": "C1 21.3", "evidence_type": "table", "table_cell": {"row": 0, "col": 1}}]),
        ExtractedClaim(question_id="Q9", claim="Wrong question", evidence=[{"node_id": "P1/s1/p1", "quote": "after sleep in 48 adults"}]),
    ]
    claims = finalize(extracted, "P1", NODES, {"Q1"}, _Counter())
    assert [c.claim_id for c in claims] == ["C001", "C002", "C003", "C004", "C005", "C006"]
    assert claims[0].status == "pending" and claims[0].evidence[0].node_id == "P1/s1/p1"
    assert claims[0].evidence[0].quote_checked
    assert claims[1].status == "rejected" and "quote not found" in claims[1].rejection_reason
    assert claims[2].status == "pending" and len(claims[2].evidence) == 1
    assert claims[2].check_notes[0].startswith("dropped evidence")
    assert claims[3].status == "pending"
    assert claims[4].status == "pending" and claims[4].evidence[0].quote == "21.3"  # label stripped
    assert claims[5].status == "rejected" and "question_id" in claims[5].rejection_reason


class FakeClient:
    def converse(self, **kwargs):
        body = {"claims": [{"question_id": "Q1", "claim": "Sleep improved tapping by 21%",
                            "evidence": [{"node_id": "P1/s1/p1", "quote": "improved by 21% after sleep"}]}],
                "not_addressed": []}
        return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 100, "outputTokens": 50}}


def test_read_all_end_to_end_offline(tmp_path):
    llm = LLM(settings=Settings(), client=FakeClient(), usage_log=tmp_path / "u.jsonl")
    papers = [Paper(paper_id="P1", title="T"), Paper(paper_id="P2", title="Unparsed", screen_reason="parse failed")]
    claims, coverage = read_all(llm, papers, {"P1": NODES, "P2": []},
                                [SubQuestion(question_id="Q1", text="Does sleep help?")])
    assert len(claims) == 1 and claims[0].status == "pending"
    assert coverage["P1"]["read"] == "full" and coverage["P2"]["read"] == "not_read"


def test_quote_overlap_and_matching(tmp_path):
    assert quote_overlap("improved by 21%", "Tapping speed improved by 21% after sleep") == 1.0
    assert quote_overlap("speed improved by 21% after sleep in 48 adults", "improved by 21%") < 0.6
    claims = finalize([ExtractedClaim(question_id="Q1", claim="x",
                                      evidence=[{"node_id": "P1/s1/p1", "quote": "Tapping speed improved by 21%"}])],
                      "P1", NODES, {"Q1"}, _Counter())
    gold = [GoldClaim(gold_id="L1", paper_id="P1", claim="21% gain", quote="improved by 21%"),
            GoldClaim(gold_id="L2", paper_id="P1", claim="small sample", quote="The sample was small", caveat=True)]
    matches = match_by_quote(gold, claims)
    assert matches["L1"].claim_id == "C001" and matches["L2"].claim_id is None

    sheet = tmp_path / "review.csv"
    write_review_sheet(sheet, claims, matches)
    text = sheet.read_text(encoding="utf-8-sig").replace("C001,P1,Q1,pending,x,", "C001,P1,Q1,pending,x,", 1)
    lines = text.splitlines()
    lines[1] = lines[1].replace(",L1,,", ",L1,y,")
    sheet.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    write_review_sheet(sheet, claims, matches)  # re-writing keeps the person's marks
    assert read_review_marks(sheet) == {"C001": True}

    r = score(gold, claims, matches, read_review_marks(sheet))
    assert r.overall["recall"] == 0.5 and r.overall["missed_caveats"] == 1
    assert r.overall["precision"] == 1.0 and r.per_paper["P1"]["missed_caveats"] == 1


def test_read_all_saves_each_paper_and_reuses_it(tmp_path):
    client = FakeClient()
    calls = {"n": 0}
    orig = client.converse

    def counting(**kw):
        calls["n"] += 1
        return orig(**kw)

    client.converse = counting
    llm = LLM(settings=Settings(), client=client, usage_log=tmp_path / "u.jsonl")
    args = ([Paper(paper_id="P1", title="T")], {"P1": NODES}, [SubQuestion(question_id="Q1", text="?")])
    first, _ = read_all(llm, *args, cache_dir=tmp_path / "x", log=lambda *_: None)
    again, cov = read_all(llm, *args, cache_dir=tmp_path / "x", log=lambda *_: None)
    assert calls["n"] == 1 and [c.claim for c in again] == [c.claim for c in first] and cov["P1"]["read"] == "full"
