"""Phase 6: the article design agent (concepts, figures, tables, key numbers, references, source map)."""
import json
import re

import pytest

from app.concepts import Term, candidates, define
from app.config import Settings
from app.design import ArticlePlan, PlannedBlock, PlannedSection, figure_assets, plan_problems, plan_text
from app.licence import licence_label, reuse_allowed
from app.llm import LLM
from app.render.page import reference_numbers, render_page, source_map
from app.schemas import (Article, Claim, Concept, ConceptsBlock, Evidence, FigureBlock, HeadingBlock, KeyNumberBlock,
                         Node, Paper, ParagraphBlock, Sentence, ShortAnswerBlock, SubQuestion, TableBlock,
                         TableCellText, TableRow)
from app.traceability import trace_page
from app.verify.sentence_verifier import check_and_fix
from app.write import article_problems, replace_units, units


def claim(cid, pid, text, quote):
    return Claim(claim_id=cid, question_id="Q1", paper_id=pid, claim=text, status="kept", verdict="supported",
                 evidence=[Evidence(node_id=f"{pid}/s1/p1", quote=quote, quote_checked=True)])


KEPT = {
    "C001": claim("C001", "P1", "GQA decodes 5.4x faster than MHA", "decodes 5.4x faster"),
    "C002": claim("C002", "P2", "MQA keeps accuracy within 1 point", "within 1 point of the baseline"),
    "C003": claim("C003", "P2", "MQA cuts memory traffic", "cuts memory traffic"),
}
NODES = {
    "P1": [Node(node_id="P1/s1/p1", paper_id="P1", type="paragraph", path="Results",
                text="Our model decodes 5.4x faster than the baseline."),
           Node(node_id="P1/intro/p1", paper_id="P1", type="paragraph", path="Introduction",
                text="The KV cache is the memory that stores keys and values of past tokens during decoding."),
           Node(node_id="P1/fig1", paper_id="P1", type="figure", text="Figure 1: GQA groups query heads.",
                image_url="https://arxiv.org/html/x/fig1.png")],
    "P2": [Node(node_id="P2/s1/p1", paper_id="P2", type="paragraph", path="Results",
                text="Quality stays within 1 point of the baseline while it cuts memory traffic."),
           Node(node_id="P2/fig3", paper_id="P2", type="figure", text="Figure 3: Memory per token.",
                image_url="https://arxiv.org/html/y/fig3.png")],
}
PAPERS = {"P1": Paper(paper_id="P1", title="GQA: Training Generalized Multi-Query Transformer Models",
                      authors=["J. Ainslie", "J. Lee-Thorp", "M. de Jong", "Y. Zemlyanskiy"], year=2023,
                      arxiv_id="2305.13245", license="http://creativecommons.org/licenses/by/4.0/"),
          "P2": Paper(paper_id="P2", title="Fast Transformer Decoding", authors=["N. Shazeer"], year=2019,
                      arxiv_id="1911.02150")}
CONCEPT = Concept(concept_id="D01", term="KV cache", paper_id="P1", status="kept", verdict="supported",
                  explanation="The memory that keeps the keys and values of earlier tokens while the model writes.",
                  evidence=[Evidence(node_id="P1/intro/p1", quote="memory that stores keys and values of past tokens",
                                     quote_checked=True)])

TABLE = TableBlock(title="Speed and quality", row_header="Method", columns=["Speed", "Quality"], rows=[
    TableRow(label="GQA", cells=[TableCellText(text="5.4x faster", claim_ids=["C001"]), TableCellText()]),
    TableRow(label="MQA", cells=[TableCellText(text="less memory traffic", claim_ids=["C003"]),
                                 TableCellText(text="within 1 point", claim_ids=["C002"])]),
])
ARTICLE = Article(title="Sharing keys and values", summary=[
    Sentence(text="Sharing keys speeds decoding.", kind="evidence", claim_ids=["C001"])], blocks=[
    ShortAnswerBlock(text="Sharing keys and values makes decoding faster at little cost.", claim_ids=["C001", "C002"]),
    ConceptsBlock(concept_ids=["D01"]),
    HeadingBlock(text="What the studies found"),
    KeyNumberBlock(value="5.4x", label="faster decoding with GQA", claim_ids=["C001"]),
    TABLE,
    FigureBlock(node_id="P2/fig3", sentences=[Sentence(text="MQA cuts memory traffic.", kind="evidence",
                                                       claim_ids=["C003"])]),
    FigureBlock(node_id="P1/fig1", sentences=[Sentence(text="GQA is faster.", kind="evidence", claim_ids=["C001"])]),
])


def figures():
    return figure_assets(list(KEPT.values()), PAPERS, NODES, raw_dir=None)  # licences given: no network


# ---------------------------------------------------------------- licence

def test_reuse_allowed_only_for_open_licences():
    for ok in ["http://creativecommons.org/licenses/by/4.0/", "http://creativecommons.org/licenses/by-sa/4.0/",
               "http://creativecommons.org/publicdomain/zero/1.0/", "CC BY 4.0", "Public domain"]:
        assert reuse_allowed(ok), ok
    for no in ["", None, "http://arxiv.org/licenses/nonexclusive-distrib/1.0/",
               "http://creativecommons.org/licenses/by-nc-sa/4.0/", "http://creativecommons.org/licenses/by-nd/4.0/",
               "CC BY-NC 4.0"]:
        assert not reuse_allowed(no), no
    assert licence_label("http://creativecommons.org/licenses/by/4.0/") == "CC BY 4.0"


def test_figure_assets_shows_only_licensed_figures():
    figs = {f.node_id: f for f in figures()}
    assert figs["P1/fig1"].may_show and not figs["P2/fig3"].may_show  # P2 has arXiv's default licence


# ---------------------------------------------------------------- writer checks

def test_visual_blocks_pass_code_checks():
    assert article_problems(ARTICLE, KEPT, set(), {"D01"}, {"P1/fig1", "P2/fig3"}) == []


def test_visual_block_problems():
    bad_table = TABLE.model_copy(update={"rows": [
        TableRow(label="GQA", cells=[TableCellText(text="6.1x faster", claim_ids=["C001"]), TableCellText()]),
        TableRow(label="MQA", cells=[TableCellText(text="less traffic"), TableCellText(claim_ids=["C002"])])]})
    bad = ARTICLE.model_copy(update={"blocks": [
        ARTICLE.blocks[0], ConceptsBlock(concept_ids=["D09"]),
        KeyNumberBlock(value="7x", label="faster", claim_ids=["C001"]), bad_table,
        FigureBlock(node_id="P9/fig1", sentences=[Sentence(text="x", kind="evidence", claim_ids=["C001"])])]})
    problems = " | ".join(article_problems(bad, KEPT, set(), {"D01"}, {"P1/fig1"}))
    for expected in ["unknown concept IDs ['D09']", "'P9/fig1' is not in the list", "numbers ['6.1'] are not in",
                     "a filled cell needs claim_ids", "an empty cell cites claims", "key number '7x'"]:
        assert expected in problems, expected


def test_units_cover_cells_key_numbers_and_figures():
    us = {u.ref: u for u in units(ARTICLE)}
    assert us["B3"].text == "5.4x: faster decoding with GQA" and not us["B3"].rewritable
    assert us["B4.r1.c1"].text == 'In "Speed and quality": GQA, Speed: 5.4x faster' and not us["B4.r1.c1"].rewritable
    assert "B4.r1.c2" not in us  # empty cells are not checked
    assert us["B5.1"].text == "MQA cuts memory traffic." and us["B5.1"].rewritable


def test_replace_units_empties_cells_and_drops_blocks():
    out = replace_units(ARTICLE, {"B3": None, "B4.r1.c1": None, "B6.1": None})
    kinds = [b.type for b in out.blocks]
    assert "key_number" not in kinds and kinds.count("figure") == 1  # the emptied figure is dropped
    assert "table" not in kinds  # GQA row lost its only cell: one row left is no comparison
    out = replace_units(ARTICLE, {"B4.r2.c2": None})
    table = next(b for b in out.blocks if b.type == "table")
    assert table.columns == ["Speed"] and [c.text for r in table.rows for c in r.cells] == ["5.4x faster",
                                                                                             "less memory traffic"]
    full = lambda i: TableCellText(text=f"v{i}", claim_ids=["C001"])  # noqa: E731
    diagonal = TABLE.model_copy(update={"columns": ["Speed", "Quality", "Cost"], "rows": [
        TableRow(label=label, cells=[full(i) if i == r else TableCellText() for i in range(3)])
        for r, label in enumerate("ABC")]})
    art = ARTICLE.model_copy(update={"blocks": [ARTICLE.blocks[0], diagonal]})
    # 3 of 9 cells filled (e.g. after the verifier emptied the rest): the table is dropped
    assert "table" not in [b.type for b in replace_units(art, {}).blocks]


def test_table_shape_problems():
    shifted = TABLE.model_copy(update={"columns": ["Method", "Speed"], "rows": [
        TableRow(label="GQA", cells=[TableCellText(text="GQA", claim_ids=["C001"]),
                                     TableCellText(text="5.4x faster", claim_ids=["C001"])]),
        TableRow(label="MQA", cells=[TableCellText(), TableCellText(text="within 1 point", claim_ids=["C002"])])]})
    labels = TABLE.model_copy(update={"columns": ["Metric", "Speed"]})
    problems = " | ".join(article_problems(ARTICLE.model_copy(update={"blocks": [ARTICLE.blocks[0], shifted, labels]}),
                                           KEPT, set()))
    for expected in ["row label column 'Method' must not also be in columns", "first cell repeats the row label",
                     "columns ['Metric'] hold labels"]:
        assert expected in problems, expected


class FakeVerifier:
    """Flags units containing '5.4x'; the rewriter must never be asked about table cells or key numbers."""

    def __init__(self):
        self.fixed: list[str] = []

    def converse(self, **kw):
        system, prompt = kw["system"][0]["text"], kw["messages"][-1]["content"][0]["text"]
        if system.startswith("You check sentences"):
            verdicts = [{"ref": ref, "verdict": "unsupported" if "5.4x" in text else "supported",
                         "problem": "number" if "5.4x" in text else ""}
                        for ref, text in re.findall(r"ref (\S+) \|[^\n]*\n[^\n]*\nSENTENCE: ([^\n]*)",
                                                    kw["messages"][0]["content"][0]["text"])]
            body = {"verdicts": verdicts}
        elif system.startswith("You fix sentences"):
            refs = re.findall(r"ref (\S+) \(", prompt)
            self.fixed += refs
            body = {"fixes": [{"ref": r, "action": "delete"} for r in refs]}
        else:
            raise AssertionError(system[:80])
        return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}}


def test_check_and_fix_deletes_cells_and_key_numbers_without_rewriting(tmp_path):
    client = FakeVerifier()
    llm = LLM(Settings(), client=client, usage_log=tmp_path / "u.jsonl")
    final, _, cut = check_and_fix(llm, ARTICLE, KEPT, log=lambda *_: None)
    assert not any(r.startswith("B3") or ".r" in r for r in client.fixed)
    assert all("5.4x" not in u.text for u in units(final))
    assert "key_number" not in [b.type for b in final.blocks] and not cut


class BrokenOnce(FakeVerifier):
    """Returns bad JSON for any batch with more than 2 sentences."""

    def converse(self, **kw):
        n = len(re.findall(r"\nSENTENCE: ", kw["messages"][0]["content"][0]["text"]))
        if kw["system"][0]["text"].startswith("You check sentences") and n > 2:
            return {"output": {"message": {"role": "assistant", "content": [{"text": '{"verdicts": [{"ref" "x"'}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}}
        return super().converse(**kw)


def test_sentence_check_splits_a_batch_the_verifier_cannot_answer(tmp_path):
    from app.verify.sentence_verifier import check_units
    llm = LLM(Settings(), client=BrokenOnce(), usage_log=tmp_path / "u.jsonl")
    checks = check_units(llm, units(ARTICLE), KEPT, round_no=0)
    assert len(checks) == len(units(ARTICLE))
    assert {c.ref for c in checks if c.verdict == "unsupported"} == {u.ref for u in units(ARTICLE) if "5.4x" in u.text}


# ---------------------------------------------------------------- design plan

def test_plan_problems():
    plan = ArticlePlan(title="t", sections=[
        PlannedSection(heading="", blocks=[PlannedBlock(kind="paragraph", about="hook")]),
        PlannedSection(heading="Findings", blocks=[PlannedBlock(kind="figure", about="a figure", refs=["C001"]),
                                                   PlannedBlock(kind="table", about="t", refs=["D01"])]),
        PlannedSection(heading="End", blocks=[PlannedBlock(kind="paragraph", about="x", refs=["C404"])])])
    problems = " | ".join(plan_problems(plan, set(KEPT), {"D01"}, {"P1/fig1"}, {"G01"}))
    for expected in ["unknown IDs ['C404']", "must name one figure ID", "table block 't' must list the claim IDs",
                     "needs a short_answer", "plan a concepts block", "plan a gaps block"]:
        assert expected in problems, expected
    assert "Section 2: Findings" in plan_text(plan)
    debate = plan.model_copy(update={"sections": [*plan.sections, PlannedSection(heading="Clash", blocks=[
        PlannedBlock(kind="debate", about="d", refs=["C002", "C003"])])]})
    claim_paper = {k: c.paper_id for k, c in KEPT.items()}
    assert any("same paper" in p for p in plan_problems(debate, set(KEPT), set(), set(), set(), claim_paper))


def test_gap_ids_in_claim_ids_are_removed_before_checks():
    from app.write import drop_uncited
    dropped: list[dict] = []
    data = {"title": "t", "summary": [], "blocks": [{"type": "paragraph", "sentences": [
        {"text": "Nobody tested it.", "kind": "interpretation", "claim_ids": ["G13"]},
        {"text": "GQA is faster.", "kind": "evidence", "claim_ids": ["C001", "G02"]}]}]}
    out = drop_uncited(data, dropped)
    assert out["blocks"][0]["sentences"] == [{"text": "GQA is faster.", "kind": "evidence", "claim_ids": ["C001"]}]
    assert dropped[0]["text"] == "Nobody tested it."


# ---------------------------------------------------------------- concepts

def test_concept_candidates_prefer_defining_passages():
    found = candidates(Term(term="KV cache", why="speed claims", words=["keys and values"]), NODES)
    assert found[0].node_id == "P1/intro/p1"


class FakeDefiner:
    def __init__(self):
        self.calls = 0

    def converse(self, **kw):
        self.calls += 1
        quote = "a memory for everything" if self.calls == 1 else "memory that stores keys and values of past tokens"
        body = {"found": True, "passage": 1, "quote": quote, "explanation": "Memory for earlier keys and values."}
        return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}}


def test_define_rejects_quotes_not_in_the_passage(tmp_path):
    client = FakeDefiner()
    llm = LLM(Settings(), client=client, usage_log=tmp_path / "u.jsonl")
    node, d = define(llm, Term(term="KV cache", why="x"), [NODES["P1"][1]], PAPERS)
    assert client.calls == 2 and node.node_id == "P1/intro/p1" and d.quote.startswith("memory that stores")


# ---------------------------------------------------------------- page

def test_reference_numbers_follow_first_citation():
    claim_paper = {k: c.paper_id for k, c in KEPT.items()}
    refs = reference_numbers(ARTICLE, claim_paper, {"D01": CONCEPT}, {"P2/fig3": "P2", "P1/fig1": "P1"})
    assert refs == {"P1": 1, "P2": 2}
    left = source_map(ARTICLE, claim_paper, {"D01": CONCEPT}, refs, {n.node_id: n for ns in NODES.values() for n in ns})
    assert left[0] == {"kind": "concept", "label": "KV cache", "refs": [1], "detail": "explained from Introduction"}
    assert [l["label"] for l in left[1:]] == ["Opening", "What the studies found"] and left[2]["refs"] == [1, 2]


RECEIPT = {"date": "5 Dec 2026", "models": {"write": "m"}, "cost_usd": 0.01, "input_tokens": 1, "output_tokens": 1,
           "calls": 1, "claims": {"extracted": 3, "failed_quote_check": 0, "unsupported": 0, "partial": 0, "kept": 3},
           "sentences": {"checked": 6, "first_pass_pct": "100%", "fixed": 0, "deleted": 0, "cut": 0, "final_pct": "100%"}}


def test_render_concepts_figures_tables_references_and_map():
    html = render_page(ARTICLE, list(KEPT.values()), list(PAPERS.values()), NODES, [], [], {}, RECEIPT, [],
                       "KV sharing", [SubQuestion(question_id="Q1", text="Faster?")],
                       concepts=[CONCEPT], figures=figures())
    assert 'id="concept-D01"' in html and "memory that stores keys and values of past tokens" in html
    assert '<img src="https://arxiv.org/html/x/fig1.png"' in html and "CC BY 4.0" in html
    assert "fig3.png" not in html and "Figure not reproduced here" in html  # P2: licence does not allow reuse
    assert '<div class="keynum">' in html and "not reported" in html and "Speed and quality" in html
    assert 'id="ref-1"' in html and "J. Ainslie, J. Lee-Thorp, M. de Jong et al. (2023)" in html
    assert 'href="https://arxiv.org/abs/1911.02150"' in html
    assert 'class="smap"' in html and 'data-refs="1,2"' in html
    assert re.search(r'data-c="C002,C003"[^>]*>2</span>', html) or re.search(r'data-c="C003"[^>]*>2</span>', html)


def test_trace_page_checks_concepts_figures_and_references():
    claims = list(KEPT.values())
    ok = trace_page(ARTICLE, claims, NODES, concepts=[CONCEPT], figures=figures(), papers=PAPERS)
    assert ok["problems"] == [] and ok["traced"] == ok["items"]
    broken = CONCEPT.model_copy(update={"evidence": [Evidence(node_id="P1/intro/p1", quote="not in the text at all")]})
    bad = trace_page(ARTICLE, claims, NODES, concepts=[broken], figures=figures()[:1], papers={"P1": PAPERS["P1"]})
    where = {p["where"] for p in bad["problems"]}
    assert "B1 concept D01" in where and "references" in where and any("figure" in w for w in where)
