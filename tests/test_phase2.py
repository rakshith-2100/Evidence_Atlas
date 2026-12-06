import json
import re

import pytest

from app.compare import ProposedGroup, clean_groups
from app.config import Settings
from app.llm import LLM
from app.render.page import evidence_link, render_page
from app.schemas import (Article, Claim, Evidence, Gap, GapsBlock, Node, Paper, ParagraphBlock, Sentence,
                         ShortAnswerBlock, SubQuestion)
from app.verify.claim_verifier import ClaimVerdict, _context, apply_verdict
from app.verify.sentence_verifier import check_and_fix
from app.write import article_problems, checked_article_model, replace_units, units


def claim(cid, pid="P1", status="kept", verdict: str | None = "supported", text="Sleep improved tapping by 21%"):
    return Claim(claim_id=cid, question_id="Q1", paper_id=pid, claim=text, status=status, verdict=verdict,
                 rejection_reason="x" if status == "rejected" else "",
                 evidence=[Evidence(node_id=f"{pid}/s1/p1", quote="improved by 21% after sleep", quote_checked=True)])


KEPT = {"C001": claim("C001"), "C002": claim("C002", pid="P2", text="Wake group showed no gain")}


def test_apply_verdict_maps_status():
    pending = claim("C001", status="pending", verdict=None)
    assert apply_verdict(pending, ClaimVerdict(verdict="supported")).status == "kept"
    part = apply_verdict(pending, ClaimVerdict(verdict="partial", note="only adults", field_issues=["n is 24"]))
    assert part.status == "kept" and part.verdict == "partial" and "verifier field issue: n is 24" in part.check_notes
    bad = apply_verdict(pending, ClaimVerdict(verdict="unsupported", note="says the opposite"))
    assert bad.status == "rejected" and bad.rejection_reason == "verifier: says the opposite"


def test_verifier_context_includes_neighbours():
    nodes = {n.node_id: n for n in [
        Node(node_id="P1/s1/p1", paper_id="P1", type="paragraph", text="First.", next="P1/s1/p2"),
        Node(node_id="P1/s1/p2", paper_id="P1", type="paragraph", text="Second.", prev="P1/s1/p1", next="P1/s1/p3"),
        Node(node_id="P1/s1/p3", paper_id="P1", type="paragraph", text="Third.", prev="P1/s1/p2"),
    ]}
    ctx = _context("P1/s1/p2", nodes)
    assert ctx.index("First.") < ctx.index("Second.") < ctx.index("Third.") and "EVIDENCE BLOCK" in ctx


def test_clean_groups_drops_unknown_ids_and_duplicates():
    proposed = [ProposedGroup(claim_ids=["C001", "C002"], label="conflict", differences=["task", " "]),
                ProposedGroup(claim_ids=["C002", "C001"], label="conflict"),
                ProposedGroup(claim_ids=["C001", "C999"], label="agree")]
    groups = clean_groups(proposed, {"C001", "C002"}, "Q1", start=1)
    assert len(groups) == 1 and groups[0].group_id == "K01" and groups[0].differences == ["task"]


ARTICLE = Article(title="Does sleep help?", summary=[Sentence(text="Sleep helped.", kind="evidence", claim_ids=["C001"])],
                  blocks=[ParagraphBlock(sentences=[Sentence(text="Imagine a pianist.", kind="transition")]),
                          ShortAnswerBlock(text="Probably, in adults.", claim_ids=["C001"]),
                          ParagraphBlock(sentences=[
                              Sentence(text="Tapping improved by 21%.", kind="evidence", claim_ids=["C001"]),
                              Sentence(text="An invented 40% gain.", kind="evidence", claim_ids=["C001"]),
                              Sentence(text="So it may matter.", kind="interpretation", claim_ids=["C001", "C002"])]),
                          GapsBlock(gap_ids=["G01"])])


def test_units_and_replace():
    refs = [u.ref for u in units(ARTICLE)]
    assert refs == ["S1", "B0.1", "B1", "B2.1", "B2.2", "B2.3"]
    out = replace_units(ARTICLE, {"B2.2": None, "B0.1": None,
                                  "B2.1": Sentence(text="New.", kind="evidence", claim_ids=["C002"])})
    assert [u.text for u in units(out)] == ["Sleep helped.", "Probably, in adults.", "New.", "So it may matter."]
    assert out.blocks[0].type == "short_answer"  # the emptied hook paragraph is dropped


def test_article_code_checks():
    assert article_problems(ARTICLE, KEPT, {"G01"}) == []
    bad = ARTICLE.model_copy(update={"summary": [Sentence(text="See C001 here.", kind="evidence", claim_ids=["C777"])]})
    problems = " | ".join(article_problems(bad, KEPT, set()))
    assert "C777" in problems and "ID is written" in problems and "unknown gap IDs" in problems
    with pytest.raises(ValueError):
        checked_article_model(KEPT, set()).model_validate(bad.model_dump())


class FakeClient:
    """Verifier flags sentences containing 'invented'; the writer rewrites them."""

    def __init__(self, rewrite_fixes=True):
        self.rewrite_fixes = rewrite_fixes
        self.calls = []

    def converse(self, **kw):
        system, prompt = kw["system"][0]["text"], kw["messages"][-1]["content"][0]["text"]
        self.calls.append(system[:40])
        if system.startswith("You check sentences"):
            verdicts = []
            for ref, text in re.findall(r"ref (\S+) \|[^\n]*\n[^\n]*\nSENTENCE: ([^\n]*)", kw["messages"][0]["content"][0]["text"]):
                bad = "invented" in text.lower()
                verdicts.append({"ref": ref, "verdict": "unsupported" if bad else "supported",
                                 "problem": "40% is not in the claim" if bad else ""})
            body = {"verdicts": verdicts}
        elif system.startswith("You fix sentences"):
            refs = re.findall(r"ref (\S+) \(", prompt)
            text = "Tapping improved after sleep." if self.rewrite_fixes else "Still an invented number."
            body = {"fixes": [{"ref": r, "action": "replace", "text": text, "kind": "evidence",
                               "claim_ids": ["C001"]} for r in refs]}
        else:
            raise AssertionError(system[:80])
        return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}}


def test_check_and_fix_rewrites_then_cuts(tmp_path):
    llm = LLM(Settings(), client=FakeClient(), usage_log=tmp_path / "u.jsonl")
    final, history, cut = check_and_fix(llm, ARTICLE, KEPT, log=lambda *_: None)
    assert not cut and "Tapping improved after sleep." in [u.text for u in units(final)]
    assert sum(c.round == 0 and c.verdict == "unsupported" for c in history) == 1

    llm = LLM(Settings(), client=FakeClient(rewrite_fixes=False), usage_log=tmp_path / "u.jsonl")
    final, history, cut = check_and_fix(llm, ARTICLE, KEPT, log=lambda *_: None)
    assert len(cut) == 1 and cut[0].text == "An invented 40% gain."
    assert all("invented" not in u.text for u in units(final))
    assert sum(c.round > 0 for c in history) == 2  # two rewrite rounds, then cut


def test_transition_quantities():
    from app.write import transition_has_facts
    assert not transition_has_facts("How do Llama 2 and GPT-4 compare?")
    for s in ["The 2023 paper tested it.", "It scored 60.1 overall.", "A 21% gain.", "It has 47 billion weights.",
              "a 7-billion-parameter model", "about 6x faster"]:
        assert transition_has_facts(s), s


def test_transition_with_quantity_is_flagged_per_sentence(tmp_path):
    art = Article(title="t", summary=[], blocks=[
        ShortAnswerBlock(text="Yes.", claim_ids=["C001"]),
        ParagraphBlock(sentences=[Sentence(text="The 2023 paper tested it.", kind="transition")])])
    assert article_problems(art, KEPT, set()) == ["needs a summary of 3-5 sentences"]  # not a hard failure
    llm = LLM(Settings(), client=FakeClient(), usage_log=tmp_path / "u.jsonl")
    _, history, cut = check_and_fix(llm, art, KEPT, max_rounds=0, log=lambda *_: None)
    assert [c.verdict for c in history if c.ref == "B1.1"] == ["unsupported"] and len(cut) == 1


def test_compare_reuses_questions_whose_claims_did_not_change(tmp_path):
    from app.compare import compare_all, compare_basis
    from app.schemas import ClaimGroup

    class Compare:
        calls = 0

        def converse(self, **kw):
            Compare.calls += 1
            body = {"groups": [], "gaps": ["fresh gap"]}
            return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}}

    llm = LLM(Settings(), client=Compare(), usage_log=tmp_path / "u.jsonl")
    q1, q2 = SubQuestion(question_id="Q1", text="a?"), SubQuestion(question_id="Q2", text="b?")
    old = [claim("C001"), claim("C002", pid="P2"), claim("C003").model_copy(update={"question_id": "Q2"})]
    prev_groups = [ClaimGroup(group_id="K01", question_id="Q1", claim_ids=["C001", "C002"], label="agree")]
    prev_gaps = [Gap(gap_id="G01", question_id="Q1", description="old gap", status="possibly_covered"),
                 Gap(gap_id="G02", question_id="Q2", description="old Q2 gap")]
    new = old + [claim("C004").model_copy(update={"question_id": "Q2"})]  # only Q2 gets a new claim
    groups, gaps = compare_all(llm, [q1, q2], new, {}, {}, log=lambda *_: None,
                               previous=(prev_groups, prev_gaps, compare_basis(old)))
    assert Compare.calls == 1  # Q2 only
    assert [g.group_id for g in groups] == ["K01"]
    assert [(g.gap_id, g.description, g.status) for g in gaps] == [
        ("G01", "old gap", "possibly_covered"), ("G02", "fresh gap", "open")]


def test_gap_check_marks_possibly_covered(tmp_path):
    from app.compare import check_gaps, paper_outline

    class GapClient:
        def converse(self, **kw):
            body = {"verdicts": [{"gap_id": "G01", "status": "possibly_covered", "where": "P1 section: Bias"},
                                 {"gap_id": "G02", "status": "open"}]}
            return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}}

    nodes = [Node(node_id="P1/s5", paper_id="P1", type="section", text="Bias", path="Bias"),
             Node(node_id="P1/table1", paper_id="P1", type="table", text="Table 1",
                  table={"caption": "Table 1: BBQ", "headers": ["Model", "Acc"], "rows": [["Llama 2 7B", "1"]]})]
    outline = paper_outline(Paper(paper_id="P1", title="T"), nodes)
    assert "section: Bias" in outline and "Llama 2 7B" in outline
    gaps = [Gap(gap_id="G01", question_id="Q1", description="No study in this set tests bias."),
            Gap(gap_id="G02", question_id="Q1", description="No study in this set tests children.")]
    llm = LLM(Settings(), client=GapClient(), usage_log=tmp_path / "u.jsonl")
    out = check_gaps(llm, gaps, {"P1": Paper(paper_id="P1", title="T")}, {"P1": nodes}, log=lambda *_: None)
    assert [g.status for g in out] == ["possibly_covered", "open"] and "Bias" in out[0].note


def test_unknown_claim_in_sentence_is_never_supported(tmp_path):
    art = Article(title="t", summary=[Sentence(text="Fine.", kind="evidence", claim_ids=["C404"])],
                  blocks=[ShortAnswerBlock(text="Yes.", claim_ids=["C001"])])
    llm = LLM(Settings(), client=FakeClient(rewrite_fixes=False), usage_log=tmp_path / "u.jsonl")
    _, history, _ = check_and_fix(llm, art, KEPT, max_rounds=0, log=lambda *_: None)
    assert [c.verdict for c in history if c.ref == "S1"] == ["unsupported"]


def test_render_page_escapes_and_links():
    paper = Paper(paper_id="P1", title="Sleep study: a trial", arxiv_id="2401.00001", year=2024,
                  publication_status="preprint")
    paper2 = Paper(paper_id="P2", title="Wake <b>study</b>", url="https://example.org/p2")
    link = evidence_link(paper, "improved by 21% after sleep in adults", "text")
    assert link.startswith("https://arxiv.org/html/2401.00001#:~:text=improved%20by")
    html = render_page(ARTICLE, list(KEPT.values()) + [claim("C003", status="rejected", verdict="unsupported")],
                       [paper, paper2], {}, [], [Gap(gap_id="G01", question_id="Q1", description="No study in this set tested children.")],
                       {}, {"date": "1 Jan 2027", "models": {"write": "m"}, "cost_usd": 0.01, "input_tokens": 1,
                            "output_tokens": 1, "calls": 1,
                            "claims": {"extracted": 3, "failed_quote_check": 0, "unsupported": 1, "partial": 0, "kept": 2},
                            "sentences": {"checked": 6, "first_pass_pct": "83%", "fixed": 1, "deleted": 0, "cut": 0,
                                          "final_pct": "100%"}},
                       [], "Sleep and motor skills", [SubQuestion(question_id="Q1", text="Does sleep help?")])
    assert "Wake &lt;b&gt;study&lt;/b&gt;" in html and "<b>study</b>" not in html
    assert "No study in this set tested children." in html and 'data-c="C001"' in html
    assert "not professional advice" in html
