"""Phase 5: evidence balance, gap map, traceability, full page."""
import json
import re

from app.config import Settings
from app.evidence import Proposal, build_evidence, clean_proposal
from app.llm import LLM
from app.render.page import render_page
from app.schemas import (Article, Balance, Claim, DebateBlock, Evidence, EvidenceView, Gap, GapMap, GapsBlock, MapCell,
                         Node, Paper, ParagraphBlock, Removed, Sentence, ShortAnswerBlock, Stance, SubQuestion)
from app.traceability import trace_page
from scripts.phase5 import choose_reader

Q = SubQuestion(question_id="Q1", text="Does sleep improve motor skills?")
PAPERS = {"P1": Paper(paper_id="P1", title="Sleep study: a trial", year=2024, abstract="We ran a trial."),
          "P2": Paper(paper_id="P2", title="Wake study", publication_status="preprint", study_type="cohort study",
                      abstract="A cohort.")}
NODES = {"P1": [Node(node_id="P1/s1/p1", paper_id="P1", type="paragraph", text="Tapping improved by 21% after sleep.")],
         "P2": [Node(node_id="P2/s1/p1", paper_id="P2", type="paragraph", text="The wake group showed no gain at all.")]}


def claim(cid, pid, text, quote, status="kept"):
    return Claim(claim_id=cid, question_id="Q1", paper_id=pid, claim=text, status=status, verdict="supported",
                 dataset_or_population="young adults", rejection_reason="x" if status == "rejected" else "",
                 evidence=[Evidence(node_id=f"{pid}/s1/p1", quote=quote, quote_checked=True)])


C1 = claim("C001", "P1", "Sleep improved tapping by 21%", "improved by 21% after sleep")
C2 = claim("C002", "P2", "Wake group showed no gain", "showed no gain")
CLAIMS = [C1, C2]


def test_clean_proposal_keeps_only_own_kept_claims():
    p = Proposal.model_validate({
        "position": "Sleep  improves motor skills",
        "stances": [{"paper_id": "P1", "stance": "supports", "claim_ids": ["C001", "C002", "C999"], "reason": "gain"},
                    {"paper_id": "P1", "stance": "against", "claim_ids": ["C001"]},   # duplicate paper
                    {"paper_id": "P2", "stance": "against", "claim_ids": ["C001"]}],  # cites another paper's claim
        "gap_map": {"row_label": "population", "col_label": "task",
                    "rows": ["young adults", "older adults", "young adults", "Llama 2 70B"],
                    "cols": ["typing"], "cells": [{"row": "young adults", "col": "typing", "claim_ids": ["C001", "C002"]},
                                                  {"row": "older adults", "col": "typing", "claim_ids": ["C001"]},
                                                  {"row": "children", "col": "typing", "claim_ids": ["C002"]}]}})
    gaps = [Gap(gap_id="G01", question_id="Q1", description="No study in this set tested older adults.")]
    balance, gap_map = clean_proposal(p, Q, CLAIMS, gaps)
    assert balance.position == "Sleep improves motor skills"
    assert [(s.paper_id, s.stance, s.claim_ids) for s in balance.stances] == [("P1", "supports", ["C001"])]
    # "older adults" is empty but named by a gap; "Llama 2 70B" is empty and named nowhere, so it goes.
    assert gap_map.rows == ["young adults", "older adults"]
    assert [(c.row, c.claim_ids) for c in gap_map.cells] == [("young adults", ["C001", "C002"])]  # one cell per claim
    _, no_map = clean_proposal(p, Q, CLAIMS)  # without the gap only one row is left: no map
    assert no_map is None


def test_no_position_means_no_balance():
    balance, gap_map = clean_proposal(Proposal(position=" ", stances=[]), Q, CLAIMS)
    assert balance is None and gap_map is None


class FakeClient:
    """Proposes a balance and map; the verifier rejects the P2 stance; study types from abstracts."""

    def converse(self, **kw):
        system, prompt = kw["system"][0]["text"], kw["messages"][-1]["content"][0]["text"]
        if system.startswith("You prepare two reader aids"):
            body = {"position": "Sleep improves motor skills",
                    "stances": [{"paper_id": "P1", "stance": "supports", "claim_ids": ["C001"], "reason": "a gain after sleep"},
                                {"paper_id": "P2", "stance": "against", "claim_ids": ["C002"], "reason": "no gain"}],
                    "gap_map": {"row_label": "population", "col_label": "task", "rows": ["young adults", "older adults"],
                                "cols": ["tapping"], "cells": [{"row": "young adults", "col": "tapping", "claim_ids": ["C001", "C002"]}]}}
        elif system.startswith("You check sentences"):
            verdicts = []
            for ref, text in re.findall(r"ref (\S+) \|[^\n]*\n[^\n]*\nSENTENCE: ([^\n]*)", prompt):
                bad = ref == "stance:Q1:P2"
                verdicts.append({"ref": ref, "verdict": "unsupported" if bad else "supported",
                                 "problem": "a wake group is not evidence against" if bad else ""})
            body = {"verdicts": verdicts}
        elif system.startswith("You label what kind"):
            body = {"study_type": "Randomised trial."}
        else:
            raise AssertionError(system[:60])
        return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}}


def test_build_evidence_removes_unsupported_judgements(tmp_path):
    llm = LLM(Settings(), client=FakeClient(), usage_log=tmp_path / "u.jsonl")
    gaps = [Gap(gap_id="G01", question_id="Q1", description="No study in this set tested older adults.")]
    view = build_evidence(llm, [Q], CLAIMS, PAPERS, gaps, log=lambda *_: None)
    assert [s.paper_id for s in view.balances[0].stances] == ["P1"]
    assert [r.what for r in view.removed] == ["stance"] and "wake group" in view.removed[0].problem
    assert view.maps[0].cells[0].claim_ids == ["C001", "C002"]
    assert view.study_types == {"P1": "randomised trial (from the abstract)", "P2": "cohort study"}


def test_rejected_placements_never_become_no_study_found():
    from app.evidence import apply_checks
    from app.verify.sentence_verifier import SentenceCheck
    m = GapMap(question_id="Q1", row_label="population", col_label="task", rows=["young", "old"], cols=["tapping"],
               cells=[MapCell(row="young", col="tapping", claim_ids=["C001", "C002", "C003"]),
                      MapCell(row="old", col="tapping", claim_ids=["C004"])])

    def check(*bad):
        return [SentenceCheck(round=0, ref=f"cell:Q1:{c}", kind="evidence", text="t", claim_ids=[c],
                              verdict="unsupported" if c in bad else "supported") for c in ("C001", "C002", "C003", "C004")]

    units_by_ref = {f"cell:Q1:{c}": type("U", (), {"text": c})() for c in ("C001", "C002", "C003", "C004")}
    _, maps, removed = apply_checks([], [m], check("C004"), units_by_ref)  # 1 of 4 lost: map kept
    old = next(c for c in maps[0].cells if c.row == "old")
    assert old.claim_ids == [] and old.unplaced == 1
    html_cells = __import__("app.render.page", fromlist=["map_views"]).map_views(
        EvidenceView(maps=maps), {f"C00{i}": {"paper_id": "P1", "paper": "S", "year": None} for i in range(1, 5)}, [Q])
    assert html_cells[0]["empty"] == 0  # the lost cell is "finding not placed", not "no study found"
    _, maps, removed = apply_checks([], [m], check("C001", "C004"), units_by_ref)  # 2 of 4 lost: map dropped
    assert maps == [] and removed[-1].what == "gap map"


ARTICLE = Article(title="Does sleep help?",
                  summary=[Sentence(text="Sleep helped.", kind="evidence", claim_ids=["C001"])],
                  blocks=[ParagraphBlock(sentences=[Sentence(text="Imagine a pianist.", kind="transition")]),
                          ShortAnswerBlock(text="Possibly.", claim_ids=["C001", "C002"]),
                          DebateBlock(left="C001", right="C002", differences=["timing"]),
                          GapsBlock(gap_ids=["G01"])])
VIEW = EvidenceView(
    balances=[Balance(question_id="Q1", position="Sleep improves motor skills",
                      stances=[Stance(question_id="Q1", paper_id="P1", stance="supports", claim_ids=["C001"], reason="gain")])],
    maps=[GapMap(question_id="Q1", row_label="population", col_label="task", rows=["young adults", "older adults"],
                 cols=["tapping"], cells=[MapCell(row="young adults", col="tapping", claim_ids=["C001"])])],
    study_types={"P1": "randomised trial (from the abstract)"},
    removed=[Removed(what="stance", text="P2 goes against it", problem="not supported")])


def test_trace_page_all_traced():
    t = trace_page(ARTICLE, CLAIMS, NODES, VIEW)
    assert t["problems"] == [] and t["transitions"] == 1
    assert t["traced"] == t["items"] == 2 + 1 + 1 + 1  # 2 sentences, debate, stance, map cell


def test_trace_page_finds_broken_paths():
    bad_quote = claim("C002", "P2", "Wake group showed no gain", "showed a large gain")
    rejected = claim("C003", "P1", "Something", "improved by 21%", status="rejected")
    art = ARTICLE.model_copy(update={"summary": [Sentence(text="Odd.", kind="evidence", claim_ids=["C003"])]})
    t = trace_page(art, [C1, bad_quote, rejected], NODES, VIEW)
    problems = {p["where"]: p["problem"] for p in t["problems"]}
    assert "not kept" in problems["S1"]
    assert "quote not found" in problems["B1"] and "quote not found" in problems["B2 debate"]


def _render(evidence=VIEW, trace=None):
    gaps = [Gap(gap_id="G01", question_id="Q1", description="No study in this set tested older adults.")]
    receipt = {"date": "1 Jan 2027", "models": {"write": "m"}, "cost_usd": 0.01, "input_tokens": 1, "output_tokens": 1,
               "calls": 1, "claims": {"extracted": 2, "failed_quote_check": 0, "unsupported": 0, "partial": 0, "kept": 2},
               "sentences": {"checked": 2, "first_pass_pct": "100%", "fixed": 0, "deleted": 0, "cut": 0, "final_pct": "100%"}}
    return render_page(ARTICLE, CLAIMS, list(PAPERS.values()), NODES, [], gaps, {}, receipt, [], "Sleep", [Q],
                       evidence=evidence, trace=trace)


def test_full_page_has_balance_map_badges_and_trace():
    html = _render(trace=trace_page(ARTICLE, CLAIMS, NODES, VIEW))
    assert "<h2>Evidence balance</h2>" in html and 'class="dot supports" data-c="C001"' in html
    # The story comes first; the balance follows it, at the bottom with the other details.
    assert html.index('id="vstory"') < html.index("<h2>Evidence balance</h2>")
    assert 'class="dot map" data-c="C001"' in html and html.count('<td class="empty">no study found</td>') == 1
    assert "randomised trial (from the abstract)" in html and "cohort study" in html
    assert "Judgement removed (stance)" in html and "every one of the 5 clickable items" in html
    # The map sits in the story at the gaps block, before the gap list.
    assert html.index("Gap map: population") < html.index("No study in this set tested older adults.")


def test_every_clickable_item_on_the_page_leads_to_a_quote():
    """The page itself, not just the records: every data-c on the page names claims with a quote."""
    html = _render()
    data = json.loads(re.search(r'<script id="claims-data" type="application/json">(.*?)</script>', html, re.S).group(1))
    refs = re.findall(r'<span class="(s (?:evidence|interpretation)|dot [a-z]+|chip[^"]*)" data-c="([^"]*)"', html)
    assert len(refs) >= 6
    for cls, ids in refs:
        assert ids, f"{cls} cites nothing"
        for cid in ids.split(","):
            assert data[cid]["evidence"] and all(e["quote"] for e in data[cid]["evidence"]), cid


def test_phase2_page_unchanged_without_evidence():
    html = _render(evidence=None)
    assert "EVIDENCE BALANCE" not in html and "Gap map" not in html and "<th>Study type</th>" not in html


def test_uncited_sentences_are_dropped_not_fatal():
    from app.write import checked_article_model
    dropped: list[dict] = []
    raw = {"title": "t", "summary": [{"text": "Sleep helped.", "kind": "evidence", "claim_ids": ["C001"]},
                                     {"text": "Nobody tested it.", "kind": "interpretation", "claim_ids": []}],
           "blocks": [{"type": "short_answer", "text": "Possibly.", "claim_ids": ["C001"]},
                      {"type": "heading", "text": "What would change this answer?"},
                      {"type": "paragraph", "sentences": [{"text": "A new trial.", "kind": "interpretation", "claim_ids": []}]}]}
    art = checked_article_model({"C001": C1}, set(), dropped).model_validate(raw)
    assert [s.text for s in art.summary] == ["Sleep helped."]
    assert [b.type for b in art.blocks] == ["short_answer"]  # empty paragraph and its orphan heading removed
    assert [d["text"] for d in dropped] == ["Nobody tested it.", "A new trial."]
    checked_article_model({"C001": C1}, set(), dropped).model_validate({**raw, "summary": raw["summary"][:1], "blocks": raw["blocks"][:1]})
    assert dropped == []  # each validation (attempt) starts afresh


def test_fill_round_adds_the_best_new_paper_per_gap_and_reads_it(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import scripts.phase5 as p5
    from app.corpus import Topic
    from app.schemas import Paper, SubQuestion
    from app.search import Candidate
    from app.store import RunStore

    def cand(key, arxiv, cites, qid="Q1"):
        return Candidate(key=key, title=key, arxiv_id=arxiv, citations=cites, screen_label="keep",
                         screen_reason=f"scout {qid}: r", question_ids=[qid])

    found = [cand("minor", "2", 10), cand("major", "3", 900),  # same gap: the most cited wins
             cand("have", "1", 5000),                         # already in the set: skipped
             cand("other-gap", "4", 50, qid="Q2")]
    monkeypatch.setattr(p5, "scout_all", lambda *a, **k: (found, []))
    parsed = []

    def fake_parse(raw, ref, label, reason, meta=None):
        parsed.append(ref.id)
        return Paper(paper_id=ref.paper_id, title=ref.id, arxiv_id=ref.id, parse_quality="good"), [], {}

    monkeypatch.setattr(p5, "parse_ref", fake_parse)
    monkeypatch.setattr(p5, "save_topic", lambda t: None)
    monkeypatch.setattr(p5, "read_all", lambda llm, papers, nodes, qs, workers, first_id, cache_dir: (
        [claim(f"C{first_id + i:03d}", p.paper_id, "x", "q", status="pending") for i, p in enumerate(papers)],
        {p.paper_id: {"read": "ok"} for p in papers}))
    monkeypatch.setattr(p5, "verify_claims", lambda llm, cs, pb, nodes: [c.model_copy(update={"status": "kept"}) for c in cs])

    store = RunStore(tmp_path / "run")
    store.save_models("claims", [claim("C001", "P01", "old", "q")])
    p1 = Paper(paper_id="P01", title="Known", arxiv_id="1", parse_quality="good")
    ctx = SimpleNamespace(settings=Settings(data_dir=tmp_path), name="t", store=store, coverage={},
                          topic=Topic(name="t", topic="T", sub_questions=[SubQuestion(question_id="Q1", text="?"),
                                                                          SubQuestion(question_id="Q2", text="?")]),
                          papers=[p1], paper_by_id={"P01": p1}, nodes={"P01": []},
                          claims=lambda: store.load_models("claims", Claim))
    gaps = [Gap(gap_id="G01", question_id="Q1", description="no study of X"),
            Gap(gap_id="G02", question_id="Q2", description="no study of Y")]
    added = p5.fill_round(ctx, None, gaps, log=lambda *_: None)
    assert parsed == ["3", "4"] and added == ["P02", "P03"]
    assert [c.claim_id for c in ctx.claims()] == ["C001", "C002", "C003"]  # IDs continue on
    assert [p.paper_id for p in ctx.topic.papers] == ["P02", "P03"] and set(ctx.coverage) == {"P02", "P03"}


def test_choose_reader_routing_rule():
    small = [Node(node_id="P1/a", paper_id="P1", type="paragraph", text="x", token_count=15_000)]
    long = [Node(node_id="P1/a", paper_id="P1", type="paragraph", text="x", token_count=30_000)]
    big = [Node(node_id="P1/a", paper_id="P1", type="paragraph", text="x", token_count=65_000)]
    assert choose_reader([PAPERS["P1"]], {"P1": small})[0] == "whole"
    assert choose_reader([PAPERS["P1"]], {"P1": long})[0] == "whole"  # 30k went to the agent before
    assert choose_reader([PAPERS["P1"]], {"P1": big})[0] == "agent"
    assert choose_reader([Paper(paper_id=f"P{i}", title="t") for i in range(12)], {})[0] == "whole"
    assert choose_reader([Paper(paper_id=f"P{i}", title="t") for i in range(13)], {})[0] == "agent"
