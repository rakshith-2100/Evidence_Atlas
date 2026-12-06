"""Phase 7: chat with the article (routing shortcuts, answers, checking only what changed, adding answers)."""
import json
import re

from app.chat import add_answer, answer_question, check_changed, route, search_passages
from app.config import Settings
from app.llm import LLM
from app.schemas import Article, GapsBlock, HeadingBlock, ParagraphBlock, Sentence
from app.verify.sentence_verifier import SentenceCheck
from app.write import units
from tests.test_phase6 import ARTICLE, KEPT, NODES


def reply(body):
    return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}}


class FakeChat:
    """The answerer cites claims; the verifier rejects any sentence containing 'invented'."""

    def __init__(self, answer=None):
        self.answer = answer
        self.checked: list[str] = []

    def converse(self, **kw):
        system, prompt = kw["system"][0]["text"], kw["messages"][0]["content"][0]["text"]
        if system.startswith("You answer a reader's question"):
            return reply(self.answer)
        if system.startswith("You check sentences"):
            found = re.findall(r"ref (\S+) \|[^\n]*\n[^\n]*\nSENTENCE: ([^\n]*)", prompt)
            self.checked += [t for _, t in found]
            return reply({"verdicts": [{"ref": r, "verdict": "unsupported" if "invented" in t else "supported",
                                        "problem": "not in the claim" if "invented" in t else ""} for r, t in found]})
        raise AssertionError(system[:80])


def llm_for(client, tmp_path):
    return LLM(Settings(), client=client, usage_log=tmp_path / "u.jsonl")


def test_route_shortcuts_need_no_model(tmp_path):
    llm = llm_for(FakeChat(), tmp_path)  # any model call would raise
    assert route(llm, "yes please", [], offer="KV cache size").model_dump() == {
        "kind": "deep_dive", "instruction": "KV cache size", "reply": ""}
    assert route(llm, "undo", [], offer=None).kind == "undo"
    assert route(llm, "add that to the page", [], offer=None).kind == "add_answer"


def test_answer_cuts_unsupported_sentences(tmp_path):
    client = FakeChat({"covered": "yes", "sentences": [
        {"text": "GQA decodes faster than multi-head attention.", "kind": "evidence", "claim_ids": ["C001"]},
        {"text": "It is an invented 9x faster.", "kind": "evidence", "claim_ids": ["C001"]}]})
    ans, checks = answer_question(llm_for(client, tmp_path), "Is GQA faster?", list(KEPT.values()), [], "readers", [])
    assert [s.text for s in ans.sentences] == ["GQA decodes faster than multi-head attention."]
    assert ans.covered == "yes" and len(checks) == 2


def test_answer_with_nothing_supported_is_not_covered(tmp_path):
    client = FakeChat({"covered": "yes", "sentences": [
        {"text": "An invented result.", "kind": "evidence", "claim_ids": ["C002"]}]})
    ans, _ = answer_question(llm_for(client, tmp_path), "q", list(KEPT.values()), [], "readers", [])
    assert ans.covered == "no" and ans.sentences == []


def test_search_passages_finds_the_relevant_paragraph():
    hits = search_passages("how much memory traffic does it cut", NODES, k=2)
    assert hits[0].node_id == "P2/s1/p1"


def test_check_changed_rechecks_only_new_units(tmp_path):
    client = FakeChat()
    llm = llm_for(client, tmp_path)
    previous = [SentenceCheck(round=99, ref=u.ref, kind=u.kind, text=u.text, claim_ids=u.claim_ids,
                              verdict="supported") for u in units(ARTICLE)]
    edited = ARTICLE.model_copy(update={"blocks": [*ARTICLE.blocks, ParagraphBlock(sentences=[
        Sentence(text="MQA also keeps accuracy close.", kind="evidence", claim_ids=["C002"])])]})
    final, history, cut, final_checks = check_changed(llm, edited, KEPT, previous, log=lambda *_: None)
    assert client.checked == ["MQA also keeps accuracy close."]  # nothing else was sent to the verifier
    assert not cut and len(final_checks) == len(units(final)) and all(c.verdict == "supported" for c in final_checks)


def test_add_answer_goes_before_the_gaps_section():
    art = Article(title="t", blocks=[
        ParagraphBlock(sentences=[Sentence(text="Hook.", kind="transition")]),
        HeadingBlock(text="Findings"), ParagraphBlock(sentences=[Sentence(text="x", kind="evidence", claim_ids=["C001"])]),
        HeadingBlock(text="What nobody found"), GapsBlock(gap_ids=["G01"])])
    out = add_answer(art, "why is GQA faster?", [Sentence(text="It shares heads.", kind="evidence", claim_ids=["C001"])])
    assert [b.type for b in out.blocks] == ["paragraph", "heading", "paragraph", "heading", "paragraph", "heading", "gaps"]
    assert out.blocks[3].text == "Why is GQA faster?"
