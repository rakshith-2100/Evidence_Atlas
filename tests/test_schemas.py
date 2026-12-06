import pytest
from pydantic import ValidationError

from app.schemas import Article, Claim, Evidence, Node


def make_claim(**over):
    data = {
        "claim_id": "C1",
        "question_id": "Q1",
        "paper_id": "P07",
        "claim": "Sleep improved tapping speed",
        "evidence": [{"node_id": "P07/results/p20", "quote": "tapping speed improved"}],
    }
    data.update(over)
    return Claim.model_validate(data)


def test_valid_claim():
    c = make_claim()
    assert c.status == "pending"
    assert c.evidence[0].quote_checked is False


def test_claim_needs_evidence():
    with pytest.raises(ValidationError):
        make_claim(evidence=[])


def test_evidence_must_come_from_claims_paper():
    with pytest.raises(ValidationError, match="not from paper"):
        make_claim(evidence=[{"node_id": "P08/results/p1", "quote": "x"}])


def test_rejected_claim_needs_reason():
    with pytest.raises(ValidationError):
        make_claim(status="rejected")
    assert make_claim(status="rejected", rejection_reason="quote not found").status == "rejected"


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        make_claim(confidence=0.9)


def test_table_cell_only_for_tables():
    with pytest.raises(ValidationError):
        Evidence(node_id="P1/t2", quote="0.42", table_cell={"row": 1, "col": 2})
    Evidence(node_id="P1/t2", quote="0.42", evidence_type="table", table_cell={"row": 1, "col": 2})


def test_node_id_prefix_and_table_data():
    with pytest.raises(ValidationError):
        Node(node_id="X/p1", paper_id="P1", type="paragraph")
    with pytest.raises(ValidationError):
        Node(node_id="P1/table2", paper_id="P1", type="table")


def test_article_sentences_and_claim_refs():
    article = Article.model_validate({
        "title": "Does sleep help?",
        "blocks": [
            {"type": "short_answer", "text": "Possibly.", "claim_ids": ["C1"]},
            {"type": "paragraph", "sentences": [
                {"text": "One study found gains.", "kind": "evidence", "claim_ids": ["C1"]},
                {"text": "Here is why that matters.", "kind": "transition"},
            ]},
            {"type": "debate", "left": "C1", "right": "C9"},
        ],
    })
    assert article.cited_claim_ids() == {"C1", "C9"}
    assert article.unknown_claim_ids({"C1"}) == {"C9"}


def test_evidence_sentence_must_cite():
    with pytest.raises(ValidationError):
        Article.model_validate({
            "title": "t",
            "blocks": [{"type": "paragraph", "sentences": [{"text": "Fact.", "kind": "evidence"}]}],
        })
