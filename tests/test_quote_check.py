from app.schemas import Evidence, Node, TableData
from app.text import normalize_for_match, split_sentences
from app.verify.quote_check import check_evidence, quote_in_text

TEXT = ("Participants (n = 48) showed a 21% improvement in tapping speed after sleep compared with "
        "wakefulness – a robust eﬀect. The bone regener- ation was “marked”.")


def test_tolerates_formatting_differences():
    assert quote_in_text("showed a 21% improvement in tapping speed after sleep compared with wakefulness", TEXT)
    assert quote_in_text("Participants (n=48) showed", TEXT)  # spacing
    assert quote_in_text("wakefulness - a robust effect", TEXT)  # dash + ligature
    assert quote_in_text("The bone regeneration was \"marked\"", TEXT)  # hyphenation + curly quotes
    assert quote_in_text("PARTICIPANTS (N = 48)", TEXT)  # case


def test_rejects_changed_words():
    assert not quote_in_text("showed a 25% improvement in tapping speed", TEXT)
    assert not quote_in_text("showed a large improvement in tapping speed", TEXT)
    assert not quote_in_text("sleep improved tapping speed", TEXT)


def test_ellipsis_parts_must_appear_in_order():
    assert quote_in_text("Participants (n = 48) showed ... compared with wakefulness", TEXT)
    assert not quote_in_text("compared with wakefulness ... Participants (n = 48)", TEXT)


NODES = {
    "P1/s1/p1": Node(node_id="P1/s1/p1", paper_id="P1", type="paragraph", text=TEXT),
    "P1/s1": Node(node_id="P1/s1", paper_id="P1", type="section", text="Results"),
    "P1/table1": Node(node_id="P1/table1", paper_id="P1", type="table", text="Table 1: Speed",
                      table=TableData(caption="Table 1: Speed", headers=["Group", "Taps"],
                                      rows=[["Sleep", "21.3"], ["Wake", "17.6"]])),
}


def ev(node_id, quote, **kw):
    return Evidence(node_id=node_id, quote=quote, **kw)


def test_check_evidence_paths():
    assert check_evidence(ev("P1/s1/p1", "a robust effect"), NODES).ok
    assert "does not exist" in check_evidence(ev("P1/s9/p1", "a robust effect"), NODES).reason
    assert "cannot be quoted" in check_evidence(ev("P1/s1", "Results here"), NODES).reason
    assert "too short" in check_evidence(ev("P1/s1/p1", "sleep"), NODES).reason
    assert not check_evidence(ev("P1/s1/p1", "a weak effect overall"), NODES).ok


def test_table_cell_check():
    cell = {"row": 0, "col": 1}
    assert check_evidence(ev("P1/table1", "21.3", evidence_type="table", table_cell=cell), NODES).ok
    bad = check_evidence(ev("P1/table1", "17.6", evidence_type="table", table_cell=cell), NODES)
    assert not bad.ok and "does not match" in bad.reason
    # a quote that merely contains the cell value is not a cell match
    assert not check_evidence(ev("P1/table1", "Sleep was 21.3 vs 17.6", evidence_type="table", table_cell=cell), NODES).ok
    assert not check_evidence(ev("P1/table1", "21.3", evidence_type="table", table_cell={"row": 5, "col": 0}), NODES).ok
    # table evidence without a cell: matches a row or header-value pair
    assert check_evidence(ev("P1/table1", "Wake 17.6", evidence_type="table"), NODES).ok
    assert check_evidence(ev("P1/table1", "Taps 21.3", evidence_type="table"), NODES).ok


def test_normalize_and_sentences():
    assert normalize_for_match("Well- known  result .") == normalize_for_match("well-known result.")
    assert split_sentences("Smith et al. found it. Fig. 2 shows 3.5 units. Done!") == [
        "Smith et al. found it.", "Fig. 2 shows 3.5 units.", "Done!"]
