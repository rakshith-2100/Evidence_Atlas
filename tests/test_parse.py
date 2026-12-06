from app.parse.arxiv_html import parse_arxiv_html
from app.parse.pmc_xml import parse_pmc_xml
from app.parse.raw import RawDoc, RawPara, RawSection, RawTable
from app.parse.tree import MAX_PARA_TOKENS, assess_quality, build_nodes
from app.text import estimate_tokens

ARXIV = """<html><body><article class="ltx_document">
<h1 class="ltx_title ltx_title_document">A Test Paper</h1>
<div class="ltx_abstract"><h6>Abstract</h6><p class="ltx_p">We test things carefully and at length.</p></div>
<section class="ltx_section" id="S1"><h2 class="ltx_title"><span class="ltx_tag ltx_tag_section">1 </span>Results</h2>
 <div class="ltx_para" id="S1.p1"><p class="ltx_p">Accuracy rose to
   <math alttext="92\\%" class="ltx_Math"><semantics><mn>92</mn><annotation>92\\%</annotation></semantics></math>
   as shown in <a class="ltx_ref" href="#S1.T1">Table 1</a> and prior work <cite>[<a class="ltx_ref" href="#bib.bib3">3</a>]</cite>.<span class="ltx_note ltx_role_footnote">A footnote that must not appear.</span>
   This paragraph is long enough to stand on its own without being merged with a neighbour at all.</p></div>
 <figure class="ltx_table" id="S1.T1"><figcaption class="ltx_caption"><span class="ltx_tag ltx_tag_table">Table 1: </span>Scores.</figcaption>
  <table class="ltx_tabular"><thead><tr><th>Model</th><th>Acc</th></tr></thead>
  <tbody><tr><td>Ours</td><td>92%</td></tr><tr><td>Base</td><td>80%</td></tr></tbody></table></figure>
 <section class="ltx_subsection" id="S1.SS1"><h3 class="ltx_title">Ablation</h3>
  <div class="ltx_para" id="S1.SS1.p1"><p class="ltx_p">Short one.</p></div>
  <div class="ltx_para" id="S1.SS1.p2"><p class="ltx_p">Another short one.</p></div>
 </section>
</section>
<section class="ltx_section" id="Sx1"><h2 class="ltx_title">Acknowledgements</h2><div class="ltx_para"><p>Thanks.</p></div></section>
<section class="ltx_bibliography" id="bib"><ul><li class="ltx_bibitem">Ref one.</li></ul></section>
</article></body></html>"""


def test_arxiv_html_parse_and_tree():
    doc = parse_arxiv_html(ARXIV)
    assert doc.title == "A Test Paper"
    assert [s.title for s in doc.sections] == ["Results"]  # acknowledgements and bibliography skipped
    assert doc.references == ["Ref one."]

    nodes = build_nodes(doc, "P01")
    by_id = {n.node_id: n for n in nodes}
    para = by_id["P01/s1/p1"]
    assert "92\\%" in para.text and "footnote" not in para.text
    assert para.links == ["P01/table1"]  # bibliography refs are not links
    table = by_id["P01/table1"]
    assert table.table.headers == ["Model", "Acc"]
    assert table.table.rows == [["Ours", "92%"], ["Base", "80%"]]
    assert table.table.caption == "Table 1: Scores."
    assert "P01/s1/p1" in table.links  # back-link
    # the two short paragraphs were merged into one
    assert by_id["P01/s1.1/p1"].text == "Short one.\n\nAnother short one."
    assert "P01/s1.1/p2" not in by_id
    assert by_id["P01/s1.1"].path == "Results > Ablation"
    # reading order skips section nodes
    assert by_id["P01/abstract"].next == "P01/s1/p1"
    assert by_id["P01/s1/p1"].next == "P01/table1"


PMC = b"""<?xml version="1.0"?><pmc-articleset><article><front><journal-meta><journal-title-group>
<journal-title>J Test</journal-title></journal-title-group></journal-meta><article-meta>
<article-id pub-id-type="pmcid">PMC123</article-id><article-id pub-id-type="doi">10.1/x</article-id>
<title-group><article-title>Sleep and <italic>motor</italic> skill</article-title></title-group>
<contrib-group><contrib contrib-type="author"><name><surname>Doe</surname><given-names>Ann</given-names></name></contrib></contrib-group>
<pub-date><year>2020</year></pub-date>
<permissions><license xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>
<abstract><p>Sleep helped.</p></abstract></article-meta></front>
<body><sec id="s1"><title>Results</title>
<p>Tapping improved after sleep (<xref ref-type="table" rid="T1">Table 1</xref>) [<xref ref-type="bibr" rid="R1">1</xref>], with <inline-formula><tex-math>p&lt;0.05</tex-math></inline-formula> in 48 adults.</p>
<table-wrap id="T1"><label>Table 1</label><caption><p>Speed.</p></caption><table>
<thead><tr><th>Group</th><th>Taps</th></tr></thead><tbody><tr><td>Sleep</td><td>21.3</td></tr></tbody></table>
<table-wrap-foot><fn><p>Mean values.</p></fn></table-wrap-foot></table-wrap>
</sec><sec><title>Funding</title><p>Money.</p></sec></body>
<back><ack><p>Thanks.</p></ack><ref-list><ref id="R1"><mixed-citation>Smith 2001.</mixed-citation></ref></ref-list></back>
</article></pmc-articleset>"""


def test_pmc_xml_parse_and_tree():
    doc = parse_pmc_xml(PMC)
    assert doc.title == "Sleep and motor skill"
    assert doc.meta["authors"] == ["Ann Doe"] and doc.meta["year"] == 2020
    assert doc.meta["pmcid"] == "PMC123" and "by/4.0" in doc.meta["license"]
    assert [s.title for s in doc.sections] == ["Results"]  # funding skipped
    assert doc.references == ["Smith 2001."]

    nodes = build_nodes(doc, "P02")
    by_id = {n.node_id: n for n in nodes}
    p = by_id["P02/s1/p1"]
    assert "p<0.05" in p.text and "48 adults" in p.text
    assert p.links == ["P02/table1"]
    t = by_id["P02/table1"].table
    assert t.headers == ["Group", "Taps"] and t.rows == [["Sleep", "21.3"]] and t.footnotes == ["Mean values."]


def test_long_paragraph_splits_at_sentences():
    sentence = "This is one sentence about the measured outcome in the trial. "
    long_text = (sentence * 60).strip()
    doc = RawDoc(title="t", sections=[RawSection(title="Results", blocks=[RawPara(long_text)])])
    paras = [n for n in build_nodes(doc, "P01") if n.type == "paragraph"]
    assert len(paras) > 1
    assert all(estimate_tokens(p.text) <= MAX_PARA_TOKENS for p in paras)
    assert all(p.text.endswith(".") for p in paras)  # never mid-sentence
    assert " ".join(p.text for p in paras) == long_text


def test_quality_assessment():
    doc = RawDoc(title="t", sections=[RawSection(title="Intro", blocks=[RawTable("Table 1", "c", [], [])])])
    quality, stats = assess_quality(build_nodes(doc, "P01"))
    assert quality == "poor" and stats["empty_tables"] == 1
