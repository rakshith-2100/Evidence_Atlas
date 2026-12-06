import json

from app.config import Settings
from app.corpus import PaperRef, Topic
from app.llm import LLM
from app.planner import PlannedQuestion, PlanResult, clean_query, to_plan
from app.schemas import SubQuestion
from app.screen import screen_all, selection_order
from app.search import Candidate, clean_arxiv, dedupe, parse_arxiv_feed, parse_openalex, parse_s2, rank
from scripts.phase3 import known_keys

ATOM = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2310.06825v1</id><title>Mistral
  7B</title><summary>We introduce Mistral 7B.</summary><published>2023-10-10T00:00:00Z</published>
  <author><name>A. Jiang</name></author></entry></feed>"""

S2 = json.dumps({"data": [
    {"title": "Mistral 7B", "abstract": "We introduce Mistral 7B, a longer abstract than arXiv's.", "year": 2023,
     "venue": "arXiv.org", "authors": [{"name": "A. Jiang"}], "citationCount": 900,
     "externalIds": {"ArXiv": "2310.06825", "DOI": "10.48550/arXiv.2310.06825"}},
    {"title": "A sleep trial", "abstract": "Sleep helps.", "year": 2020, "venue": "J Sleep",
     "externalIds": {"DOI": "10.1/ABC", "PubMedCentral": "123456"}, "citationCount": 5}]})

OPENALEX = json.dumps({"results": [
    {"title": "Mistral 7B", "publication_year": 2023, "doi": "https://doi.org/10.48550/arxiv.2310.06825",
     "ids": {"openalex": "W1"}, "cited_by_count": 950, "abstract_inverted_index": {"We": [0], "introduce": [1], "it": [2]},
     "locations": [{"landing_page_url": "http://arxiv.org/abs/2310.06825"}], "authorships": []},
    {"title": "A Sleep Trial.", "publication_year": 2020, "doi": "https://doi.org/10.1/abc",
     "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123456"}, "cited_by_count": 7}]})


def test_parsers_normalise_ids():
    a = parse_arxiv_feed(ATOM)[0]
    assert a.arxiv_id == "2310.06825" and a.title == "Mistral 7B" and a.publication_status == "preprint"
    s = parse_s2(S2)
    assert s[0].arxiv_id == "2310.06825" and s[1].pmcid == "PMC123456" and s[1].doi == "10.1/abc"
    o = parse_openalex(OPENALEX)
    assert o[0].arxiv_id == "2310.06825" and o[0].abstract == "We introduce it" and o[1].pmcid == "PMC123456"
    assert clean_arxiv("https://arxiv.org/abs/2401.04088v3") == "2401.04088"


def test_dedupe_merges_across_sources():
    cands = parse_arxiv_feed(ATOM) + parse_s2(S2) + parse_openalex(OPENALEX)
    for i, c in enumerate(cands):
        c.query_ids = [f"q{i}"]
    merged = rank(dedupe(cands))
    assert len(merged) == 2
    m = merged[0]
    assert m.key == "arxiv:2310.06825" and set(m.sources) == {"arxiv", "semantic_scholar", "openalex"}
    assert m.citations == 950 and "longer abstract" in m.abstract and len(m.query_ids) == 3
    sleep = merged[1]
    assert sleep.pmcid == "PMC123456" and sleep.parseable and set(sleep.sources) == {"semantic_scholar", "openalex"}


def test_plan_ids_and_query_cleaning():
    assert clean_query('"sleep" AND (motor skill)') == "sleep motor skill"
    r = PlanResult(topic_queries=["mistral llama 2", "Mistral Llama 2"],
                   sub_questions=[PlannedQuestion(text=f"q{i}", search_queries=[f"query {i}", "mistral llama 2"])
                                  for i in range(3)])
    plan = to_plan("t", "a", r)
    assert [q.question_id for q in plan.sub_questions] == ["Q1", "Q2", "Q3"]
    assert [q.text for q in plan.queries] == ["mistral llama 2", "query 0", "query 1", "query 2"]
    assert plan.queries[0].question_id is None and plan.queries[1].question_id == "Q1"


def cand(key, label, qids=(), cites=0, arxiv=True):
    return Candidate(key=key, title=key, arxiv_id=key if arxiv else None, screen_label=label,
                     question_ids=list(qids), citations=cites)


def test_selection_order_reopens_maybe_only_when_needed():
    cands = [cand("a", "keep", ["Q1"], 5), cand("b", "keep", ["Q1", "Q2"], 1), cand("c", "maybe", ["Q1"]),
             cand("d", "keep", ["Q1", "Q2"], 1, arxiv=False), cand("e", "drop")]
    cands[1].query_ids = ["q1", "q2"]  # found by more queries ranks first, whatever its question list
    assert [c.key for c in selection_order(cands, min_keep=2)] == ["b", "a"]
    assert [c.key for c in selection_order(cands, min_keep=3)] == ["b", "a", "c"]


def test_keep_needs_a_real_quote_from_the_abstract():
    from app.screen import ScreenResult, grounded
    c = Candidate(key="k", title="Mistral 7B", abstract="Mistral 7B outperforms Llama 2 13B on all benchmarks.")
    ok = ScreenResult(label="keep", reason="r", evidence_quote="outperforms Llama 2 13B on all benchmarks")
    assert grounded(ok, c).label == "keep"
    invented = ScreenResult(label="keep", reason="r", evidence_quote="directly compares Mistral and Llama 2")
    assert grounded(invented, c).label == "maybe" and "not found" in grounded(invented, c).reason
    assert grounded(ScreenResult(label="keep", reason="r"), c).label == "maybe"


def test_near_verbatim_allows_light_edits_only():
    from app.screen import near_verbatim
    abstract = ("Mixtral was trained with a context size of 32k tokens and it outperforms or matches "
                "Llama 2 70B and GPT-3.5 across all evaluated benchmarks.")
    assert near_verbatim("Mixtral outperforms or matches Llama 2 70B and GPT-3.5 across all evaluated benchmarks", abstract)
    assert not near_verbatim("Mixtral directly compares with Llama 2 on all benchmarks", abstract)
    assert near_verbatim("context size of 32k tokens", abstract)  # short quotes must be wholly present
    assert not near_verbatim("context size of 64k tokens", abstract)


def test_failing_source_is_skipped_after_repeated_failures(tmp_path, monkeypatch):
    import app.search as s
    from app.planner import Query
    calls = {"s2": 0}

    def s2_fail(q, cache, key):
        calls["s2"] += 1
        raise RuntimeError("HTTP 429")

    monkeypatch.setattr(s, "search_arxiv", lambda q, cache, title=False: [])
    monkeypatch.setattr(s, "search_openalex", lambda q, cache, key, title=False: [])
    monkeypatch.setattr(s, "search_s2", s2_fail)
    queries = [Query(query_id=f"q{i}", question_id=None, text=f"t{i}") for i in range(8)]
    _, report = s.search_all(queries, tmp_path, s2_key="x", log=lambda *_: None)
    assert calls["s2"] <= s.MAX_SOURCE_FAILURES + 2  # a few may already be in flight
    assert sum(str(r["semantic_scholar"]).startswith("skipped") for r in report) >= 3


def test_search_streams_hits_and_skips_s2_without_key(tmp_path, monkeypatch):
    import app.search as s
    from app.planner import Query
    monkeypatch.setattr(s, "search_arxiv", lambda q, cache, title=False: [Candidate(key="a", title="A " + q)])
    monkeypatch.setattr(s, "search_openalex", lambda q, cache, key, title=False: [Candidate(key="o" + q, title=q)])
    monkeypatch.setattr(s, "search_s2", lambda *a: (_ for _ in ()).throw(AssertionError("S2 called without key")))
    seen: list[str] = []
    queries = [Query(query_id="q1", question_id=None, text="x"),
               Query(query_id="t1", question_id=None, text="Some Title", kind="title")]
    cands, _ = s.search_all(queries, tmp_path, log=lambda *_: None, on_hits=lambda hs: seen.extend(h.title for h in hs))
    assert sorted(seen) == ["A x", "Some Title", "x"]  # title lookups go to OpenAlex only
    assert len(cands) == 3


def test_stream_screener_screens_each_paper_once(tmp_path):
    from app.screen import StreamScreener
    llm = LLM(Settings(), client=ScreenClient(), usage_log=tmp_path / "u.jsonl")
    sc = StreamScreener(llm, "t", [SubQuestion(question_id="Q1", text="?")], workers=4)
    a = Candidate(key="arxiv:1", title="Mistral 7B", arxiv_id="1", abstract="We introduce Mistral.")
    sc.feed([a, Candidate(key="b", title="Bread", abstract="Ovens.")])
    sc.feed([a.model_copy(update={"key": "doi:x", "doi": "x"})])  # same paper from another source
    late = Candidate(key="c", title="Late abstract")
    out = sc.finish([a, Candidate(key="b", title="Bread", abstract="Ovens."), late], log=lambda *_: None)
    assert [c.screen_label for c in out] == ["keep", "drop", "maybe"]
    assert llm.totals.by_step["screen"]["calls"] == 2  # the duplicate was not screened again (no abstract: no call)


def test_get_retry_backs_off_on_429(monkeypatch):
    import app.parse.fetch as f

    class R:
        def __init__(self, code):
            self.status_code, self.headers, self.text = code, {"Retry-After": "0"}, ""

    codes = iter([429, 503, 200])
    monkeypatch.setattr(f, "_get", lambda *a, **k: R(next(codes)))
    monkeypatch.setattr(f.time, "sleep", lambda s: None)
    assert f.get_retry("https://example.org", "openalex").status_code == 200


def test_get_retry_fails_fast_on_a_daily_quota(monkeypatch):
    import pytest
    import app.parse.fetch as f

    class R:
        status_code, headers, text = 429, {"Retry-After": "58348"}, ""

    calls = []
    monkeypatch.setattr(f, "_get", lambda *a, **k: calls.append(1) or R())
    monkeypatch.setattr(f.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError("must not wait")))
    with pytest.raises(f.QuotaExceeded, match="16.2 h"):
        f.get_retry("https://example.org", "openalex")
    assert len(calls) == 1


def test_facet_picks_round_robin():
    from app.screen import facet_picks
    cs = [cand(k, "keep") for k in ("a", "b", "c", "d", "e")]
    cs[0].cited_in_set = 9
    scores = {"a": [3, 0, 0], "b": [3, 0, 0], "c": [0, 2, 0], "d": [0, 3, 2], "e": [0, 0, 0]}
    picked = facet_picks(cs, scores, 3, 4, lambda c: c.key != "d")  # d fails to parse
    keys = [c.key for c, _ in picked]
    assert keys[:2] == ["a", "c"] and "e" not in keys  # Q3 had only d, which failed; e is relevant nowhere
    assert keys == ["a", "c", "b"]


def test_scout_searches_shortlists_with_checked_quote_and_finishes(tmp_path, monkeypatch):
    import app.scout as sc

    found = [Candidate(key="arxiv:2305.13245", title="GQA", arxiv_id="2305.13245", openalex_id="W1",
                       abstract="We propose grouped-query attention, which uses an intermediate number of heads.",
                       citations=900),
             Candidate(key="old", title="Old paper", abstract="Known already.")]
    monkeypatch.setattr(sc, "search_openalex", lambda q, cache, key: found)

    class Client:
        def __init__(self):
            self.turn = 0

        def converse(self, **kw):
            self.turn += 1
            calls = {1: [("search_papers", {"query": "grouped-query attention"})],
                     2: [("shortlist", {"ref": "S1", "quote": "paraphrase", "reason": "r"}),
                         ("shortlist", {"ref": "S1", "quote": "uses an intermediate number of heads", "reason": "GQA"})],
                     3: [("finish", {"note": "ok"})]}[self.turn]
            content = [{"toolUse": {"toolUseId": f"t{self.turn}{i}", "name": n, "input": a}}
                       for i, (n, a) in enumerate(calls)]
            return {"output": {"message": {"role": "assistant", "content": content}},
                    "stopReason": "tool_use", "usage": {"inputTokens": 1, "outputTokens": 1}}

    llm = LLM(Settings(), client=Client(), usage_log=tmp_path / "u.jsonl")
    known = [Candidate(key="old", title="Old paper")]
    out, report = sc.scout_all(llm, "t", [SubQuestion(question_id="Q2", text="KV heads?")], known,
                               cache=None, log=lambda *_: None)
    assert [c.key for c in out] == ["arxiv:2305.13245"]
    assert out[0].screen_label == "keep" and out[0].query_ids == ["scout-Q2"] and out[0].question_ids == ["Q2"]
    assert "not in the abstract" in report[0]["calls"][1] and report[0]["note"] == "ok"
    assert "1 notable ones" in report[0]["calls"][0]  # GQA (900 citations); "Old paper" was known


def test_replan_and_rerank(tmp_path):
    from app.facets import replan, rerank

    class Client:
        def converse(self, **kw):
            prompt = kw["messages"][-1]["content"][0]["text"]
            if "Group them" in prompt:
                body = {"facets": [{"question": f"Facet {i}?", "papers": [i]} for i in (1, 2, 3)]}
            else:
                n = prompt.count("\n[")
                body = {"scores": [{"n": i + 1, "s": [3, 1, 0]} for i in range(n)]}
            return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}}

    llm = LLM(Settings(), client=Client(), usage_log=tmp_path / "u.jsonl")
    cs = [Candidate(key=k, title=k, abstract="abc", screen_label="keep", cited_in_set=i) for i, k in enumerate("xyz")]
    qs, assigned = replan(llm, "t", cs, log=lambda *_: None)
    assert [q.question_id for q in qs] == ["Q1", "Q2", "Q3"] and assigned["z"] == ["Q1"]  # z is most central
    scores = rerank(llm, "t", qs, cs, log=lambda *_: None)
    assert scores == {k: [3, 1, 0] for k in "xyz"}
    # the re-planner's placement wins for papers it saw: z is in Q1 only, y in Q2 only
    scores = rerank(llm, "t", qs, cs, log=lambda *_: None, assigned=assigned)
    assert scores["z"] == [3, 1, 0] and scores["y"] == [1, 2, 0] and scores["x"] == [1, 1, 2]


class ScreenClient:
    def converse(self, **kw):
        prompt = kw["messages"][-1]["content"][0]["text"]
        body = ({"label": "keep", "reason": "reports benchmarks", "question_ids": ["Q1", "Q9"],
                 "study_type": "evaluation", "evidence_quote": "We introduce Mistral"}
                if "Mistral" in prompt else {"label": "drop", "reason": "off topic", "question_ids": ["Q1"]})
        return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}}


def test_screen_all(tmp_path):
    llm = LLM(Settings(), client=ScreenClient(), usage_log=tmp_path / "u.jsonl")
    cands = [Candidate(key="a", title="Mistral 7B", abstract="We introduce Mistral."),
             Candidate(key="b", title="Bread baking", abstract="Ovens."),
             Candidate(key="c", title="No abstract")]
    out = screen_all(llm, "t", [SubQuestion(question_id="Q1", text="?")], cands, log=lambda *_: None)
    assert [c.screen_label for c in out] == ["keep", "drop", "maybe"]
    assert out[0].question_ids == ["Q1"] and out[1].question_ids == [] and "no abstract" in out[2].screen_reason


def test_two_stage_screen_lets_the_stronger_model_decide(tmp_path):
    from app.screen import screen_two_stage

    class TwoModels:
        def converse(self, **kw):
            strict = "qwen" in kw["modelId"]
            body = ({"label": "drop", "reason": "uses the models as tools"} if strict else
                    {"label": "keep", "reason": "generous", "evidence_quote": "We introduce Mistral"})
            return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}}

    llm = LLM(Settings(), client=TwoModels(), usage_log=tmp_path / "u.jsonl")
    out = screen_two_stage(llm, "t", [SubQuestion(question_id="Q1", text="?")],
                           [Candidate(key="a", title="Mistral 7B", abstract="We introduce Mistral.")], log=lambda *_: None)
    assert out[0].screen_label == "drop" and "(stage 1: keep)" in out[0].screen_reason
    assert set(llm.totals.by_step) == {"screen", "screen_strict"}


def test_bad_quote_is_reasked_before_downgrading(tmp_path):
    class Reask:
        def __init__(self):
            self.n = 0

        def converse(self, **kw):
            self.n += 1
            quote = "paraphrased words" if self.n == 1 else "outperforms Llama 2 70B"
            body = {"label": "keep", "reason": "r", "evidence_quote": quote}
            return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(body)}]}},
                    "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}}

    client = Reask()
    llm = LLM(Settings(), client=client, usage_log=tmp_path / "u.jsonl")
    out = screen_all(llm, "t", [SubQuestion(question_id="Q1", text="?")],
                     [Candidate(key="a", title="Mixtral", abstract="Mixtral outperforms Llama 2 70B.")], log=lambda *_: None)
    assert out[0].screen_label == "keep" and client.n == 2


def test_title_matches_named_papers_only():
    from app.search import title_matches
    assert title_matches("GQA", "GQA: Training Generalized Multi-Query Transformer Models")
    assert title_matches("Attention Is All You Need", "Attention is all you need.")
    assert not title_matches("Attention Is All You Need", "Cross-Attention is All You Need: Adapting Transformers")
    assert not title_matches("Attention Is All You Need", "Channel Attention Is All You Need for Video Frame Interpolation")
    assert not title_matches("Attention Is All You Need", "Attention Is All You Need In Speech Separation")


def test_plan_adds_title_lookups():
    r = PlanResult(topic_queries=["kv cache"], key_papers=["Attention Is All You Need", "attention is all you need", ""],
                   sub_questions=[PlannedQuestion(text=f"q{i}", search_queries=[f"query {i}"]) for i in range(3)])
    titles = [q for q in to_plan("t", "a", r).queries if q.kind == "title"]
    assert [(q.query_id, q.text) for q in titles] == [("t01", "Attention Is All You Need")]


class FakeOpenAlex:
    """Reference lists: seeds W10, W11, W12 all cite W1 (a classic); W10 and W11 cite W2; W3 once."""
    WORKS = {
        "W10": {"refs": ["W1", "W2", "W3"], "doi": "10.48550/arxiv.2301.00010"},
        "W11": {"refs": ["W1", "W2"], "doi": "10.48550/arxiv.2301.00011"},
        "W12": {"refs": ["W1", "W11"], "doi": "10.1/conf.12"},  # the merged record has a conference DOI
        "W1": {"refs": [], "title": "The Classic", "arxiv": "1706.03762"},
        "W2": {"refs": [], "title": "Second Classic", "arxiv": "1911.02150"},
    }

    def __init__(self):
        self.filters = []

    def record(self, wid):
        w = self.WORKS[wid]
        rec = {"id": f"https://openalex.org/{wid}", "title": w.get("title", f"Seed {wid}"),
               "doi": f"https://doi.org/{w['doi']}" if "doi" in w else None,
               "referenced_works": [f"https://openalex.org/{r}" for r in w["refs"]], "cited_by_count": 10}
        if "arxiv" in w:
            rec["locations"] = [{"landing_page_url": f"http://arxiv.org/abs/{w['arxiv']}"}]
        if wid == "W12":
            rec["locations"] = [{"landing_page_url": "http://arxiv.org/abs/2301.00012"}]
        return rec

    def get(self, source, key, fetch):
        filter_expr = key.removeprefix("works|").rsplit("|", 1)[0]  # key is "works|<filter>|<select>"
        self.filters.append(filter_expr)
        kind, values = filter_expr.split(":", 1)
        out = []
        for v in values.split("|"):
            if kind == "openalex" and v in self.WORKS:
                out.append(self.record(v))
            elif kind == "doi":
                out += [self.record(w) for w, d in self.WORKS.items()
                        if d.get("doi") == v or (v.endswith("2301.00012") and w == "W12")]
        return json.dumps({"results": out})


def test_citation_chaining_finds_papers_the_kept_ones_cite():
    from app.chain import chain
    seeds = [Candidate(key="arxiv:2301.00010", title="Seed W10", arxiv_id="2301.00010", screen_label="keep", openalex_id="W10"),
             Candidate(key="arxiv:2301.00011", title="Seed W11", arxiv_id="2301.00011", screen_label="keep"),
             Candidate(key="arxiv:2301.00012", title="Seed W12", arxiv_id="2301.00012", screen_label="keep"),
             Candidate(key="arxiv:1911.02150", title="Second Classic", arxiv_id="1911.02150", screen_label="drop")]
    updated, new, report = chain(seeds, FakeOpenAlex(), log=lambda *_: None)
    assert report["with_references"] == 3  # W12 matched through its arXiv link, not its DOI
    assert [(c.arxiv_id, c.cited_in_set, c.query_ids) for c in new] == [("1706.03762", 3, ["chain"])]
    by_key = {c.key: c for c in updated}
    assert by_key["arxiv:1911.02150"].cited_in_set == 2  # already a candidate: marked central, not duplicated
    assert by_key["arxiv:2301.00011"].cited_in_set == 1 and by_key["arxiv:2301.00011"].openalex_id == "W11"


def test_selection_covers_each_question_then_importance(monkeypatch, tmp_path):
    import app.screen as sc
    from app.schemas import Paper

    def fake_parse(raw_dir, ref, screen_label, screen_reason, meta=None):
        if ref.id == "broken":
            raise RuntimeError("no HTML")
        return Paper(paper_id=ref.paper_id, title=ref.id, arxiv_id=ref.id, parse_quality="good"), [], {}

    monkeypatch.setattr(sc, "parse_ref", fake_parse)
    monkeypatch.setattr(sc, "prefetch", lambda cands, raw_dir: None)
    cands = [cand("classic", "keep", ["Q1"]), cand("q2-best", "keep", ["Q2"]), cand("broken", "keep", ["Q3"]),
             cand("q3-other", "keep", ["Q3"]), cand("popular", "keep", ["Q1"], cites=10_000)]
    cands[0].cited_in_set = 30
    cands[1].cited_in_set = 2
    papers, _, out = sc.select_and_parse(cands, tmp_path, max_papers=4, min_keep=1, log=lambda *_: None,
                                         question_ids=["Q1", "Q2", "Q3"])
    assert [p.title for p in papers] == ["classic", "q2-best", "q3-other", "popular"]
    assert next(c for c in out if c.key == "broken").parse_quality == "not_parsed"


def test_known_keys():
    t = Topic(topic="t", papers=[PaperRef(paper_id="P01", source="arxiv", id="arXiv:2310.06825"),
                                 PaperRef(paper_id="P02", source="pmc", id="123")])
    assert set(known_keys(t)) == {"arxiv:2310.06825", "pmc:PMC123"}
