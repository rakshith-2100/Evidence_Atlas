"""Paper search (architecture section 2): arXiv, Semantic Scholar and OpenAlex.

Each query goes to every source. Results are normalised into Candidate
records and merged when they are the same paper (arXiv ID, DOI, or title).
Responses are cached in data/raw/search so a rerun sends no requests.
Only the query text is sent, with a generic User-Agent: nothing personal.
Optional keys: SEMANTIC_SCHOLAR_API_KEY, OPENALEX_API_KEY (environment or .env).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import as_completed
from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace
from pathlib import Path
from typing import Callable

from app.parse.fetch import QuotaExceeded, get_retry, normalize_arxiv_id
from app.planner import Query
from app.schemas import ParseQuality, PublicationStatus, Record, ScreenLabel

PER_QUERY = 20
MAX_SOURCE_FAILURES = 3


class Candidate(Record):
    key: str
    title: str
    abstract: str = ""
    year: int | None = None
    authors: list[str] = []
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pmcid: str | None = None
    citations: int | None = None
    publication_status: PublicationStatus = "unknown"
    sources: list[str] = []
    query_ids: list[str] = []  # "q03" for a search query, "chain" for citation chaining
    openalex_id: str | None = None  # "W2626778328"
    # How many kept papers of this search cite it (citation chaining); a sign of a central paper.
    cited_in_set: int = 0
    # set by screening
    screen_label: ScreenLabel | None = None
    screen_reason: str = ""
    question_ids: list[str] = []
    study_type: str = ""
    # set by selection
    selected_as: str | None = None
    parse_quality: ParseQuality | None = None
    parse_note: str = ""

    @property
    def parseable(self) -> bool:
        """Full text we can parse today: arXiv HTML or PMC XML (no PDF parser yet)."""
        return bool(self.arxiv_id or self.pmcid)


# ------------------------------------------------------------------ helpers

def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def title_matches(wanted: str, title: str) -> bool:
    """A planner-named title matches a result if they are the same title, allowing only a subtitle
    after a colon to differ ("GQA" matches "GQA: Training ..."), or nearly the same words.
    "Attention Is All You Need" must not match "... All You Need In Speech Separation"."""
    w, t = norm_title(wanted), norm_title(title)
    if not w or not t:
        return False
    if t == w or norm_title(title.split(":")[0]) == w or norm_title(wanted.split(":")[0]) == t:
        return True
    ww, tw = w.split(), t.split()
    common = len(set(ww) & set(tw))
    return common / len(set(ww)) >= 0.9 and common / len(set(tw)) >= 0.9


def clean_arxiv(raw: str | None) -> str | None:
    if not raw:
        return None
    a = normalize_arxiv_id(str(raw))
    a = re.sub(r"^10\.48550/arxiv\.", "", a, flags=re.I)
    return re.sub(r"v\d+$", "", a) or None


def clean_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", str(raw).strip(), flags=re.I).lower()
    return d or None


def clean_pmcid(raw: str | None) -> str | None:
    if not raw:
        return None
    m = re.search(r"(PMC)?(\d+)", str(raw), flags=re.I)
    return f"PMC{m.group(2)}" if m else None


def make_key(arxiv_id, doi, title) -> str:
    if arxiv_id:
        return f"arxiv:{arxiv_id}"
    if doi and not doi.startswith("10.48550/"):
        return f"doi:{doi}"
    return f"title:{norm_title(title)[:120]}"


class SearchCache:
    def __init__(self, cache_dir: Path):
        self.dir = cache_dir

    def get(self, source: str, query: str, fetch: Callable[[], str]) -> str:
        h = hashlib.sha256(f"{source}|{query}|{PER_QUERY}".encode()).hexdigest()[:20]
        path = self.dir / f"{source}_{h}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        text = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return text


def _get_with_backoff(url: str, host: str, params: dict, headers: dict | None = None, tries: int = 4) -> str:
    resp = get_retry(url, host, params, headers, tries=tries)
    resp.raise_for_status()
    return resp.text


# ------------------------------------------------------------------ sources

def parse_arxiv_feed(text: str) -> list[Candidate]:
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    out = []
    for e in ET.fromstring(text).findall("a:entry", ns):
        arxiv_id = clean_arxiv(e.findtext("a:id", default="", namespaces=ns))
        title = " ".join(e.findtext("a:title", default="", namespaces=ns).split())
        if not arxiv_id or not title:
            continue
        published = e.findtext("a:published", default="", namespaces=ns)
        doi = clean_doi(e.findtext("arxiv:doi", default=None, namespaces=ns))
        journal = e.findtext("arxiv:journal_ref", default=None, namespaces=ns)
        out.append(Candidate(
            key=make_key(arxiv_id, doi, title), title=title, arxiv_id=arxiv_id, doi=doi,
            abstract=" ".join(e.findtext("a:summary", default="", namespaces=ns).split()),
            year=int(published[:4]) if published[:4].isdigit() else None,
            authors=[a.findtext("a:name", default="", namespaces=ns) for a in e.findall("a:author", ns)],
            venue=journal, publication_status="peer_reviewed" if (doi or journal) else "preprint",
            sources=["arxiv"]))
    return out


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^A-Za-z0-9]+", text) if w]


def search_arxiv(query: str, cache: SearchCache, title: bool = False) -> list[Candidate]:
    field = "ti" if title else "all"
    terms = " AND ".join(f"{field}:{w}" for w in (_words(query) if title else query.split()))
    text = cache.get("arxiv", terms, lambda: _get_with_backoff(
        "https://export.arxiv.org/api/query", "arxiv",
        {"search_query": terms, "max_results": PER_QUERY, "sortBy": "relevance"}))
    return parse_arxiv_feed(text)


def parse_s2(text: str) -> list[Candidate]:
    out = []
    for p in json.loads(text).get("data", []) or []:
        title = (p.get("title") or "").strip()
        if not title:
            continue
        ext = p.get("externalIds") or {}
        arxiv_id, doi, pmcid = clean_arxiv(ext.get("ArXiv")), clean_doi(ext.get("DOI")), clean_pmcid(ext.get("PubMedCentral"))
        venue = p.get("venue") or (p.get("journal") or {}).get("name")
        status = "preprint" if (venue or "").lower() in ("arxiv.org", "arxiv", "") and arxiv_id else "unknown"
        out.append(Candidate(
            key=make_key(arxiv_id, doi, title), title=title, abstract=p.get("abstract") or "",
            year=p.get("year"), authors=[a.get("name", "") for a in p.get("authors") or []][:20],
            venue=venue or None, doi=doi, arxiv_id=arxiv_id, pmcid=pmcid, citations=p.get("citationCount"),
            publication_status=status, sources=["semantic_scholar"]))
    return out


def search_s2(query: str, cache: SearchCache, api_key: str | None) -> list[Candidate]:
    fields = "title,abstract,year,venue,journal,authors,externalIds,citationCount"
    headers = {"x-api-key": api_key} if api_key else None
    text = cache.get("s2", query, lambda: _get_with_backoff(
        "https://api.semanticscholar.org/graph/v1/paper/search", "s2",
        {"query": query, "limit": PER_QUERY, "fields": fields}, headers, tries=5 if api_key else 3))
    return parse_s2(text)


def _openalex_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    words = sorted((pos, w) for w, positions in inv.items() for pos in positions)
    return " ".join(w for _, w in words)


def parse_openalex(text: str) -> list[Candidate]:
    out = []
    for w in json.loads(text).get("results", []) or []:
        title = (w.get("title") or w.get("display_name") or "").strip()
        if not title:
            continue
        ids = w.get("ids") or {}
        doi = clean_doi(w.get("doi") or ids.get("doi"))
        arxiv_id = clean_arxiv(doi) if doi and doi.startswith("10.48550/") else None
        for loc in w.get("locations") or []:
            url = (loc or {}).get("landing_page_url") or ""
            m = re.search(r"arxiv\.org/abs/([^\s?#]+)", url)
            if m:
                arxiv_id = arxiv_id or clean_arxiv(m.group(1))
        source = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        wid = (w.get("id") or "").rsplit("/", 1)[-1] or None
        out.append(Candidate(
            openalex_id=wid,
            key=make_key(arxiv_id, doi, title), title=title, abstract=_openalex_abstract(w.get("abstract_inverted_index")),
            year=w.get("publication_year"),
            authors=[(a.get("author") or {}).get("display_name", "") for a in w.get("authorships") or []][:20],
            venue=source, doi=doi, arxiv_id=arxiv_id, pmcid=clean_pmcid(ids.get("pmcid")),
            citations=w.get("cited_by_count"), sources=["openalex"]))
    return out


OPENALEX_SELECT = ("id,doi,title,display_name,publication_year,authorships,abstract_inverted_index,ids,"
                   "cited_by_count,primary_location,locations")


def search_openalex(query: str, cache: SearchCache, api_key: str | None, title: bool = False) -> list[Candidate]:
    params = {"per-page": PER_QUERY, "select": OPENALEX_SELECT}
    if title:  # a paper named by the planner: match its title
        params["filter"] = "title.search:" + " ".join(_words(query))
    else:
        params["search"] = query
    if api_key:
        params["api_key"] = api_key
    key = ("title:" if title else "") + query
    text = cache.get("openalex", key, lambda: _get_with_backoff("https://api.openalex.org/works", "openalex", params))
    return parse_openalex(text)


# ------------------------------------------------------------------ merge

def merge(into: Candidate, other: Candidate) -> Candidate:
    data = into.model_dump()
    for field in ("abstract", "venue", "doi", "arxiv_id", "pmcid", "year", "openalex_id"):
        if not data.get(field) and getattr(other, field):
            data[field] = getattr(other, field)
    data["cited_in_set"] = max(data["cited_in_set"], other.cited_in_set)
    if len(other.abstract) > len(data["abstract"]):
        data["abstract"] = other.abstract
    if not data["authors"]:
        data["authors"] = other.authors
    if other.citations is not None:
        data["citations"] = max(data["citations"] or 0, other.citations)
    if data["publication_status"] == "unknown":
        data["publication_status"] = other.publication_status
    data["sources"] = sorted(set(data["sources"]) | set(other.sources))
    data["query_ids"] = sorted(set(data["query_ids"]) | set(other.query_ids))
    data["key"] = make_key(data["arxiv_id"], data["doi"], data["title"])
    return Candidate.model_validate(data)


def dedupe(cands: list[Candidate]) -> list[Candidate]:
    """Merge records of the same paper, matching on arXiv ID, DOI or normalised title."""
    merged: list[Candidate] = []
    index: dict[str, int] = {}
    for c in cands:
        keys = [k for k in (c.arxiv_id and f"a:{c.arxiv_id}", c.doi and f"d:{c.doi}", f"t:{norm_title(c.title)}") if k]
        hit = next((index[k] for k in keys if k in index), None)
        if hit is None:
            merged.append(c)
            hit = len(merged) - 1
        else:
            merged[hit] = merge(merged[hit], c)
        m = merged[hit]
        for k in (m.arxiv_id and f"a:{m.arxiv_id}", m.doi and f"d:{m.doi}", f"t:{norm_title(m.title)}"):
            if k:
                index[k] = hit
    return merged


def rank(cands: list[Candidate]) -> list[Candidate]:
    """Cited by more kept papers first (after citation chaining), then found by more queries and
    sources, then by citations."""
    return sorted(cands, key=lambda c: (-c.cited_in_set, -len(c.query_ids), -len(c.sources), -(c.citations or 0)))


# Parallel requests per source. Pacing is per host (fetch._MIN_GAP); several threads only help where a
# request takes longer than the gap (OpenAlex). The arXiv API asks for one request at a time.
SOURCE_WORKERS = {"arxiv": 1, "semantic_scholar": 1, "openalex": 4}


def search_all(queries: list[Query], cache_dir: Path, s2_key: str | None = None, openalex_key: str | None = None,
               log=print, on_hits: Callable[[list[Candidate]], None] | None = None,
               use_arxiv: bool = True) -> tuple[list[Candidate], list[dict]]:
    """Returns (merged ranked candidates, per-query report). A failing source is reported, not fatal.

    Each source has its own workers, so the slow arXiv API never holds up OpenAlex.
    on_hits(hits) is called (from this thread) as each request finishes, so callers can start
    screening while the rest of the search is still running.
    Title lookups go to OpenAlex (and Semantic Scholar) only: OpenAlex title search is precise and fast,
    and sending them to the arXiv API would add 3 s each. Semantic Scholar is skipped without a key:
    it refuses keyless clients nearly always, and each refusal cost a retry wait."""
    cache = SearchCache(cache_dir)
    sources = {
        "arxiv": lambda q: search_arxiv(q.text, cache, title=q.kind == "title"),
        "semantic_scholar": lambda q: search_s2(q.text, cache, s2_key),
        "openalex": lambda q: search_openalex(q.text, cache, openalex_key, title=q.kind == "title"),
    }
    if not s2_key:
        del sources["semantic_scholar"]
    if not use_arxiv:  # OpenAlex indexes arXiv too (with IDs); the arXiv API costs 3 s a request
        del sources["arxiv"]
    # A source that keeps failing (e.g. Semantic Scholar rate-limiting clients without a key) is
    # skipped for the rest of the run instead of waiting out every backoff.
    failures = {name: 0 for name in sources}
    lock = threading.Lock()

    def run(job: tuple[Query, str]) -> tuple[Query, str, list[Candidate] | str]:
        q, name = job
        with lock:
            if failures[name] >= MAX_SOURCE_FAILURES:
                return q, name, "skipped: source kept failing"
        try:
            hits = sources[name](q)
            if q.kind == "title":  # a named paper: only results whose title really matches count
                hits = [h for h in hits if title_matches(q.text, h.title)][:3]
            for h in hits:
                h.query_ids = [q.query_id]
            with lock:
                failures[name] = 0
            return q, name, hits
        except Exception as e:
            with lock:
                failures[name] += 1
                if isinstance(e, QuotaExceeded) and failures[name] < MAX_SOURCE_FAILURES:
                    failures[name] = MAX_SOURCE_FAILURES  # no point trying again today
                    log(f"  {name}: {e}; skipping it for the rest of this run")
                    return q, name, f"failed: {str(e)[:120]}"
                if failures[name] == MAX_SOURCE_FAILURES:
                    log(f"  {name}: {MAX_SOURCE_FAILURES} failures in a row, skipping it for the rest of this run")
            return q, name, f"failed: {str(e)[:120]}"

    pools = {name: ThreadPoolExecutor(max_workers=SOURCE_WORKERS[name]) for name in sources}
    futures = [pools[name].submit(run, (q, name)) for name in sources for q in queries
               if not (name == "arxiv" and q.kind == "title")]
    results = []
    try:
        for fut in as_completed(futures):
            q, name, out = fut.result()
            results.append((q, name, out))
            if on_hits is not None and not isinstance(out, str) and out:
                on_hits(out)
    finally:
        for p in pools.values():
            p.shutdown(wait=True)

    found: list[Candidate] = []
    rows = {q.query_id: {"query_id": q.query_id, "question_id": q.question_id, "text": q.text} for q in queries}
    for q, name, out in results:
        if isinstance(out, str):
            rows[q.query_id][name] = out  # "failed: ..." or "skipped: ..."
        else:
            rows[q.query_id][name] = len(out)
            found.extend(out)
    for row in rows.values():
        log(f"  {row['query_id']} {row['text']!r}: " + ", ".join(f"{k} {row.get(k)}" for k in sources))
    return rank(dedupe(found)), list(rows.values())
