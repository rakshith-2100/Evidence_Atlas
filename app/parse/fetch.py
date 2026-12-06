"""Download papers (cached in data/raw). Sends only paper IDs, nothing personal."""
from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

USER_AGENT = "evidence-atlas/0.1 (research tool)"
_last_request: dict[str, float] = {}
# Seconds between requests, per host, per the providers' guidance. Each host has its own pacing, so a
# slow host (the arXiv API asks for 3 s) never holds up the others; work on different hosts overlaps.
_MIN_GAP = {
    "arxiv": 3.0,      # export.arxiv.org API (search and metadata)
    "arxiv_web": 1.0,  # arxiv.org/html pages and figure images
    "ar5iv": 1.0,      # ar5iv.labs.arxiv.org (HTML for papers arxiv.org/html lacks)
    "ncbi": 0.4,
    "s2": 1.1,
    "openalex": 0.12,  # OpenAlex allows 10 requests a second
}
_host_locks: dict[str, threading.Lock] = {h: threading.Lock() for h in _MIN_GAP}
_RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_WAIT = 60  # a Retry-After longer than this is a used-up quota: fail instead of waiting


class FetchError(RuntimeError):
    pass


class QuotaExceeded(FetchError):
    """The provider's daily budget is used up; retrying today will not help."""


def _get(url: str, host: str, params: dict | None = None, headers: dict | None = None) -> requests.Response:
    with _host_locks[host]:  # one request at a time per host, with the minimum gap
        wait = _MIN_GAP[host] - (time.monotonic() - _last_request.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        try:
            resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT, **(headers or {})},
                                timeout=60)
        finally:
            _last_request[host] = time.monotonic()
    return resp


def get_retry(url: str, host: str, params: dict | None = None, headers: dict | None = None,
              tries: int = 4) -> requests.Response:
    """GET with backoff on rate limits and server errors ("429 Too Many Requests" made selection skip
    papers before). Honours Retry-After when given. Connection errors are retried too."""
    last = ""
    for attempt in range(tries):
        try:
            resp = _get(url, host, params, headers)
        except requests.RequestException as e:
            last = f"{type(e).__name__}"
            time.sleep(min(2 ** (attempt + 1), 20))
            continue
        if resp.status_code not in _RETRY_STATUS:
            return resp
        last = f"HTTP {resp.status_code}"
        retry_after = resp.headers.get("Retry-After", "")
        if retry_after.isdigit() and int(retry_after) > MAX_RETRY_WAIT:
            # A daily quota, not a burst limit (OpenAlex's keyless budget says "retry in 16 hours"):
            # waiting cannot help, so fail now instead of stalling every request.
            raise QuotaExceeded(f"{host}: daily quota used up (resets in {int(retry_after) / 3600:.1f} h)")
        time.sleep(min(float(retry_after), 30) if retry_after.isdigit() else min(2 ** (attempt + 1), 20))
    raise FetchError(f"{host}: {last} after {tries} tries")


def normalize_arxiv_id(arxiv_id: str) -> str:
    arxiv_id = arxiv_id.strip()
    arxiv_id = re.sub(r"^(arxiv:|https?://arxiv\.org/(abs|html|pdf)/)", "", arxiv_id, flags=re.I)
    return arxiv_id.removesuffix(".pdf")


def fetch_arxiv(arxiv_id: str, raw_dir: Path, meta: dict | None = None) -> tuple[Path, dict]:
    """HTML full text plus metadata. `meta` (authors, year, doi, abstract, venue, publication_status),
    when the caller already has it from search, saves a request to the slow arXiv API."""
    arxiv_id = normalize_arxiv_id(arxiv_id)
    safe = arxiv_id.replace("/", "_")
    html_path = raw_dir / f"arxiv_{safe}.html"
    meta_path = raw_dir / f"arxiv_{safe}.atom.xml"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not html_path.exists():
        resp = get_retry(f"https://arxiv.org/html/{arxiv_id}", "arxiv_web")
        if resp.status_code != 200 or "ltx_document" not in resp.text:
            # ar5iv (arXiv's own LaTeXML mirror) has HTML for many papers arxiv.org/html does not serve.
            resp = get_retry(f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}", "ar5iv")
            if resp.status_code != 200 or "ltx_document" not in resp.text:
                raise FetchError(f"arXiv {arxiv_id}: no HTML version on arXiv or ar5iv (PDF parsing is not built yet)")
        html_path.write_text(resp.text, encoding="utf-8")

    if meta_path.exists():
        return html_path, _parse_arxiv_atom(meta_path.read_bytes())
    if meta is not None:
        return html_path, meta
    resp = get_retry("https://export.arxiv.org/api/query", "arxiv", {"id_list": arxiv_id})
    resp.raise_for_status()
    meta_path.write_bytes(resp.content)
    return html_path, _parse_arxiv_atom(meta_path.read_bytes())


def _parse_arxiv_atom(data: bytes) -> dict:
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    entry = ET.fromstring(data).find("a:entry", ns)
    if entry is None:
        return {}
    published = entry.findtext("a:published", default="", namespaces=ns)
    doi = entry.findtext("arxiv:doi", default=None, namespaces=ns)
    journal = entry.findtext("arxiv:journal_ref", default=None, namespaces=ns)
    return {
        "authors": [a.findtext("a:name", default="", namespaces=ns) for a in entry.findall("a:author", ns)],
        "year": int(published[:4]) if published[:4].isdigit() else None,
        "doi": doi,
        "abstract": " ".join((entry.findtext("a:summary", default="", namespaces=ns)).split()),
        "venue": journal,
        # A DOI or journal reference suggests publication; otherwise treat as a preprint.
        "publication_status": "peer_reviewed" if (doi or journal) else "preprint",
    }


IMAGE_FORMATS = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".gif": "gif", ".webp": "webp"}


def fetch_image(url: str, raw_dir: Path) -> tuple[bytes, str]:
    """A figure image (cached in raw_dir/figures) and its format for the vision model.
    Only arXiv HTML images are fetched; other hosts are refused."""
    if not url.startswith(("https://arxiv.org/", "https://ar5iv.labs.arxiv.org/")):
        raise FetchError(f"not fetching images from {url.split('/')[2] if '//' in url else url}")
    ext = Path(url.split("?")[0]).suffix.lower()
    fmt = IMAGE_FORMATS.get(ext)
    if fmt is None:
        raise FetchError(f"image format {ext or '(none)'} is not supported by the vision model")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", url.removeprefix("https://arxiv.org/html/")
                  .removeprefix("https://ar5iv.labs.arxiv.org/"))
    path = raw_dir / "figures" / safe
    if not path.exists():
        resp = get_retry(url, "ar5iv" if url.startswith("https://ar5iv.") else "arxiv_web")
        resp.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    return path.read_bytes(), fmt


def normalize_pmcid(pmcid: str) -> str:
    pmcid = pmcid.strip().upper()
    return pmcid if pmcid.startswith("PMC") else f"PMC{pmcid}"


def fetch_pmc(pmcid: str, raw_dir: Path) -> Path:
    pmcid = normalize_pmcid(pmcid)
    path = raw_dir / f"pmc_{pmcid}.xml"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        resp = get_retry("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", "ncbi",
                    {"db": "pmc", "id": pmcid})
        resp.raise_for_status()
        if b"<article" not in resp.content:
            raise FetchError(f"{pmcid}: no article returned")
        path.write_bytes(resp.content)
    return path
