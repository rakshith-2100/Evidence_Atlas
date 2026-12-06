"""Citation chaining (backward snowballing), through OpenAlex.

Keyword search ranks by word match, so the papers a field is built on get buried under
thousands of newer papers that use the same words. People doing systematic reviews find
them by reading the reference lists of the relevant papers they already have: a paper
that most of them cite is central.

  1. seeds: the papers screening kept
  2. their reference lists, from OpenAlex (free, no key; only paper IDs are sent)
  3. count how many seeds cite each referenced paper
  4. papers cited by enough seeds, and not already candidates, become new candidates
     (they still go through screening like any other)

The counts also mark already-found candidates as central (Candidate.cited_in_set),
which ranking and selection use.
"""
from __future__ import annotations

import json
import math
from collections import Counter

from app.search import (OPENALEX_SELECT, Candidate, SearchCache, _get_with_backoff, norm_title,
                        parse_openalex)

BATCH = 50          # OpenAlex OR-filter values per request
MAX_SEEDS = 80
MAX_NEW = 40
MIN_SHARE = 0.05    # cited by at least 5% of seeds (and at least MIN_COUNT)
MIN_COUNT = 2


def _keys(c: Candidate) -> set[str]:
    out = {f"t:{norm_title(c.title)}"}
    if c.arxiv_id:
        out.add(f"a:{c.arxiv_id}")
    if c.doi:
        out.add(f"d:{c.doi}")
    if c.openalex_id:
        out.add(f"w:{c.openalex_id}")
    return out


def _works(cache: SearchCache, filter_expr: str, select: str, api_key: str | None) -> list[dict]:
    params = {"filter": filter_expr, "per-page": 200, "select": select}
    if api_key:
        params["api_key"] = api_key
    text = cache.get("openalex", f"works|{filter_expr}|{select}",
                     lambda: _get_with_backoff("https://api.openalex.org/works", "openalex", params))
    return json.loads(text).get("results", []) or []


def resolve_references(seeds: list[Candidate], cache: SearchCache, api_key: str | None,
                       log=print) -> dict[str, tuple[str, list[str]]]:
    """{seed key: (openalex id, [referenced openalex ids])} for the seeds OpenAlex knows."""
    select = OPENALEX_SELECT + ",referenced_works"
    by_wid = [s for s in seeds if s.openalex_id]
    by_doi = [s for s in seeds if not s.openalex_id and (s.doi or s.arxiv_id)]
    records: list[dict] = []
    for i in range(0, len(by_wid), BATCH):
        records += _works(cache, "openalex:" + "|".join(s.openalex_id for s in by_wid[i:i + BATCH]), select, api_key)
    dois = [s.doi or f"10.48550/arxiv.{s.arxiv_id}" for s in by_doi]
    for i in range(0, len(dois), BATCH):
        records += _works(cache, "doi:" + "|".join(dois[i:i + BATCH]), select, api_key)

    # Match records back to seeds by any shared key: OpenAlex may return a merged record whose DOI
    # differs from the arXiv DOI asked for (e.g. the conference version), so DOIs alone are not enough.
    index: dict[str, Candidate] = {}
    for s in seeds:
        for k in _keys(s):
            index.setdefault(k, s)
    out: dict[str, tuple[str, list[str]]] = {}
    for rec in records:
        parsed = parse_openalex(json.dumps({"results": [rec]}))
        if not parsed:
            continue
        seed = next((index[k] for k in _keys(parsed[0]) if k in index), None)
        if seed is None or seed.key in out:
            continue
        refs = [r.rsplit("/", 1)[-1] for r in rec.get("referenced_works") or []]
        out[seed.key] = (parsed[0].openalex_id or "", refs)
    log(f"  reference lists for {len(out)}/{len(seeds)} kept papers")
    return out


def chain(cands: list[Candidate], cache: SearchCache, api_key: str | None = None,
          log=print) -> tuple[list[Candidate], list[Candidate], dict]:
    """Returns (all old candidates with openalex_id/cited_in_set filled, new candidates, report)."""
    seeds = [c for c in cands if c.screen_label == "keep"][:MAX_SEEDS]
    if not seeds:
        return cands, [], {"seeds": 0}
    refs = resolve_references(seeds, cache, api_key, log=log)
    seed_wid = {key: wid for key, (wid, _) in refs.items()}
    counts: Counter = Counter()
    for _, (wid, rs) in refs.items():
        counts.update(set(rs) - {wid})

    # Existing candidates: fill in the OpenAlex ID found for seeds, then their in-set citations.
    updated = []
    for c in cands:
        wid = c.openalex_id or seed_wid.get(c.key)
        updated.append(c.model_copy(update={"openalex_id": wid, "cited_in_set": counts.get(wid, 0) if wid else 0}))
    known_wids = {c.openalex_id for c in updated if c.openalex_id}

    need = max(MIN_COUNT, math.ceil(MIN_SHARE * len(refs)))
    wanted = [(wid, n) for wid, n in counts.most_common() if n >= need and wid not in known_wids][:MAX_NEW]
    records: list[dict] = []
    for i in range(0, len(wanted), BATCH):
        records += _works(cache, "openalex:" + "|".join(w for w, _ in wanted[i:i + BATCH]), OPENALEX_SELECT, api_key)
    n_by_wid = dict(wanted)
    old_index = {k: i for i, c in enumerate(updated) for k in _keys(c)}
    new: list[Candidate] = []
    for c in parse_openalex(json.dumps({"results": records})):
        if c.openalex_id not in n_by_wid:
            continue
        hit = next((old_index[k] for k in _keys(c) if k in old_index), None)
        if hit is not None:  # already a candidate (found without an OpenAlex ID): mark it central
            o = updated[hit]
            updated[hit] = o.model_copy(update={"openalex_id": o.openalex_id or c.openalex_id,
                                                "cited_in_set": max(o.cited_in_set, n_by_wid[c.openalex_id])})
            continue
        new.append(c.model_copy(update={"cited_in_set": n_by_wid[c.openalex_id], "query_ids": ["chain"],
                                        "sources": ["openalex-references"]}))
    report = {"seeds": len(seeds), "with_references": len(refs), "min_citing_seeds": need,
              "new": len(new), "top_cited": [{"openalex_id": w, "cited_by_seeds": n} for w, n in counts.most_common(15)]}
    log(f"  {len(new)} new papers cited by at least {need} kept papers")
    return updated, new, report
