"""Scout sub-agents (search v2, step 2).

After re-planning, one scout per sub-question searches for papers the wide scan missed. Each scout
is a small tool loop (Bedrock Converse tool use) over fast OpenAlex calls:

  search_papers(query)    keyword search
  citing_papers(ref)      papers that cite a paper, most cited first (newer follow-up work)
  references(ref)         papers a paper cites, most cited first (foundational work)
  read_abstract(ref)      the full abstract
  shortlist(ref, quote, reason)   keep a paper; the quote must appear in its abstract
  finish(note)

Scouts run in parallel. Each stops on its own when it saturates: two discovery calls in a row that
return no paper the run has not already seen (Undermind-style). A turn budget caps the rest.
Shortlisted papers join the candidates as `keep` and are scored by the reranker like the others.
"""
from __future__ import annotations

import json
import threading

from pydantic import BaseModel, Field

from app.llm import LLM, tool_spec
from app.parse.fetch import QuotaExceeded
from app.prompts import load_prompt
from app.schemas import SubQuestion
from app.screen import near_verbatim
from app.search import Candidate, SearchCache, _get_with_backoff, norm_title, parse_openalex, search_openalex, OPENALEX_SELECT
from app.tracing import Pool as ThreadPoolExecutor

SYSTEM = load_prompt("scout")
MAX_TURNS = 12
SATURATION = 2       # discovery calls in a row with nothing new
LIST_SIZE = 10
SNIPPET = 220
NOTABLE_CITATIONS = 30


class SearchArgs(BaseModel):
    query: str = Field(description="keywords, as you would type them into a paper search engine")


class RefArgs(BaseModel):
    ref: str = Field(description="a paper reference shown in a result, e.g. S4")


class ShortlistArgs(BaseModel):
    ref: str
    quote: str = Field(description="words copied exactly from the paper's abstract that show it answers the sub-question")
    reason: str = Field(description="one line: what the paper contributes to the sub-question")


class FinishArgs(BaseModel):
    note: str = Field(default="", description="what you found and what seems to be missing, one or two lines")


TOOLS = [
    tool_spec("search_papers", "Search OpenAlex for papers.", SearchArgs),
    tool_spec("citing_papers", "Papers that cite this paper, most cited first: finds newer follow-up work.", RefArgs),
    tool_spec("references", "Papers this paper cites, most cited first: finds the foundational work.", RefArgs),
    tool_spec("read_abstract", "The paper's full abstract.", RefArgs),
    tool_spec("shortlist", "Keep a paper that answers the sub-question.", ShortlistArgs),
    tool_spec("finish", "Stop searching.", FinishArgs),
]


def _keys(c: Candidate) -> set[str]:
    out = {f"t:{norm_title(c.title)}"}
    for prefix, v in (("a", c.arxiv_id), ("d", c.doi), ("w", c.openalex_id)):
        if v:
            out.add(f"{prefix}:{v}")
    return out


class Seen:
    """Papers the run has seen, shared by all scouts (thread-safe)."""

    def __init__(self, cands: list[Candidate]):
        self.lock = threading.Lock()
        self.keys: set[str] = set()
        for c in cands:
            self.keys |= _keys(c)

    def add(self, c: Candidate) -> bool:
        """True if c is new to the run."""
        ks = _keys(c)
        with self.lock:
            new = not (ks & self.keys)
            self.keys |= ks
            return new


def openalex_links(wid: str, direction: str, cache: SearchCache, api_key: str | None) -> list[Candidate]:
    """direction 'cites' = papers citing wid; 'cited_by' = papers wid cites. Most cited first."""
    params = {"filter": f"{direction}:{wid}", "sort": "cited_by_count:desc", "per-page": LIST_SIZE,
              "select": OPENALEX_SELECT}
    if api_key:
        params["api_key"] = api_key
    text = cache.get("openalex", f"links|{direction}|{wid}",
                     lambda: _get_with_backoff("https://api.openalex.org/works", "openalex", params))
    return parse_openalex(text)


class Scout:
    def __init__(self, llm: LLM, topic: str, question: SubQuestion, seen: Seen, cache: SearchCache,
                 api_key: str | None = None, max_turns: int = MAX_TURNS):
        self.llm, self.topic, self.q, self.seen = llm, topic, question, seen
        self.cache, self.api_key, self.max_turns = cache, api_key, max_turns
        self.papers: dict[str, Candidate] = {}   # ref -> candidate
        self.by_key: dict[str, str] = {}         # candidate key -> ref
        self.picked: dict[str, Candidate] = {}
        self.dry = 0                             # discovery calls in a row with nothing new
        self.log: list[str] = []
        self.note = ""
        self.done = False

    # -------------------------------------------------------- tools

    def _show(self, cands: list[Candidate]) -> str:
        lines, new = [], 0
        for c in cands[:LIST_SIZE]:
            ref = self.by_key.get(c.key)
            if ref is None:
                ref = f"S{len(self.papers) + 1}"
                self.papers[ref] = c
                self.by_key[c.key] = ref
            is_new = self.seen.add(c)
            # Saturation counts only notable new papers: a search engine always returns some unseen,
            # obscure ones, so counting every unseen paper never let a scout stop.
            new += is_new and (c.citations or 0) >= NOTABLE_CITATIONS
            mark = "" if is_new else " [already found]"
            cites = f", {c.citations} citations" if c.citations is not None else ""
            snippet = " ".join(c.abstract.split())[:SNIPPET] or "(no abstract)"
            lines.append(f"{ref} | {c.title} ({c.year or 'n.d.'}{cites}){mark}\n    {snippet}")
        self.dry = 0 if new else self.dry + 1
        head = f"{len(lines)} papers, {new} notable ones (>= {NOTABLE_CITATIONS} citations) not found before."
        if self.dry >= SATURATION:
            head += (" Your last searches found nothing new: the area looks saturated. "
                     "Shortlist what answers the sub-question, then finish.")
        return head + "\n" + "\n".join(lines) if lines else "No papers found."

    def _paper(self, ref: str) -> Candidate:
        c = self.papers.get(ref.strip().upper())
        if c is None:  # models sometimes pass the title instead of the ref
            want = norm_title(ref)
            c = next((p for p in self.papers.values() if want and norm_title(p.title).startswith(want[:60])), None)
        if c is None:
            raise ValueError(f"unknown ref {ref!r}: use a ref shown in a result, like S1")
        return c

    def run_tool(self, name: str, args: dict) -> str:
        if name == "search_papers":
            a = SearchArgs.model_validate(args)
            return self._show(search_openalex(a.query, self.cache, self.api_key))
        if name in ("citing_papers", "references"):
            c = self._paper(RefArgs.model_validate(args).ref)
            if not c.openalex_id:
                return "This paper has no OpenAlex record, so its citations cannot be followed."
            return self._show(openalex_links(c.openalex_id, "cites" if name == "citing_papers" else "cited_by",
                                             self.cache, self.api_key))
        if name == "read_abstract":
            c = self._paper(RefArgs.model_validate(args).ref)
            return c.abstract or "(no abstract available)"
        if name == "shortlist":
            a = ShortlistArgs.model_validate(args)
            c = self._paper(a.ref)
            if not c.abstract.strip():
                return "Not shortlisted: this paper has no abstract to check against."
            if not near_verbatim(a.quote, c.abstract):
                return "Not shortlisted: the quote is not in the abstract. Copy words exactly (read_abstract)."
            self.picked[c.key] = c.model_copy(update={
                "screen_label": "keep", "screen_reason": f"scout {self.q.question_id}: {a.reason}"[:300],
                "question_ids": [self.q.question_id], "query_ids": [f"scout-{self.q.question_id}"]})
            return f"Shortlisted {a.ref} ({len(self.picked)} so far)."
        if name == "finish":
            self.note = FinishArgs.model_validate(args).note
            self.done = True
            return "Done."
        raise ValueError(f"unknown tool {name}")

    # -------------------------------------------------------- loop

    def run(self) -> list[Candidate]:
        messages = [{"role": "user", "content": [{"text": (
            f"Topic: {self.topic}\nYour sub-question ({self.q.question_id}): {self.q.text}\n\n"
            f"You have at most {self.max_turns} turns. Start searching.")}]}]
        for turn in range(self.max_turns):
            r = self.llm.call("collector", SYSTEM, messages, tools=TOOLS, max_tokens=1_500,
                              step="scout")
            # Reasoning blocks are not needed in the history and some models reject them on input.
            content = [b for b in r.message.get("content", []) if "reasoningContent" not in b]
            messages.append({"role": "assistant", "content": content or [{"text": "(thinking)"}]})
            if not r.tool_uses:
                if turn == 0 or not self.picked:
                    messages.append({"role": "user", "content": [{"text": "Use the tools: search, then shortlist."}]})
                    continue
                break
            results = []
            for tu in r.tool_uses:
                try:
                    out = self.run_tool(tu["name"], tu.get("input") or {})
                except QuotaExceeded:
                    raise  # the search tool is gone for today: stop instead of letting the model retry
                except Exception as e:  # a bad call is reported back so the model can fix it
                    out = f"Error: {str(e)[:200]}"
                self.log.append(f"{tu['name']}({json.dumps(tu.get('input') or {})[:80]}) -> {out.splitlines()[0][:80]}")
                results.append({"toolResult": {"toolUseId": tu["toolUseId"], "content": [{"text": out}]}})
            left = self.max_turns - turn - 1
            if left == 2 and not self.done:
                results.append({"text": "2 turns left: shortlist the papers that answer the sub-question, then finish."})
            messages.append({"role": "user", "content": results})
            if self.done or self.dry >= SATURATION + 1:
                break
        return list(self.picked.values())


def scout_all(llm: LLM, topic: str, questions: list[SubQuestion], cands: list[Candidate], cache: SearchCache,
              api_key: str | None = None, log=print) -> tuple[list[Candidate], list[dict]]:
    """Run one scout per sub-question in parallel. Returns (shortlisted papers, per-scout report)."""
    seen = Seen(cands)
    scouts = [Scout(llm, topic, q, seen, cache, api_key) for q in questions]

    def go(s: Scout) -> list[Candidate]:
        try:
            return s.run()
        except Exception as e:
            s.note = f"failed: {str(e)[:150]}"
            return list(s.picked.values())

    with ThreadPoolExecutor(max_workers=len(scouts)) as ex:
        found = list(ex.map(go, scouts))
    report = []
    for s, f in zip(scouts, found):
        new = sum(1 for c in f if c.key not in {x.key for x in cands})
        log(f"  {s.q.question_id}: {len(s.log)} tool calls, shortlisted {len(f)} ({new} new)"
            + (" - saturated" if s.dry >= SATURATION else "") + (f"; {s.note[:120]}" if s.note else ""))
        report.append({"question_id": s.q.question_id, "calls": s.log, "shortlisted": [c.title for c in f],
                       "note": s.note, "saturated": s.dry >= SATURATION})
    return [c for f in found for c in f], report
