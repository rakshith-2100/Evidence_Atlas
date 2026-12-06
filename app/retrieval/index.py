"""Search over a topic's document trees (architecture section 4, "small to big").

1. Each paragraph, table, figure caption and abstract is indexed as
   path + context_line + text.
2. BM25 (exact terms) and embeddings (meaning) each rank the nodes.
3. Reciprocal rank fusion merges the two lists.
4. A reranker orders the top 30; the caller gets the top k.
5. A cap per paper stops one paper filling the list.
The agent then expands from a hit to its neighbours, section or linked tables.

Everything is kept in memory: a topic has hundreds of nodes, not millions.
Embeddings are cached on disk by text hash, so re-indexing only embeds new text.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from app.tracing import Pool as ThreadPoolExecutor  # keeps worker calls in the command's trace
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.llm import LLM, RERANK_PER_QUERY
from app.schemas import Node
from app.text import normalize_for_match

SEARCHABLE = {"abstract", "paragraph", "table", "figure"}
RRF_K = 60
POOL = 30  # candidates from each ranker, and how many go to the reranker
EMBED_BATCH = 96  # Cohere's limit per request
MAX_EMBED_CHARS = 6_000
EMBED_CHUNK = 100  # passages embedded between cache saves
MAX_RERANK_CHARS = 4_000

_STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was were with
we our their which these those than then there been not but can also into such using used use via per""".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(normalize_for_match(text)) if t not in _STOP]


def index_text(node: Node, context_line: str = "") -> str:
    parts = [node.path, context_line, node.text]
    return "\n".join(p for p in parts if p)


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        if not self.avg:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            f = np.array([tf.get(t, 0) for tf in self.tf], dtype=float)
            out += idf * f * (self.k1 + 1) / (f + norm)
        return out


# ------------------------------------------------------------------ embeddings and rerank

class Embedder:
    """Cohere models take batches of texts; Titan takes one text per request (run in parallel)."""

    def __init__(self, llm: LLM, model_id: str | None = None, workers: int = 3):
        self.llm = llm
        self.model_id = model_id or llm.settings.model_for("embed")
        self.workers = workers

    def embed(self, texts: list[str], input_type: str) -> np.ndarray:
        texts = [t[:MAX_EMBED_CHARS] or "(empty)" for t in texts]
        if "titan-embed" in self.model_id:
            def one(t: str) -> list[float]:
                out = self.llm.invoke_json(self.model_id, {"inputText": t, "dimensions": 1024, "normalize": True},
                                           step="embed")
                return out["embedding"]
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                rows = list(pool.map(one, texts))
        else:
            rows = []
            for i in range(0, len(texts), EMBED_BATCH):
                batch = texts[i:i + EMBED_BATCH]
                out = self.llm.invoke_json(self.model_id, {"texts": batch, "input_type": input_type,
                                                           "embedding_types": ["float"]}, step="embed")
                emb = out.get("embeddings")
                if isinstance(emb, dict):
                    emb = emb.get("float")
                if not emb or len(emb) != len(batch):
                    raise ValueError(f"{self.model_id}: expected {len(batch)} embeddings, got {len(emb or [])}")
                rows.extend(emb)
        m = np.array(rows, dtype=np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


class Reranker:
    """Cohere Rerank through InvokeModel. After one failure (e.g. access denied) it turns itself off
    for the rest of the run and search uses the fused order."""

    def __init__(self, llm: LLM, model_id: str | None = None, log=print):
        self.llm = llm
        self.model_id = model_id or llm.settings.model_for("rerank")
        self.log = log
        self.disabled = self.model_id.lower() in ("", "none", "off")
        self.error = ""

    def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]:
        """(index into docs, relevance) best first."""
        if self.disabled:
            raise RuntimeError(f"reranker off: {self.error or 'not configured'}")
        if not docs:
            return []
        try:
            out = self.llm.invoke_json(
                self.model_id,
                {"query": query, "documents": [d[:MAX_RERANK_CHARS] for d in docs], "top_n": len(docs),
                 "api_version": 2},
                step="rerank", cost_usd=RERANK_PER_QUERY.get(self.model_id, 0.0))
        except Exception as e:
            first = not self.disabled
            self.disabled, self.error = True, str(e)[:200]
            if first:
                self.log(f"  reranker turned off for this run: {self.error}")
            raise
        return [(r["index"], float(r["relevance_score"])) for r in out["results"]]


# ------------------------------------------------------------------ the index

@dataclass
class Hit:
    node: Node
    score: float
    sources: str  # which rankers found it: "bm25", "vector", "bm25+vector"


class Index:
    def __init__(self, nodes: list[Node], context_lines: dict[str, str] | None = None,
                 vectors: np.ndarray | None = None, embedder: Embedder | None = None,
                 reranker: Reranker | None = None):
        self.nodes = [n for n in nodes if n.type in SEARCHABLE and n.text.strip()]
        self.context_lines = context_lines or {}
        self.texts = [index_text(n, self.context_lines.get(n.node_id, "")) for n in self.nodes]
        self.bm25 = BM25([tokenize(t) for t in self.texts])
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker
        if vectors is not None and len(vectors) != len(self.nodes):
            raise ValueError("one vector per searchable node is needed")

    # -------------------------------------------------------------- build / cache

    @classmethod
    def build(cls, nodes: list[Node], index_dir: Path, context_lines: dict[str, str] | None = None,
              embedder: Embedder | None = None, reranker: Reranker | None = None, log=print) -> "Index":
        idx = cls(nodes, context_lines, embedder=embedder, reranker=reranker)
        if embedder is not None:
            idx.vectors = load_or_embed(idx.texts, index_dir, embedder, log)
        return idx

    # -------------------------------------------------------------- search

    def _allowed(self, paper_id: str | None, node_type: str | None, exclude_papers: set[str]) -> np.ndarray:
        return np.array([(paper_id is None or n.paper_id == paper_id)
                         and (node_type is None or n.type == node_type)
                         and n.paper_id not in exclude_papers for n in self.nodes], dtype=bool)

    def search(self, query: str, paper_id: str | None = None, node_type: str | None = None, k: int = 5,
               per_paper: int = 2, exclude_papers: set[str] | frozenset = frozenset(),
               rerank: bool = True) -> list[Hit]:
        if not self.nodes or not query.strip():
            return []
        allowed = self._allowed(paper_id, node_type, set(exclude_papers))
        if not allowed.any():
            return []

        ranked: dict[str, list[int]] = {}
        bm = self.bm25.scores(tokenize(query))
        order = [i for i in np.argsort(-bm) if allowed[i] and bm[i] > 0][:POOL]
        ranked["bm25"] = order
        if self.vectors is not None and self.embedder is not None:
            q = self.embedder.embed([query], "search_query")[0]
            sims = self.vectors @ q
            ranked["vector"] = [i for i in np.argsort(-sims) if allowed[i]][:POOL]

        fused: dict[int, float] = {}
        found_by: dict[int, list[str]] = {}
        for name, order in ranked.items():
            for rank, i in enumerate(order):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
                found_by.setdefault(i, []).append(name)
        pool = sorted(fused, key=lambda i: -fused[i])[:POOL]

        scores = {i: fused[i] for i in pool}
        if rerank and self.reranker is not None and pool:
            try:
                order2 = self.reranker.rerank(query, [self.texts[i] for i in pool])
                scores = {pool[j]: s for j, s in order2}
                pool = [pool[j] for j, _ in order2]
            except Exception:  # a failed rerank falls back to the fused order
                pass

        hits: list[Hit] = []
        per: Counter = Counter()
        for i in pool:
            n = self.nodes[i]
            if paper_id is None and per[n.paper_id] >= per_paper:
                continue
            per[n.paper_id] += 1
            hits.append(Hit(node=n, score=round(scores.get(i, 0.0), 4), sources="+".join(found_by[i])))
            if len(hits) >= k:
                break
        return hits


def load_or_embed(texts: list[str], index_dir: Path, embedder: Embedder, log=print) -> np.ndarray:
    """Embed texts, reusing vectors cached under index_dir (keyed by model and text hash)."""
    slug = re.sub(r"[^a-z0-9]+", "-", embedder.model_id.lower())
    keys_path, vec_path = index_dir / f"vectors-{slug}.json", index_dir / f"vectors-{slug}.npy"
    cache: dict[str, np.ndarray] = {}
    if keys_path.exists() and vec_path.exists():
        keys = json.loads(keys_path.read_text(encoding="utf-8"))
        mat = np.load(vec_path)
        cache = {k: mat[i] for i, k in enumerate(keys)}
    want = [text_key(t) for t in texts]
    missing = [i for i, k in enumerate(want) if k not in cache]
    if missing:
        log(f"  embedding {len(missing)} passages with {embedder.model_id}")
        index_dir.mkdir(parents=True, exist_ok=True)
        # Saved chunk by chunk: a throttling failure late in a big corpus keeps the work already done.
        for start in range(0, len(missing), EMBED_CHUNK):
            part = missing[start:start + EMBED_CHUNK]
            for i, v in zip(part, embedder.embed([texts[i] for i in part], "search_document")):
                cache[want[i]] = v
            all_keys = list(cache)
            np.save(vec_path, np.stack([cache[k] for k in all_keys]))
            keys_path.write_text(json.dumps(all_keys), encoding="utf-8")
    return np.stack([cache[k] for k in want]) if want else np.zeros((0, 1), dtype=np.float32)
