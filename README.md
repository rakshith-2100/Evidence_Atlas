<div align="center">

# Evidence Atlas

**Ask a research question. Get an article written only from scientific papers, where every sentence leads back to an exact quote.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](#running-it)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)](#web-app-architecture)
[![React](https://img.shields.io/badge/React-frontend-61DAFB?logo=react&logoColor=black)](#web-app-architecture)
[![AWS Bedrock](https://img.shields.io/badge/AWS-Bedrock-FF9900?logo=amazonaws&logoColor=white)](#models-per-role)
[![LangChain Deep Agents](https://img.shields.io/badge/Deep%20Agents-LangGraph-1C3C3C?logo=langchain&logoColor=white)](#2--read-two-readers-and-a-routing-rule)
[![Tests](https://img.shields.io/badge/tests-176%20passing-2EA44F)](#running-it)

[**Live app**](https://137-23-55-128.sslip.io/) · [**Demo video**](#demo) · [**Architecture**](#system-overview) · [**Run it locally**](#running-it)

</div>

---

## Demo

<!-- DEMO_VIDEO -->

https://github.com/user-attachments/assets/51d77d5a-c160-4945-8687-dc7b4bbac218

*5:31 walkthrough: asking how recursive language models compare with long-context models, retrieval (RAG) and agents, then checking the article's numbers against the papers.*

## What it does

Evidence Atlas finds the papers itself, reads them in full rather than just their abstracts, and checks every claim twice: first each fact it pulls out of a paper, then each sentence it writes. The live app needs an account, which the admin approves.

| | |
|---|---|
| 🔎 **Finds** | Plans sub-questions, searches arXiv and OpenAlex, screens hundreds of abstracts, follows citations |
| 📖 **Reads** | Extracts claims with exact quotes from whole papers, not abstracts or snippets |
| ✅ **Checks** | A second model, from a different family, checks every claim, then every sentence, table cell and number |
| 💬 **Chats** | Ask follow-up questions, dig deeper with new papers, or rewrite the article. Every answer is checked too |

---

## Contents

- [Design principles](#design-principles)
- [System overview](#system-overview)
- [The pipeline, stage by stage](#the-pipeline-stage-by-stage)
- [Models per role](#models-per-role)
- [Data model and storage](#data-model-and-storage)
- [Chat with the article](#chat-with-the-article)
- [Web app architecture](#web-app-architecture)
- [Observability and cost control](#observability-and-cost-control)
- [Repository layout](#repository-layout)
- [Running it](#running-it)
- [Known limitations](#known-limitations)

---

## Design principles

The architecture follows four rules. Code enforces each one, so none relies on a prompt being obeyed.

1. **No claim without a quote.** Every extracted claim carries the exact passage and the ID of the paper node it came from. Code checks that the quote is in that node, word for word, ignoring only formatting. A claim whose quote isn't found is dropped.
2. **The checker is never the author.** The verifier comes from a different model family than the extractor and the writer. `Settings.check()` refuses to start if they share a family.
3. **Unsupported text doesn't survive.** Each sentence of the article is checked against only the claims it cites. A failing sentence goes back to the writer up to two times. If it still fails, it is cut and listed on a "cutting room floor" at the end of the page.
4. **Everything is traceable.** After writing, code walks every clickable path on the page and confirms it ends at a passage that is really in the paper. The paths are sentences, table cells, key numbers, figure captions, evidence-balance dots and gap-map dots.

---

## System overview

```mermaid
flowchart LR
    Q([Research question]) --> F

    subgraph F [1 · Find]
        direction TB
        P[Plan<br/>sub-questions + queries] --> S[Search<br/>arXiv · OpenAlex · Semantic Scholar]
        S --> SC[Screen abstracts<br/>2 stages, while searching]
        SC --> E[Expand<br/>citation chaining + replan]
        E --> R[Rerank per sub-question<br/>and select 4-12 papers]
    end

    F --> RD

    subgraph RD [2 · Read]
        direction TB
        RT{Routing rule}
        RT -- "≤ 12 papers,<br/>each ≤ 60k tokens" --> W[Whole-paper reader]
        RT -- "larger corpus" --> AG[Agentic RAG<br/>lead + collector per sub-question]
    end

    RD --> V

    subgraph V [3 · Verify]
        direction TB
        QC[Quote check<br/>code, word for word] --> CV[Claim verifier<br/>different model family]
    end

    V --> C[4 · Compare<br/>agreements · conflicts · gaps<br/>evidence balance · gap maps]
    C --> WR

    subgraph WR [5 · Write]
        direction TB
        CO[Concepts from the papers<br/>+ licensed figures] --> D[Design agent<br/>plans sections and blocks]
        D --> WT[Writer]
    end

    WR --> CK

    subgraph CK [6 · Check]
        direction TB
        SV[Sentence verifier<br/>+ rewrite loop] --> TR[Traceability walk<br/>every click ends at a quote]
    end

    CK --> PG([Article page]) --> CH([Chat: ask · dig deeper · rewrite])
```

Each stage writes its output as JSON in the run folder. A rerun skips the steps that are already done, and an interrupted build picks up where it stopped.

---

## The pipeline, stage by stage

### 1 · Find: planning, search, screening and selection
`app/planner.py`, `app/search.py`, `app/screen.py`, `app/facets.py`, `app/scout.py`, `scripts/phase3.py`

| Step | What happens | Why it is built this way |
|---|---|---|
| **Plan** | The question becomes 3-6 sub-questions. Each gets the fields an answer needs, short keyword queries, and the titles of papers it should cover. | Plain keyword search found 0-1 of 5 known papers on test topics. Asking for central papers by title fixed most of that. |
| **Search** | Every query goes to arXiv, OpenAlex and Semantic Scholar (with a key) in parallel, with pacing and retries for each host. Results are merged by arXiv ID, DOI or title, and cached. | Only the query text is sent, with a generic User-Agent. |
| **Screen** | Each title and abstract gets *keep / maybe / drop* with a reason. A cheap model screens first, then a stronger model rechecks keep and maybe, and code checks the quote taken from the abstract. Screening runs while search results are still arriving. | Streaming the screen took a search-and-screen run from about 10 minutes to about 2.5. |
| **Expand** | OpenAlex citation chaining from the best papers, a second round of queries, then a **replan**. The sub-questions are rewritten from what was actually found, and the papers are screened again against them. | The first plan tends to drift toward older methods. Replanning corrected it on test topics. |
| **Rerank and select** | The top ~240 papers are scored against each sub-question using their full abstracts. Selection takes papers from each sub-question in turn, so every one is covered. Only papers whose full text can be parsed are chosen. | Covering every sub-question beats taking the highest scores overall. |
| *Scouts* (optional) | Sub-agents search for anything the main search missed. | Off by default: they rarely found new papers. |

### 2 · Read: two readers and a routing rule
`app/read_whole.py`, `app/agent/deep.py`, `app/agent/tools.py`, `app/retrieval/`, `app/parse/`

Papers are parsed from arXiv HTML (with an ar5iv fallback) or PubMed Central XML into a **document tree**. Its nodes are sections, paragraphs, tables with cells, and figures with captions, and each node has a stable ID.

- **Whole-paper reader** (default): the extraction model sees each paper in full, as numbered blocks, and returns claims with node IDs and exact quotes.
- **Agentic RAG** (for large sets of papers): a lead agent built on Deep Agents keeps a to-do list. It sends each sub-question to its own *collector* sub-agent, which searches, reads and saves claims with tools. Retrieval is "small to big":
  - BM25 and Titan embeddings over each paragraph, table and caption, together with its path and a context line;
  - fused by reciprocal rank;
  - reranked, with a cap per paper.

  Chart readings from a vision model are stored as labelled estimates, never as quotes.
- **Routing rule:** whole-paper reading if there are at most 12 papers, each at most 60k tokens; otherwise the agent. On a test topic, whole-paper reading found 143 supported claims in about 6 minutes for $0.19. The agent found 22 in about 20 minutes. So the agent is kept for sets of papers too large to read whole.

### 3 · Verify: two independent checks per claim
`app/verify/quote_check.py`, `app/verify/claim_verifier.py`

1. **Quote check (code):** the quote must be in the cited node. Matching ignores only spacing, case, hyphenation, curly quotes, dash variants and ligatures, and every word must match. A quote with "…" passes if each part appears in order. Table values are checked against their cells.
2. **Claim verifier (model):** a model from a *different family* sees the claim, the quoted passages, the text around them and the abstract. It never sees the extractor's prompt or reasoning, and it can't create claims. Its verdict is *supported* (kept), *partial*, or *unsupported* (dropped).

### 4 · Compare: agreements, conflicts and gaps
`app/compare.py`, `app/evidence.py`

- Verified claims are grouped by sub-question into agreements, conflicts and gaps. Code drops any claim ID that isn't a kept claim of that question.
- The **evidence balance** gives each paper's stance (supports, mixed or against) on a position.
- **Gap maps** are two-dimension grids, such as method × benchmark, showing where no study exists.
- The sentence verifier checks every stance and every cell placement. A map with more than a third of its placements rejected is dropped.

### 5 · Write: concepts, design, then writing
`app/concepts.py`, `app/figures.py`, `app/licence.py`, `app/design.py`, `app/write.py`, `app/render/`

- **Concepts:** the terms a non-specialist needs are explained *only* from the papers' own background and method passages. The writer may not use outside knowledge.
- **Figures:** a figure is shown only if its licence allows it (CC BY, BY-SA, CC0 or public domain). Otherwise the page gives the caption and a link.
- **Design agent:** plans the article before it is written. It chooses the sections and, for each one, the blocks: paragraph, concepts, figure, table, key number, debate or gaps, and the claim IDs each block may use.
- **Writer:** writes to that plan. Code checks that tables don't shift columns and that every block cites claims it was allowed to use.

### 6 · Check: sentence verifier and traceability
`app/verify/sentence_verifier.py`, `app/traceability.py`

- Every sentence of the summary and the article is checked against only the claims it cites. Unsupported sentences are rewritten at most twice, then cut and listed.
- The **traceability walk** follows each clickable path to its claim, then to the evidence node, then to the passage in the parsed paper. The result is reported as, for example, "116/116 traced".

---

## Models per role

All models run on **AWS Bedrock**. Each role can be overridden with `MODEL_<ROLE>` in `.env`. The defaults below were chosen with bake-offs on test topics.

| Role | Default | Used for |
|---|---|---|
| `screen` | Amazon Nova Micro | first-pass abstract screening |
| `summary` | gpt-oss-20b | short summaries |
| `agent` | DeepSeek V3.2 | planning, whole-paper extraction, comparing |
| `collector` | gpt-oss-120b | agentic RAG collectors (about a quarter of the cost of DeepSeek, with similar recall) |
| `verify` | Qwen3-Next 80B | claim verifier, sentence verifier, second screening stage |
| `write` | GLM-5 | design agent and writer (won the writer bake-off) |
| `vision` | Amazon Nova Lite | reading figures (labelled estimates) |
| `embed` | Titan Text Embeddings v2 | hybrid retrieval |
| `rerank` | Cohere Rerank 3.5 | retrieval rerank; switches itself off if unavailable |

The verifier (Qwen) is a different family from the extractor (DeepSeek), the collector (gpt-oss) and the writer (GLM), and the configuration enforces this.

---

## Data model and storage

```
data/
├── user_topics/<topic>/topic.json    question, audience, sub-questions (topics made in the web app)
├── topics/<topic>/
│   ├── search/                        candidates, screening decisions, selection, search cost
│   └── runs/
│       ├── <id>-whole-paper/          extraction run (per-paper results cached, retryable)
│       ├── <id>-agentic/              extraction run from the agent reader
│       └── <id>-page/                 one JSON file per step:
│           ├── claims.json            claims with quotes, node IDs and verifier verdicts
│           ├── groups.json · gaps.json · evidence.json · concepts.json · figures.json
│           ├── plan.json              the design agent's layout
│           ├── article.json           the article (blocks + claim IDs)
│           ├── sentence_checks.json · final_checks.json · cut.json
│           ├── receipt.json           counts, pass rates, models, cost
│           ├── trace.json             result of the traceability walk
│           └── page.html              the rendered page
├── raw/                               cache of fetched papers, metadata and licences
├── usage.jsonl                        every model call: tokens and cost
└── atlas.db                           web app database (users, research items, jobs, usage)
```

The core types (`app/schemas.py`, Pydantic) are **Paper → Node → Claim (quote + node IDs + status) → Article block (claim IDs)**. A claim run is reused only if all its kept claims still trace to the current set of papers.

---

## Chat with the article

`app/chat.py`, `scripts/chat.py`

Each message is routed to one action:

- **Question:** answered from the kept claims and concept explanations. Every sentence of the answer cites claims and passes the sentence verifier. If the claims fall short, it searches the papers' own passages. If those fall short too, it *offers* to search for new papers and does so only if you say yes.
- **Rewrite:** changes the style or audience, edits a section, shifts the focus, or adds an answer to the article. Each rewrite makes a new version of the article, with undo, and is traced again.

---

## Web app architecture

```mermaid
flowchart LR
    B[Browser<br/>React + Vite + TypeScript] -- "/api (session cookie,<br/>X-Atlas header, polling)" --> API

    subgraph SRV [FastAPI server]
        API[HTTP API<br/>server/main.py] --> AU[Accounts<br/>sign-up, email confirm,<br/>admin approval]
        API --> JR[Job runner<br/>server/jobs.py]
        API --> VW[Views<br/>evidence brief, chat, page]
    end

    JR -- "one subprocess per job" --> WK[Worker<br/>build · chat · restore]
    WK -- "progress lines" --> JR
    WK --> PL[Pipeline + chat<br/>app/]
    PL --> BR[(AWS Bedrock)]
    PL --> FS[(Run folders<br/>data/topics)]
    JR --> DB[(SQLite<br/>users · research · jobs · usage)]
    VW --> FS
```

- **Layout:** past research on the left, the evidence summary and chat in the middle, the article on the right. Usage, settings and users are at the bottom left.
- **Jobs:** every build, chat turn and restore runs in its own worker process. Its output lines go into the database, and the UI polls them as progress.
  - Only one job runs at a time per research item.
  - At most `ATLAS_MAX_BUILDS` builds run at once, because Bedrock throttles parallel long calls.
  - Jobs cut off by a server restart are marked *interrupted* and can be resumed.
- **Accounts:**
  - Sign-up, then email confirmation, then the admin approves the account.
  - Each user sees only their own research and has a daily spending limit.
  - Each build also has its own spending cap.
  - Requests that change something must carry an `X-Atlas` header, as protection against cross-site requests.
- **Deployment:** a small Linux VM running the app under systemd behind Caddy (automatic HTTPS), with a nightly backup of `data/`.

---

## Observability and cost control

- **LangSmith tracing** (optional): every pipeline step and agent turn is traced when `LANGSMITH_TRACING` and `LANGSMITH_API_KEY` are set.
- **Usage log:** every model call records its tokens and cost. Each run's `receipt.json` totals them, and the UI shows the cost of each article.
- **Reliability:** long Bedrock calls are streamed, with a 600-second limit on each call and retries when a stream breaks. Extractions are cached for each paper, so a failure costs one paper, not the whole run.
- **Typical build:** 10-25 minutes and $0.30-0.60 in model calls. For example, the demo run used 424 papers found, 8 read in full, and 122 of 140 claims kept, with 116/116 items traced, for $0.47.

---

## Repository layout

```
app/                 the pipeline
  parse/             arXiv HTML / PMC XML -> document trees
  retrieval/         BM25 + embeddings + RRF + rerank index
  agent/             Deep Agents lead + collectors, tools
  verify/            quote check, claim verifier, sentence verifier
  prompts/           every prompt as a Markdown file
  skills/            skills the collectors can load (tables, figures, limitations, counter-evidence)
  design_skills/     the article-design skill for the design agent
  render/            Jinja article template
scripts/             command-line entry points, one per pipeline phase, plus chat
server/              FastAPI app, accounts, job runner, worker, SQLite
web/                 React frontend
eval/                evaluation topics and gold sets
tests/               pytest suite (176 tests, no network calls)
```

---

## Running it

**Requirements:** Python 3.11+, Node 18+, and an AWS account with Bedrock access to the models above.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env            # add AWS keys; optional OpenAlex / LangSmith keys
pytest -q                       # 176 tests, no network
```

**Command line** (a topic folder holds `topic.json`):

```bash
python -m scripts.phase3 run <topic>            # plan, search, screen, select
python -m scripts.phase5 run <topic> --search   # the full pipeline -> article page
python -m scripts.phase5 trace <topic>          # re-run the traceability walk
python -m scripts.chat <topic>                  # chat with the article locally
```

**Web app:**

```bash
cd web && npm install && npm run build && cd ..
python -m server                                # http://localhost:8000
```

---

## Known limitations

- **LaTeX in arXiv text:** parsed arXiv text can keep LaTeX escapes such as `28.4\%`, so a correct quote written with a plain `%` fails the word-for-word check. In the demo run, this dropped one paper's head-to-head results table.
- **Transition sentences:** linking sentences without numbers can occasionally carry outside knowledge past the sentence verifier.
- **Semantic Scholar** is skipped without an API key. Search then relies on arXiv and OpenAlex.
- **Gold sets:** the gold sets in `eval/` are placeholders for testing the pipeline, not hand-labelled benchmarks.
