"""Core records. Claims are the source of truth (principle 1).

Node IDs look like "P07/results/p20": they start with the paper ID, which lets
code check that a claim's evidence really comes from the claim's paper.
"""
from __future__ import annotations

from typing import Annotated, Literal, Self, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- papers

PaperSource = Literal["arxiv", "semantic_scholar", "openalex", "pmc", "manual"]
PublicationStatus = Literal["peer_reviewed", "preprint", "unknown"]
ScreenLabel = Literal["keep", "maybe", "drop"]
ParseQuality = Literal["good", "partial", "poor", "not_parsed"]


class Paper(Record):
    paper_id: str = Field(pattern=r"^P\d+$")
    title: str
    authors: list[str] = []
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    url: str | None = None
    abstract: str = ""
    source: PaperSource = "manual"
    license: str | None = None
    publication_status: PublicationStatus = "unknown"
    study_type: str | None = None
    screen_label: ScreenLabel | None = None
    screen_reason: str = ""
    parse_quality: ParseQuality = "not_parsed"


# ---------------------------------------------------------------- document tree

NodeType = Literal["abstract", "section", "paragraph", "table", "figure", "caption"]


class TableData(Record):
    caption: str = ""
    headers: list[str] = []
    rows: list[list[str]] = []
    footnotes: list[str] = []


class Node(Record):
    node_id: str
    paper_id: str
    type: NodeType
    path: str = ""
    page: int | None = None
    text: str = ""  # original text, never rewritten. The only quotable field.
    context_line: str = ""  # generated, for search only, never evidence
    parent: str | None = None
    prev: str | None = None
    next: str | None = None
    links: list[str] = []
    token_count: int = 0
    table: TableData | None = None
    image_url: str | None = None  # figures only: the image the vision model can look at

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.node_id.startswith(self.paper_id + "/"):
            raise ValueError(f"node_id {self.node_id!r} must start with '{self.paper_id}/'")
        if self.type == "table" and self.table is None:
            raise ValueError("table nodes need table data")
        return self


# ---------------------------------------------------------------- questions

class SubQuestion(Record):
    question_id: str = Field(pattern=r"^Q\d+$")
    text: str
    needed_fields: list[str] = []


class Gap(Record):
    gap_id: str = Field(pattern=r"^G\d+$")
    question_id: str
    description: str
    # Gaps are found from extracted claims, and extraction can miss things. A gap that a paper's
    # outline suggests is covered is not shown as a gap: it points to a likely extraction miss.
    status: Literal["open", "possibly_covered"] = "open"
    note: str = ""


# ---------------------------------------------------------------- claims

EvidenceType = Literal["text", "table", "figure"]
Verdict = Literal["supported", "partial", "unsupported"]
ClaimStatus = Literal["pending", "kept", "rejected"]


class TableCell(Record):
    row: int = Field(ge=0)
    col: int = Field(ge=0)


class Evidence(Record):
    node_id: str
    quote: str = Field(min_length=1)
    evidence_type: EvidenceType = "text"
    table_cell: TableCell | None = None
    quote_checked: bool = False  # set by code, never by a model
    # Figures: the quote comes from the caption. What the vision model read off the image is
    # stored here, set by code, and always shown as an estimate, never as a quote.
    figure_reading: str = ""

    @model_validator(mode="after")
    def _cell_only_for_tables(self) -> Self:
        if self.table_cell is not None and self.evidence_type != "table":
            raise ValueError("table_cell is only allowed for table evidence")
        if self.figure_reading and self.evidence_type != "figure":
            raise ValueError("figure_reading is only allowed for figure evidence")
        return self


class Claim(Record):
    claim_id: str = Field(pattern=r"^C\d+$")
    question_id: str
    paper_id: str
    claim: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)
    dataset_or_population: str = ""
    sample_size: int | None = Field(default=None, ge=0)
    metric: str = ""
    comparison: str = ""
    conditions: str = ""
    own_finding: bool = True
    verdict: Verdict | None = None
    verifier_note: str = ""
    status: ClaimStatus = "pending"
    rejection_reason: str = ""
    check_notes: list[str] = []  # code-check findings, e.g. dropped evidence

    @model_validator(mode="after")
    def _evidence_from_own_paper(self) -> Self:
        for ev in self.evidence:
            if not ev.node_id.startswith(self.paper_id + "/"):
                raise ValueError(
                    f"evidence node {ev.node_id!r} is not from paper {self.paper_id!r}"
                )
        if self.status == "rejected" and not self.rejection_reason:
            raise ValueError("rejected claims need a rejection_reason")
        return self


ComparisonLabel = Literal["agree", "conflict", "not_comparable"]


class ClaimGroup(Record):
    group_id: str
    question_id: str
    claim_ids: list[str] = Field(min_length=2)
    label: ComparisonLabel
    differences: list[str] = []  # e.g. ["task", "population", "timing"]
    interpretation: str = ""  # always shown as interpretation, never as evidence


# ---------------------------------------------------------------- evidence page (phase 5)
# Judgements the page shows (where a study stands, which cell of the gap map a finding sits in).
# Each one cites kept claims and is checked by the verifier; unsupported ones are removed.

StanceLabel = Literal["supports", "mixed", "against"]


class Stance(Record):
    question_id: str
    paper_id: str
    stance: StanceLabel
    claim_ids: list[str] = Field(min_length=1)
    reason: str = ""  # shown as interpretation


class Balance(Record):
    """Evidence balance for one question: one dot per study, against a stated position."""
    question_id: str
    position: str  # a testable statement, shown as interpretation
    stances: list[Stance] = []


class MapCell(Record):
    row: str
    col: str
    claim_ids: list[str] = []
    # Claims proposed for this cell that the verifier rejected. Such a cell is not "no study found":
    # a finding exists, it just could not be placed with confidence.
    unplaced: int = 0


class GapMap(Record):
    """A grid for one question. A cell with no claims means no study was found in this search."""
    question_id: str
    row_label: str
    col_label: str
    rows: list[str] = Field(min_length=1)
    cols: list[str] = Field(min_length=1)
    cells: list[MapCell] = []


class Removed(Record):
    """A judgement the verifier rejected; listed on the cutting room floor."""
    what: str
    text: str
    problem: str = ""


class EvidenceView(Record):
    balances: list[Balance] = []
    maps: list[GapMap] = []
    study_types: dict[str, str] = {}  # paper_id -> e.g. "benchmark evaluation" (from the abstract)
    removed: list[Removed] = []


# ---------------------------------------------------------------- article

SentenceKind = Literal["evidence", "interpretation", "transition"]


class Sentence(Record):
    text: str = Field(min_length=1)
    kind: SentenceKind
    claim_ids: list[str] = Field(default=[], description="claim IDs only, like \"C014\"; never claim text or gap IDs")

    @model_validator(mode="after")
    def _needs_claims(self) -> Self:
        if self.kind != "transition" and not self.claim_ids:
            raise ValueError(f"{self.kind} sentences must cite at least one claim")
        return self


class ShortAnswerBlock(Record):
    type: Literal["short_answer"] = "short_answer"
    text: str
    claim_ids: list[str] = Field(min_length=1, description="claim IDs only, like \"C014\"")


class HeadingBlock(Record):
    type: Literal["heading"] = "heading"
    text: str


class ParagraphBlock(Record):
    type: Literal["paragraph"] = "paragraph"
    sentences: list[Sentence] = Field(min_length=1)


class DebateBlock(Record):
    type: Literal["debate"] = "debate"
    left: str = Field(description="one claim ID, like \"C014\"; the page shows that claim's text")
    right: str = Field(description="one claim ID from a different paper, like \"C021\"")
    differences: list[str] = Field(default=[], description="short words, e.g. \"task\", \"model size\"")


class GapsBlock(Record):
    """Where the stored gaps are shown. Their text comes from Gap records, not the writer."""
    type: Literal["gaps"] = "gaps"
    gap_ids: list[str] = Field(default=[], description="gap IDs only, like \"G03\"")


class ConceptsBlock(Record):
    """Where the concept explanations are shown. Their text comes from Concept records (each quoted from
    a paper and verified), not from the writer."""
    type: Literal["concepts"] = "concepts"
    concept_ids: list[str] = Field(min_length=1, description="concept IDs only, like \"D02\"")


class FigureBlock(Record):
    """A figure from a paper. The caption shown is the paper's own; the image is embedded only when the
    paper's licence allows reuse, otherwise the page links to it. The sentences say what it shows."""
    type: Literal["figure"] = "figure"
    node_id: str = Field(description="a figure ID from the list of available figures, like \"P03/fig2\"")
    sentences: list[Sentence] = Field(min_length=1, description="1-2 sentences: what the figure shows, citing claims")


class TableCellText(Record):
    text: str = Field(default="", description="a short value or phrase, e.g. \"5.4x faster\"; empty if no study measured it")
    claim_ids: list[str] = Field(default=[], description="the claim(s) the cell rests on; empty only if text is empty")


class TableRow(Record):
    label: str = Field(description="what the row is, e.g. a method or a study")
    cells: list[TableCellText]


class TableBlock(Record):
    """A comparison table built from claims: every filled cell cites the claims it rests on."""
    type: Literal["table"] = "table"
    title: str
    columns: list[str] = Field(min_length=1, description="column headings after the row label")
    rows: list[TableRow] = Field(min_length=2)
    row_header: str = ""

    @model_validator(mode="after")
    def _shape(self) -> Self:
        for r in self.rows:
            if len(r.cells) != len(self.columns):
                raise ValueError(f"table row {r.label!r} has {len(r.cells)} cells for {len(self.columns)} columns")
        return self


class KeyNumberBlock(Record):
    """One headline number, shown large."""
    type: Literal["key_number"] = "key_number"
    value: str = Field(description="the number as the claim states it, e.g. \"2.6x\" or \"94%\"")
    label: str = Field(description="what it measures, in a few words, as the claim states it")
    claim_ids: list[str] = Field(min_length=1)


Block = Annotated[
    Union[ShortAnswerBlock, HeadingBlock, ParagraphBlock, DebateBlock, GapsBlock, ConceptsBlock, FigureBlock,
          TableBlock, KeyNumberBlock],
    Field(discriminator="type"),
]


class Concept(Record):
    """A term the reader needs, explained only from a passage of one of the papers (quote-checked in code
    and verified by the verifier, like a claim)."""
    concept_id: str = Field(pattern=r"^D\d+$")
    term: str
    explanation: str = Field(min_length=1, description="1-2 plain sentences, resting only on the quote")
    paper_id: str
    evidence: list[Evidence] = Field(min_length=1)
    status: ClaimStatus = "pending"
    verdict: Verdict | None = None
    verifier_note: str = ""
    rejection_reason: str = ""


class Article(Record):
    title: str
    summary: list[Sentence] = []  # the 60-second version
    blocks: list[Block] = Field(min_length=1)

    def cited_claim_ids(self) -> set[str]:
        ids: set[str] = set()
        for s in self.summary:
            ids.update(s.claim_ids)
        for block in self.blocks:
            if isinstance(block, ShortAnswerBlock):
                ids.update(block.claim_ids)
            elif isinstance(block, ParagraphBlock):
                for s in block.sentences:
                    ids.update(s.claim_ids)
            elif isinstance(block, DebateBlock):
                ids.update((block.left, block.right))
            elif isinstance(block, FigureBlock):
                for s in block.sentences:
                    ids.update(s.claim_ids)
            elif isinstance(block, TableBlock):
                for r in block.rows:
                    for cell in r.cells:
                        ids.update(cell.claim_ids)
            elif isinstance(block, KeyNumberBlock):
                ids.update(block.claim_ids)
        return ids

    def unknown_claim_ids(self, known: set[str]) -> set[str]:
        """Claim IDs the article cites that do not exist. Should be empty."""
        return self.cited_claim_ids() - known
