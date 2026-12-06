"""Format-neutral intermediate structure. Each parser fills a RawDoc; tree.py
turns it into Nodes. `source_id` is the element's id in the original file and
is used to resolve cross-references ("see Table 2")."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RawPara:
    text: str
    refs: list[str] = field(default_factory=list)  # source ids it points to
    source_id: str | None = None


@dataclass
class RawTable:
    label: str  # "Table 2"
    caption: str
    headers: list[str]
    rows: list[list[str]]
    footnotes: list[str] = field(default_factory=list)
    source_id: str | None = None


@dataclass
class RawFigure:
    label: str  # "Figure 3"
    caption: str
    source_id: str | None = None
    image: str | None = None  # absolute URL of the first image, if known


RawBlock = RawPara | RawTable | RawFigure


@dataclass
class RawSection:
    title: str
    blocks: list[RawBlock] = field(default_factory=list)
    children: list["RawSection"] = field(default_factory=list)
    source_id: str | None = None


@dataclass
class RawDoc:
    title: str
    abstract: list[RawPara] = field(default_factory=list)
    sections: list[RawSection] = field(default_factory=list)
    floats: list[RawBlock] = field(default_factory=list)  # tables/figures outside the body flow
    references: list[str] = field(default_factory=list)  # kept as metadata, not indexed
    meta: dict = field(default_factory=dict)  # authors, year, doi, license, ...
