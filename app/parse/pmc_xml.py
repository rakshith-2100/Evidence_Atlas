"""Parse PubMed Central JATS XML (efetch db=pmc) into a RawDoc."""
from __future__ import annotations

import re

from lxml import etree

from app.parse.arxiv_html import SKIP_SECTION
from app.parse.raw import RawBlock, RawDoc, RawFigure, RawPara, RawSection, RawTable
from app.text import clean_ws

_SKIP_IN_TEXT = {"table-wrap", "fig", "fn", "ref-list", "table-wrap-group", "fig-group",
                 "supplementary-material", "label"}
_LINK_TYPES = {"table", "fig", "sec", "app", "disp-formula", "supplementary-material", "boxed-text"}


def _name(el) -> str:
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


def _raw_text(el, skip: set[str]) -> str:
    out = [el.text or ""]
    for child in el:
        name = _name(child)
        if not name or name in skip:
            pass
        elif name in ("inline-formula", "disp-formula"):
            tex = next((c for c in child.iter() if _name(c) == "tex-math"), None)
            out.append(" " + ("".join(tex.itertext()) if tex is not None else _raw_text(child, skip)) + " ")
        elif name in ("p", "list-item", "title", "td", "th"):
            out.append(" " + _raw_text(child, skip) + " ")
        else:
            out.append(_raw_text(child, skip))
        out.append(child.tail or "")
    return "".join(out)


def _text(el, skip: set[str] = _SKIP_IN_TEXT) -> str:
    return clean_ws(_raw_text(el, skip)) if el is not None else ""


def _refs(el) -> list[str]:
    out = []
    for x in el.iter():
        if _name(x) == "xref" and x.get("ref-type") in _LINK_TYPES:
            out.extend((x.get("rid") or "").split())
    return out


def _children(el, name: str):
    return [c for c in el if _name(c) == name]


def _first(el, name: str):
    return next((c for c in el.iter() if _name(c) == name), None)


def _parse_table_wrap(tw) -> RawBlock:
    label = _text(next(iter(_children(tw, "label")), None))
    caption_el = next(iter(_children(tw, "caption")), None)
    caption = _text(caption_el) if caption_el is not None else ""
    table = _first(tw, "table")
    if table is None:  # image-only table: we cannot read values from it
        return RawFigure(label=label or "Table", caption=caption, source_id=tw.get("id"))

    header_rows: list[list[str]] = []
    body_rows: list[list[str]] = []
    for tr in (e for e in table.iter() if _name(e) == "tr"):
        cells = [_text(c) for c in tr if _name(c) in ("td", "th")]
        in_head = any(_name(a) == "thead" for a in tr.iterancestors())
        (header_rows if in_head else body_rows).append(cells)
    if not header_rows and body_rows:
        first_tr = next((e for e in table.iter() if _name(e) == "tr"), None)
        if first_tr is not None and all(_name(c) == "th" for c in first_tr if _name(c) in ("td", "th")):
            header_rows, body_rows = body_rows[:1], body_rows[1:]
    headers = [" / ".join(filter(None, col)) for col in zip(*header_rows)] if header_rows else []

    footnotes = []
    for foot in (e for e in tw.iter() if _name(e) == "table-wrap-foot"):
        parts = [e for e in foot.iter() if _name(e) == "fn"] or [e for e in foot.iter() if _name(e) == "p"]
        footnotes.extend(t for t in (_text(p, set()) for p in parts) if t)
    return RawTable(label=label or "Table", caption=caption, headers=headers, rows=body_rows,
                    footnotes=footnotes, source_id=tw.get("id"))


def _parse_fig(fig) -> RawFigure:
    label = _text(next(iter(_children(fig, "label")), None))
    caption = _text(next(iter(_children(fig, "caption")), None))
    return RawFigure(label=label or "Figure", caption=caption, source_id=fig.get("id"))


def _floats_in(el) -> list[RawBlock]:
    out: list[RawBlock] = []
    for c in el.iter():
        name = _name(c)
        if name == "table-wrap":
            out.append(_parse_table_wrap(c))
        elif name == "fig" and not any(_name(a) == "table-wrap" for a in c.iterancestors()):
            out.append(_parse_fig(c))
    return out


def _walk(el, rs: RawSection) -> None:
    _walk_children(list(el), rs)


def _walk_children(children: list, rs: RawSection) -> None:
    for child in children:
        name = _name(child)
        if name in ("title", "label", "") or name == "supplementary-material":
            continue
        if name in ("sec", "app"):
            sub = _parse_section(child)
            if sub is not None:
                rs.children.append(sub)
        elif name == "table-wrap":
            rs.blocks.append(_parse_table_wrap(child))
        elif name == "fig":
            rs.blocks.append(_parse_fig(child))
        elif name in ("p", "list", "disp-formula", "def-list", "statement"):
            text = _text(child)
            if text:
                rs.blocks.append(RawPara(text=text, refs=_refs(child), source_id=child.get("id")))
            rs.blocks.extend(_floats_in(child))
        elif name in ("table-wrap-group", "fig-group", "disp-quote", "boxed-text"):
            _walk(child, rs)


def _parse_section(sec) -> RawSection | None:
    title_el = next(iter(_children(sec, "title")), None)
    title = _text(title_el) if title_el is not None else ""
    if SKIP_SECTION.match(title):
        return None
    rs = RawSection(title=title, source_id=sec.get("id"))
    _walk(sec, rs)
    return rs if (rs.blocks or rs.children) else None


def _meta(art) -> dict:
    meta_el = _first(art, "article-meta")
    meta: dict = {"authors": [], "year": None, "doi": None, "pmcid": None, "pmid": None,
                  "license": None, "venue": None}
    if meta_el is None:
        return meta
    for aid in _children(meta_el, "article-id"):
        kind = aid.get("pub-id-type")
        if kind in ("doi", "pmid") and not meta[kind]:
            meta[kind] = (aid.text or "").strip()
        elif kind in ("pmc", "pmcid") and not meta["pmcid"]:
            v = (aid.text or "").strip()
            meta["pmcid"] = v if v.upper().startswith("PMC") else f"PMC{v}"
    for contrib in (c for c in meta_el.iter() if _name(c) == "contrib" and c.get("contrib-type") == "author"):
        name = _first(contrib, "name")
        if name is not None:
            given = _text(_first(name, "given-names")) if _first(name, "given-names") is not None else ""
            surname = _text(_first(name, "surname")) if _first(name, "surname") is not None else ""
            meta["authors"].append(clean_ws(f"{given} {surname}"))
    years = [int(y.text) for y in meta_el.iter() if _name(y) == "year" and (y.text or "").strip().isdigit()
             and any(_name(a) == "pub-date" for a in y.iterancestors())]
    meta["year"] = min(years) if years else None
    lic = _first(meta_el, "license")
    if lic is not None:
        href = next((v for k, v in lic.attrib.items() if k.endswith("href")), None)
        meta["license"] = href or _text(lic)[:200]
    journal = _first(art, "journal-title")
    meta["venue"] = _text(journal) if journal is not None else None
    return meta


def parse_pmc_xml(xml: bytes | str) -> RawDoc:
    data = xml.encode("utf-8") if isinstance(xml, str) else xml
    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=True, huge_tree=True)
    root = etree.fromstring(data, parser)
    art = root if _name(root) == "article" else _first(root, "article")
    if art is None:
        raise ValueError("no <article> element found")

    title_el = _first(art, "article-title")
    title = _text(title_el) if title_el is not None else ""

    abstract: list[RawPara] = []
    for ab in (e for e in art.iter() if _name(e) == "abstract"):
        if ab.get("abstract-type") in ("graphical", "teaser", "toc"):
            continue
        for p in (e for e in ab.iter() if _name(e) == "p"):
            t = _text(p)
            if t:
                abstract.append(RawPara(text=t))
        break  # the first full abstract is enough

    body = next((c for c in art if _name(c) == "body"), None)
    if body is None or not len(body):
        raise ValueError("no full text body (the article may not be in the PMC open-access subset)")

    sections: list[RawSection] = []
    loose = RawSection(title="")
    _walk_children([c for c in body if _name(c) != "sec"], loose)
    for child in body:
        if _name(child) == "sec":
            sub = _parse_section(child)
            if sub is not None:
                sections.append(sub)
    if loose.blocks:
        sections.insert(0, loose)

    back = next((c for c in art if _name(c) == "back"), None)
    references: list[str] = []
    if back is not None:
        for child in back:
            name = _name(child)
            if name in ("sec", "app"):
                sub = _parse_section(child)
                if sub is not None:
                    sections.append(sub)
            elif name == "app-group":
                sections.extend(s for a in child if _name(a) == "app" and (s := _parse_section(a)))
        references = [_text(r, set()) for r in back.iter() if _name(r) == "ref"]

    floats: list[RawBlock] = []
    fg = _first(art, "floats-group")
    if fg is not None:
        floats = _floats_in(fg)

    return RawDoc(title=title, abstract=abstract, sections=sections, floats=floats,
                  references=references, meta=_meta(art))
