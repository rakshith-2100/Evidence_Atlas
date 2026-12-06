"""Parse arXiv's LaTeXML HTML (https://arxiv.org/html/<id>) into a RawDoc."""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, NavigableString, Tag

from app.parse.raw import RawBlock, RawDoc, RawFigure, RawPara, RawSection, RawTable
from app.text import clean_ws

SKIP_SECTION = re.compile(
    r"^\s*(acknowledg|references|bibliography|funding|author contributions?|"
    r"competing interests|conflicts? of interest|declaration of)",
    re.I,
)
_HEADING = re.compile(r"^h[1-6]$")


def _classes(el: Tag) -> list[str]:
    return el.get("class") or []


def _prepare(soup: BeautifulSoup) -> None:
    """Make get_text() produce readable, quotable text."""
    for math in soup.find_all("math"):
        math.replace_with(NavigableString(math.get("alttext", "")))
    for note in soup.select("span.ltx_note, span.ltx_tag_item, span.ltx_tag_listingline"):
        note.decompose()  # footnotes would land mid-sentence; list bullets are noise
    for br in soup.find_all("br"):
        br.replace_with(NavigableString(" "))
    for block in soup.find_all(["p", "li"]):
        block.append(NavigableString(" "))  # keep words in adjacent blocks apart


def _text(el: Tag) -> str:
    return clean_ws(el.get_text(""))


def _refs(el: Tag) -> list[str]:
    out = []
    for a in el.select("a.ltx_ref"):
        href = a.get("href", "")
        if href.startswith("#") and not href.startswith("#bib"):
            out.append(href[1:])
    return out


def _heading_text(h: Tag) -> str:
    for tag in h.select("span.ltx_tag"):
        tag.decompose()  # "3 Results" -> "Results"
    return _text(h)


def _caption(fig: Tag) -> tuple[str, str]:
    cap = fig.find("figcaption")
    if cap is None:
        return "", ""
    tag = cap.select_one("span.ltx_tag")
    label = ""
    if tag is not None:
        label = _text(tag).rstrip(":").strip()
        tag.decompose()
    return label, _text(cap)


def _top_level(el: Tag, name: str, cls: str | None = None) -> list[Tag]:
    """Matching descendants that are not nested inside another match."""
    found = el.find_all(name, class_=cls) if cls else el.find_all(name)
    return [f for f in found if not any(f2 in f.parents for f2 in found if f2 is not f)]


def _parse_tabular(tab: Tag) -> tuple[list[str], list[list[str]]]:
    rows: list[list[str]] = []
    header_rows = 0
    for tr in tab.find_all("tr"):
        if tr.find_parent("table") is not tab:
            continue
        cells = [c for c in tr.find_all(["td", "th"]) if c.find_parent("tr") is tr]
        rows.append([_text(c) for c in cells])
        if tr.find_parent("thead") is not None:
            header_rows += 1
    if header_rows == 0 and rows:
        first = tab.find("tr")
        if first is not None and all(c.name == "th" for c in first.find_all(["td", "th"])):
            header_rows = 1
    headers = [" / ".join(filter(None, col)) for col in zip(*rows[:header_rows])] if header_rows else []
    return headers, rows[header_rows:]


def _parse_float(fig: Tag) -> list[RawBlock]:
    panels = [p for p in fig.find_all("figure") if p.find_parent("figure") is fig]
    if panels and all(p.find("figcaption") for p in panels):
        out: list[RawBlock] = []
        for p in panels:
            out.extend(_parse_float(p))
        return out

    label, caption = _caption(fig)
    tabulars = _top_level(fig, "table", "ltx_tabular")
    is_image_grid = tabulars and all(t.find("img") for t in tabulars)
    if tabulars and not is_image_grid:
        headers: list[str] = []
        rows: list[list[str]] = []
        for t in tabulars:
            h, r = _parse_tabular(t)
            headers = headers or h
            rows.extend(r)
        return [RawTable(label=label or "Table", caption=caption, headers=headers, rows=rows,
                         source_id=fig.get("id"))]
    return [RawFigure(label=label or "Figure", caption=caption, source_id=fig.get("id"), image=_image_url(fig))]


def _image_url(fig: Tag) -> str | None:
    """arXiv HTML images are relative to https://arxiv.org/html/ ("2310.06825v1/x1.png")."""
    img = fig.find("img")
    src = (img.get("src") or "").strip() if img is not None else ""
    if not src or src.startswith("data:"):
        return None
    if src.startswith(("http://", "https://")):
        return src
    if src.startswith("/"):  # ar5iv pages use site-absolute paths ("/html/2411.12502/assets/x1.png")
        return "https://ar5iv.labs.arxiv.org" + src
    return "https://arxiv.org/html/" + src.lstrip("./")


def _walk(el: Tag, rs: RawSection) -> None:
    _walk_children(list(el.children), rs)


def _walk_children(children: list, rs: RawSection) -> None:
    for child in children:
        if not isinstance(child, Tag) or _HEADING.match(child.name or ""):
            continue
        cls = _classes(child)
        if child.name == "section":
            sub = _parse_section(child)
            if sub is not None:
                rs.children.append(sub)
        elif child.name == "figure":
            rs.blocks.extend(_parse_float(child))
        elif "ltx_para" in cls or child.name in ("p", "ul", "ol") or (
            child.name == "table" and ("ltx_equation" in cls or "ltx_equationgroup" in cls)
        ):
            floats: list[RawBlock] = []
            for f in _top_level(child, "figure"):
                floats.extend(_parse_float(f))
                f.extract()
            text = _text(child)
            if text:
                rs.blocks.append(RawPara(text=text, refs=_refs(child), source_id=child.get("id")))
            rs.blocks.extend(floats)
        elif child.name in ("div", "span", "blockquote"):
            _walk(child, rs)  # logical blocks, theorems, proofs


def _parse_section(sec: Tag) -> RawSection | None:
    if "ltx_bibliography" in _classes(sec):
        return None
    heading = next((c for c in sec.children if isinstance(c, Tag) and _HEADING.match(c.name or "")), None)
    title = _heading_text(heading) if heading is not None else ""
    if SKIP_SECTION.match(title):
        return None
    rs = RawSection(title=title, source_id=sec.get("id"))
    _walk(sec, rs)
    return rs


def parse_arxiv_html(html: str) -> RawDoc:
    soup = BeautifulSoup(html, "lxml")
    _prepare(soup)
    art = soup.find("article") or soup.body or soup

    h1 = art.find(class_="ltx_title_document")
    title = _text(h1) if h1 else (soup.title.get_text(strip=True) if soup.title else "")

    abstract: list[RawPara] = []
    abs_el = art.find(class_="ltx_abstract")
    if abs_el is not None:
        for p in abs_el.find_all("p"):
            t = _text(p)
            if t:
                abstract.append(RawPara(text=t, refs=_refs(p), source_id=p.get("id")))
        abs_el.extract()

    references = [_text(li) for li in art.select("li.ltx_bibitem")]
    sections = [s for s in art.find_all("section") if s.find_parent("section") is None]
    parsed = [rs for s in sections if (rs := _parse_section(s)) is not None]

    # Content before the first section (rare): keep it as an untitled section.
    lead = RawSection(title="")
    before_first: list = []
    for child in art.children:
        if isinstance(child, Tag) and child.name == "section":
            break
        if isinstance(child, Tag) and ("ltx_para" in _classes(child) or child.name == "figure"):
            before_first.append(child)
    _walk_children(before_first, lead)
    if lead.blocks:
        parsed.insert(0, lead)

    return RawDoc(title=title, abstract=abstract, sections=parsed, references=references)
