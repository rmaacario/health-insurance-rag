"""Read a PDF as titled sections.

Larger fonts and short all-caps lines become headings. Each cell of a table becomes a section
that carries its row and column names, because "$40" means nothing without them.
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pymupdf


@dataclass
class Section:
    heading: str
    page: int
    lines: List[str] = field(default_factory=list)
    value: str = ""  # what the plan pays or the member pays, in a table row

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class Plan:
    title: str
    sections: List[Section]


# "Preferred: $30 Participating: 35%" is two items
NEXT_ITEM = re.compile(r"(^|(?<=[\w)%.;]) )([A-Z][A-Za-z/ -]{2,70}: )")
BOLD = 16


def _clean(cell: str) -> str:
    return " ".join((cell or "").split())


def _is_header(page, boxes, cells: List[str]) -> bool:
    """Header rows are short and fully bold."""
    if not any(cells[1:]) or max(map(len, cells)) > 100:
        return False
    spans = [
        span
        for box in boxes if box
        for block in page.get_text("dict", clip=box)["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"] if span["text"].strip()
    ]
    return bool(spans) and all(span["flags"] & BOLD for span in spans)


def _rows(page):
    """The box and text of each table cell, row by row."""
    tables = [t for t in page.find_tables().tables if t.row_count > 1 and t.col_count > 1]
    if tables:
        return [(row.cells, texts) for t in tables for row, texts in zip(t.rows, t.extract())]
    return _ruled_rows(page)


def _ruled_rows(page):
    """Tables that find_tables misses, read from the lines drawn on the page."""
    lines = [d["rect"] for d in page.get_drawings() if d["type"] == "s"]
    across = [r for r in lines if r.height < 1 < r.width]
    down = [r for r in lines if r.width < 1 < r.height]
    if not across or not down:
        return []
    left, right = min(r.x0 for r in across), max(r.x1 for r in across)
    ys = sorted({round(r.y0) for r in across})
    rows = []
    for top, bottom in zip(ys, ys[1:]):
        middle = (top + bottom) / 2
        xs = sorted({round(r.x0) for r in down if r.y0 <= middle <= r.y1} | {round(left), round(right)})
        boxes = [(x0, top, x1, bottom) for x0, x1 in zip(xs, xs[1:])]
        rows.append((boxes, [page.get_text(clip=box) for box in boxes]))
    return rows


def _table_sections(page, rows) -> List[Section]:
    sections, header = [], []
    for boxes, texts in rows:
        cells = [_clean(text) for text in texts]
        if _is_header(page, boxes, cells):
            header = [cell.replace("(cont.)", "").strip() for cell in cells]
            continue
        if not any(cells[1:]):
            sections.append(Section(header[0] if header else "", page.number + 1, [cells[0]]))
            continue
        for column, value in enumerate(cells[1:], start=1):
            name = header[column] if column < len(header) else ""
            if value and name.lower() != "page":
                heading = ", ".join(part for part in (header[0] if header else "", name) if part)
                lines = [cells[0]] if cells[0] else []
                sections.append(Section(heading, page.number + 1, lines, NEXT_ITEM.sub(r"\n\2", value).strip()))
    return [s for s in sections if s.text or s.value]


def _blocks(page, rows=()):
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:  # skip images
            continue
        x0, y0, x1, y1 = block["bbox"]
        center = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if any(box and center in pymupdf.Rect(box) for boxes, _ in rows for box in boxes):
            continue
        spans = [s for line in block["lines"] for s in line["spans"] if s["text"].strip()]
        if spans:
            text = " ".join(" ".join(s["text"] for s in spans).split())
            yield text, max(s["size"] for s in spans)


def _is_heading(text: str, size: float, body_size: float) -> bool:
    if len(text) > 100 or text.endswith((".", ",", ";")):
        return False
    return size > body_size * 1.15 or (text.isupper() and len(text) > 3)


def _body_size(blocks) -> float:
    """The font size that holds the most text."""
    amount = Counter()
    for _, text, size in blocks:
        amount[round(size, 1)] += len(text)
    return amount.most_common(1)[0][0]


def page_count(path: str) -> int:
    with pymupdf.open(path) as doc:
        return len(doc)


def page_image(path: str, number: int, quote: str = "") -> bytes:
    """A page as PNG, with the quote highlighted. Raises IndexError when the page does not exist."""
    with pymupdf.open(path) as doc:
        if not 1 <= number <= len(doc):
            raise IndexError(number)
        page = doc[number - 1]
        found = page.search_for(quote, quads=True) if quote else []
        if quote and not found:  # a quote that wraps in a table cell: look for shorter parts
            parts = quote.split()
            for i in range(0, len(parts), 5):
                found += page.search_for(" ".join(parts[i:i + 5]), quads=True)
        if found:
            page.add_highlight_annot(found)
        return page.get_pixmap(dpi=150).tobytes("png")


def _without_running_text(blocks):
    """Drop headers and footers: the same text, page number aside, on more than five pages."""
    def key(text):
        return re.sub(r"\d+", "", text)

    pages = Counter(k for _, k in {(page, key(text)) for page, text, _ in blocks})
    return [block for block in blocks if block[0] == 1 or pages[key(block[1])] <= 5]


def read_pdf(path: str, name: str = "") -> Plan:
    """The title is the largest heading with words on the first page, or the file name."""
    blocks, from_tables = [], []
    with pymupdf.open(path) as doc:
        for page in doc:
            rows = _rows(page)
            blocks += [(page.number + 1, *block) for block in _blocks(page, rows)]
            from_tables += _table_sections(page, rows)
    blocks = _without_running_text(blocks)
    title = Path(name or path).stem
    if not blocks:
        return Plan(title, from_tables)
    body_size = _body_size(blocks)
    headings = [
        (size, text) for page, text, size in blocks
        if page == 1 and _is_heading(text, size, body_size) and re.search("[a-z]{3}", text, re.I)
    ]
    if headings:
        title = re.sub(r"\s+(?=[®™])", "", max(headings, key=lambda heading: heading[0])[1])

    sections = [Section("", 1)]
    for page, text, size in blocks:
        if _is_heading(text, size, body_size):
            sections.append(Section(text, page))
            continue
        if page != sections[-1].page:  # keep page numbers exact when a section continues
            sections.append(Section(sections[-1].heading, page))
        sections[-1].lines.append(text)
    return Plan(title, [s for s in sections if s.lines] + from_tables)
