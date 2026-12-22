"""PDF to Markdown. Larger fonts and short all-caps lines become headings."""
from statistics import median

import pymupdf


def _blocks(page):
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:  # skip images
            continue
        spans = [s for line in block["lines"] for s in line["spans"] if s["text"].strip()]
        if spans:
            text = " ".join(" ".join(s["text"] for s in spans).split())
            yield text, max(s["size"] for s in spans)


def _is_heading(text: str, size: float, body_size: float) -> bool:
    if len(text) > 100 or text.endswith((".", ",", ";")):
        return False
    return size > body_size * 1.15 or (text.isupper() and len(text) > 3)


def pdf_to_markdown(path: str) -> str:
    with pymupdf.open(path) as doc:
        blocks = [b for page in doc for b in _blocks(page)]
    if not blocks:
        return ""
    body_size = median(size for _, size in blocks)
    lines = [f"# {t}" if _is_heading(t, s, body_size) else t for t, s in blocks]
    return "\n\n".join(lines)
