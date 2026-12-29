"""Turn the sections of a plan into passages that say which plan they come from."""
from typing import List

import nltk
from langchain_core.documents import Document

from app import config
from app.pdf import Plan, Section

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def sentences(text: str) -> List[str]:
    """A line break always ends a sentence."""
    return [s for line in text.split("\n") for s in nltk.sent_tokenize(line)]


def _overlap(items: List[str], limit: int) -> List[str]:
    """Last sentences of a chunk that fit in `limit` characters."""
    kept, length = [], 0
    for sentence in reversed(items):
        if length + len(sentence) + 1 > limit:
            break
        kept.insert(0, sentence)
        length += len(sentence) + 1
    return kept


def split_sentences(text: str, size: int, overlap: int) -> List[str]:
    """Chunks of whole sentences. Only a sentence longer than `size` can exceed it."""
    chunks, current, has_new = [], [], False
    for sentence in sentences(text):
        if has_new and len(" ".join(current + [sentence])) > size:
            chunks.append(" ".join(current))
            current, has_new = _overlap(current, overlap), False
            if len(" ".join(current + [sentence])) > size:
                current = []
        current.append(sentence)
        has_new = True
    if has_new:
        chunks.append(" ".join(current))
    return chunks


def _pieces(section: Section) -> List[str]:
    """Pieces of a long table row all keep the value, so none loses its price."""
    whole = "\n".join(part for part in (section.text, section.value) if part)
    room = config.CHUNK_SIZE - len(section.value)
    if len(whole) <= config.CHUNK_SIZE:
        return [whole]
    if section.value and room > config.CHUNK_OVERLAP * 2:
        rows = split_sentences(section.text, room, config.CHUNK_OVERLAP)
        return [f"{row}\n{section.value}" for row in rows]
    return split_sentences(whole, config.CHUNK_SIZE, config.CHUNK_OVERLAP)


def chunk_plan(plan: Plan, source: str) -> List[Document]:
    """The first line of each passage names the plan and the section."""
    documents, seen = [], set()
    for section in plan.sections:
        pieces = _pieces(section)
        label = ", ".join(part for part in (plan.title, section.heading) if part)
        for piece in pieces:
            key = (section.heading, " ".join(piece.lower().split()))
            if key in seen:
                continue
            seen.add(key)
            documents.append(Document(
                page_content=f"{label}\n{piece}",
                metadata={
                    "source": source,
                    "plan": plan.title,
                    "section": section.heading,
                    "page": section.page,
                    "text": piece,
                },
            ))
    return documents
