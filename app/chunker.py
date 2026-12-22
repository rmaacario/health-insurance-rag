"""Split Markdown by heading, then by sentence, with a bounded overlap."""
import hashlib
import re
from typing import List

import nltk
from langchain_core.documents import Document

from app import config

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def _overlap(sentences: List[str], limit: int) -> List[str]:
    """Last sentences of a chunk that fit in `limit` characters."""
    kept, length = [], 0
    for sentence in reversed(sentences):
        if length + len(sentence) + 1 > limit:
            break
        kept.insert(0, sentence)
        length += len(sentence) + 1
    return kept


def split_sentences(text: str, size: int, overlap: int) -> List[str]:
    """Chunks of whole sentences. Only a sentence longer than `size` can exceed it."""
    chunks, current, has_new = [], [], False
    for sentence in nltk.sent_tokenize(text):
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


def chunk_markdown(text: str, source: str) -> List[Document]:
    sections = [s.strip() for s in re.split(r"(?m)^(?=# )", text) if s.strip()]

    # Join short neighbouring sections, so small ones are not lost
    merged: List[str] = []
    for section in sections:
        if merged and len(merged[-1]) + len(section) + 2 <= config.CHUNK_SIZE:
            merged[-1] += "\n\n" + section
        else:
            merged.append(section)

    documents, seen = [], set()
    for section in merged:
        if len(section) <= config.CHUNK_SIZE:
            pieces = [section]
        else:
            pieces = split_sentences(section, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        for piece in pieces:
            digest = hashlib.sha256(" ".join(piece.lower().split()).encode()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                documents.append(Document(page_content=piece, metadata={"source": source}))
    return documents
