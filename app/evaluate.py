"""Score answers against a JSONL file of {"question", "answer"} records.

Usage: python -m app.evaluate examples/plan.pdf examples/questions.jsonl
"""
import json
import sys
import tempfile
from statistics import mean

import nltk
import numpy as np

from app.assistant import Assistant
from app.chunker import chunk_markdown
from app.pdf import pdf_to_markdown
from app.store import VectorStore

THRESHOLD = 0.7


def similarity(embeddings, left, right) -> np.ndarray:
    a, b = np.array(embeddings.embed_documents(left)), np.array(embeddings.embed_documents(right))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def score(embeddings, answer: str, expected: str, passages: list) -> dict:
    """Accuracy: similarity to the expected answer.
    Groundedness: share of answer sentences close to a sentence in the passages."""
    sentences = nltk.sent_tokenize(answer)
    evidence = [s for p in passages for s in nltk.sent_tokenize(p)]
    grounded = 0.0
    if sentences and evidence:
        best = similarity(embeddings, sentences, evidence).max(axis=1)
        grounded = float((best >= THRESHOLD).mean())
    return {
        "accuracy": float(similarity(embeddings, [answer], [expected])[0, 0]),
        "groundedness": grounded,
    }


def main(pdf: str, questions: str) -> None:
    with open(questions, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    with tempfile.TemporaryDirectory() as folder:
        store = VectorStore(path=folder)
        store.add(chunk_markdown(pdf_to_markdown(pdf), source=pdf))
        assistant = Assistant(store)
        scores = []
        for record in records:
            result = assistant.ask(record["question"])
            passages = [s["content"] for s in result["sources"]]
            scores.append(score(store.embeddings, result["answer"], record["answer"], passages))
            print(f"{scores[-1]['accuracy']:.2f}  {scores[-1]['groundedness']:.2f}  {record['question']}")
    for metric in ("accuracy", "groundedness"):
        print(f"{metric}: {mean(s[metric] for s in scores):.3f} ({len(scores)} questions)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
