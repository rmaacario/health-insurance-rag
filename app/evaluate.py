"""Score answers against a JSONL file of {"question", "answer"} records.

Usage: python -m app.evaluate examples/plan.pdf examples/questions.jsonl [model ...]

With more than one model, each one answers the same questions from the same index.
"""
import json
import sys
import tempfile
from statistics import mean

import nltk
import numpy as np

from app import config
from app.assistant import Assistant
from app.chunker import chunk_markdown
from app.llm import build_llm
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


def evaluate(assistant: Assistant, records: list) -> dict:
    """Ask every question, print the answers and return the mean of each score."""
    scores = []
    for record in records:
        result = assistant.ask(record["question"])
        passages = [s["content"] for s in result["sources"]]
        embeddings = assistant.store.embeddings
        scores.append(score(embeddings, result["answer"], record["answer"], passages))
        print(f"{scores[-1]['accuracy']:.2f}  {scores[-1]['groundedness']:.2f}  {record['question']}")
        print(f"            {result['answer']}")
    return {metric: mean(s[metric] for s in scores) for metric in ("accuracy", "groundedness")}


def main(pdf: str, questions: str, *models: str) -> None:
    with open(questions, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        store = VectorStore(path=folder)
        store.add(chunk_markdown(pdf_to_markdown(pdf), source=pdf))
        for model in models or [config.LLM_MODEL]:
            print(f"\n{model}")
            results[model] = evaluate(Assistant(store, build_llm(model)), records)
    print(f"\nMean of {len(records)} questions")
    for model, means in results.items():
        print(f"{model}: accuracy {means['accuracy']:.3f}, groundedness {means['groundedness']:.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
