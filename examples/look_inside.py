"""Show each step for one question: the passages found, the raw answer and the check.

Usage: python examples/look_inside.py examples/silver.pdf "How much is a specialist visit?"
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.assistant import Assistant
from app.chunker import chunk_plan
from app.pdf import read_pdf
from app.store import VectorStore


def main(path: str, question: str) -> None:
    plan = read_pdf(path)
    passages = chunk_plan(plan, source=Path(path).name)
    print(f"1. READ    {plan.title}: {len(plan.sections)} sections, {len(passages)} passages")

    with tempfile.TemporaryDirectory() as folder:
        store = VectorStore(path=folder)
        store.add(passages)
        print("\n2. SEARCH  best passages first")
        for document in store.search(question):
            print(f"   page {document.metadata['page']}, {document.metadata['section']}")

        result = Assistant(store).ask(question)
        print(f"\n3. ANSWER  {result['answer']}")
        print("\n4. CHECK")
        for claim in result["claims"]:
            print(f"   kept:    {claim['text']}\n   source:  page {claim['page']}, \"{claim['quote']}\"")
        for sentence in result["removed"]:
            print(f"   removed: {sentence}")
        print(f"\n5. COST    {result['usage']}, {result['seconds']} seconds")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
