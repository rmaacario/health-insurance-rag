"""Index every PDF of a folder, so a demo starts with its plans: python -m app.prepare FOLDER"""
import shutil
import sys
from pathlib import Path

from app.chunker import chunk_plan
from app.pdf import read_pdf
from app.store import VectorStore


def main(folder: Path) -> None:
    store = VectorStore()
    for path in sorted(folder.glob("*.pdf")):
        if path.name in store.sources():
            continue
        store.add(chunk_plan(read_pdf(str(path), path.name), source=path.name))
        store.save_pdf(path.name, path.read_bytes())
        print("Added", path.name)
    if (folder / "suggestions.json").exists():
        shutil.copy(folder / "suggestions.json", store.path)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
