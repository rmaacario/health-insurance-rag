"""Private, temporary plans for the visitors of a public demo.

A visitor who adds a PDF gets a copy of the shared plans with that PDF in it. Nobody else can see it,
and it is deleted when the visitor removes it or stops using it.
"""
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from fastapi import HTTPException

from app import config
from app.assistant import Assistant
from app.store import VectorStore
from app.suggestions import Suggester

COOKIE = "visitor"
SWEEP_SECONDS = 60


@dataclass
class Space:
    store: VectorStore
    assistant: Assistant
    suggester: Suggester
    own: set = field(default_factory=set)  # the PDFs this visitor added
    last_used: float = field(default_factory=time.monotonic)


class Visitors:
    def __init__(self):
        self.spaces: Dict[str, Space] = {}
        self.lock = threading.Lock()
        self.folder = tempfile.TemporaryDirectory(prefix="visitors-")  # deleted when the app stops
        threading.Thread(target=self._sweep, daemon=True).start()

    def find(self, visitor: Optional[str]) -> Optional[Space]:
        self.remove_expired()
        with self.lock:
            space = self.spaces.get(visitor or "")
            if space:
                space.last_used = time.monotonic()
            return space

    def create(self, shared: Space) -> tuple:
        """Copy the shared plans, so the visitor can ask about them and the new PDF together."""
        self.remove_expired()
        with self.lock:
            if len(self.spaces) >= config.MAX_VISITORS:
                raise HTTPException(503, "Too many people are testing their own plan now. Please try again later.")
            folder = Path(tempfile.mkdtemp(dir=self.folder.name))
            if shared.store.path.exists():
                shutil.copytree(shared.store.path, folder, dirs_exist_ok=True)
            store = VectorStore(str(folder), shared.store.embeddings, shared.store.reranker)
            assistant = Assistant(store, shared.assistant._llm, shared.assistant.verifier)
            space = Space(store, assistant, Suggester(assistant, can_write=False))
            visitor = secrets.token_urlsafe(32)
            self.spaces[visitor] = space
            return visitor, space

    def remove(self, visitor: Optional[str]) -> None:
        with self.lock:
            space = self.spaces.pop(visitor or "", None)
        if space:
            space.store.clear()

    def remove_expired(self) -> None:
        limit = time.monotonic() - config.VISITOR_MINUTES * 60
        with self.lock:
            expired = [visitor for visitor, space in self.spaces.items() if space.last_used < limit]
        for visitor in expired:
            self.remove(visitor)

    def _sweep(self) -> None:
        while True:
            time.sleep(SWEEP_SECONDS)
            self.remove_expired()
