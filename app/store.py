"""FAISS index saved on disk, searched by meaning and by keywords."""
import shutil
from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app import config
from app.keywords import KeywordIndex, spell_out
from app.reranker import Reranker

CANDIDATES = 30
RANK_CONSTANT = 60


class VectorStore:
    def __init__(self, path: Optional[str] = None, embeddings=None, reranker: Optional[Reranker] = None):
        self.path = Path(path or config.VECTOR_STORE_PATH)
        self.embeddings = embeddings or HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.reranker = reranker or Reranker()
        self.index: Optional[FAISS] = None
        self._keywords = {}
        if (self.path / "index.faiss").exists():
            # The index is a pickle: only load files this app has written
            self.index = FAISS.load_local(
                str(self.path), self.embeddings, allow_dangerous_deserialization=True
            )

    def add(self, documents: List[Document]) -> None:
        if self.index is None:
            self.index = FAISS.from_documents(documents, self.embeddings)
        else:
            self.index.add_documents(documents)
        self._keywords = {}
        self.index.save_local(str(self.path))

    def search(self, query: str, k: Optional[int] = None, source: Optional[str] = None) -> List[Document]:
        """Merge both rankings (reciprocal rank fusion), then rerank. `source` limits the search to one PDF."""
        query = spell_out(query)
        documents = self.documents(source)
        if not documents:
            return []
        if source not in self._keywords:
            self._keywords[source] = KeywordIndex([d.page_content for d in documents])
        by_meaning = self.index.similarity_search(
            query, k=CANDIDATES, fetch_k=self.count(), filter={"source": source} if source else None
        )
        by_keyword = [documents[i] for i in self._keywords[source].rank(query)[:CANDIDATES]]
        found, scores = {}, {}
        for ranking in (by_meaning, by_keyword):
            for position, document in enumerate(ranking):
                key = (document.metadata["source"], document.page_content)
                found[key] = document
                scores[key] = scores.get(key, 0) + 1 / (RANK_CONSTANT + position)
        best = sorted(scores, key=scores.get, reverse=True)[:CANDIDATES]
        return self.reranker.rerank(query, [found[key] for key in best])[:k or config.RETRIEVAL_K]

    def documents(self, source: Optional[str] = None) -> List[Document]:
        if self.index is None:
            return []
        stored = (self.index.docstore.search(i) for i in self.index.index_to_docstore_id.values())
        return [d for d in stored if source in (None, d.metadata["source"])]

    def count(self) -> int:
        return self.index.index.ntotal if self.index else 0

    def sources(self) -> List[str]:
        return sorted({d.metadata["source"] for d in self.documents()})

    def titles(self) -> dict:
        """The name of the plan in each PDF."""
        return {d.metadata["source"]: d.metadata["plan"] for d in self.documents()}

    def documents_path(self) -> Path:
        return self.path / "documents"

    def save_pdf(self, name: str, content: bytes) -> None:
        self.documents_path().mkdir(parents=True, exist_ok=True)
        (self.documents_path() / name).write_bytes(content)

    def clear(self) -> None:
        self.index = None
        self._keywords = {}
        shutil.rmtree(self.path, ignore_errors=True)
