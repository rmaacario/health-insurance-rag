"""FAISS index saved on disk, searched with maximal marginal relevance (MMR)."""
import shutil
from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app import config


class VectorStore:
    def __init__(self, path: Optional[str] = None, embeddings=None):
        self.path = Path(path or config.VECTOR_STORE_PATH)
        self.embeddings = embeddings or HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.index: Optional[FAISS] = None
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
        self.index.save_local(str(self.path))

    def search(self, query: str, k: Optional[int] = None) -> List[Document]:
        if self.index is None:
            return []
        k = k or config.RETRIEVAL_K
        return self.index.max_marginal_relevance_search(
            query, k=k, fetch_k=k * 3, lambda_mult=0.7
        )

    def count(self) -> int:
        return self.index.index.ntotal if self.index else 0

    def sources(self) -> List[str]:
        if self.index is None:
            return []
        ids = self.index.index_to_docstore_id.values()
        return sorted({self.index.docstore.search(i).metadata["source"] for i in ids})

    def clear(self) -> None:
        self.index = None
        shutil.rmtree(self.path, ignore_errors=True)
