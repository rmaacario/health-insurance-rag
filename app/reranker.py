"""Reorder the passages found by the search. A small model reads the question and each passage together."""
from typing import List

import numpy as np
from langchain_core.documents import Document

from app import config


class Reranker:
    def __init__(self, model=None):
        self._model = model

    @property
    def model(self):
        if self._model is None:  # loaded on first use, so the app starts fast
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(config.RERANK_MODEL)
        return self._model

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        if len(documents) < 2:
            return documents
        scores = self.model.predict([(query, document.page_content) for document in documents])
        return [documents[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
