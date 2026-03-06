from __future__ import annotations

import logging

from sentence_transformers import CrossEncoder

from supportiq.retrieval.hybrid import RetrievalResult

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            self.model = CrossEncoder(model_name)
        except Exception as exc:
            logger.warning("Cross-encoder unavailable; reranking disabled: %s", exc)
            self.model = None

    def rerank(self, query: str, docs: list[RetrievalResult], top_n: int) -> list[RetrievalResult]:
        if not docs:
            return []
        if self.model is None:
            return docs[:top_n]
        pairs = [(query, d.text) for d in docs]
        scores = self.model.predict(pairs)
        for d, score in zip(docs, scores, strict=False):
            d.score = float(score)
            d.channel = "reranked"
        return sorted(docs, key=lambda x: x.score, reverse=True)[:top_n]
