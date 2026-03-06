from __future__ import annotations

from dataclasses import asdict, dataclass

from supportiq.retrieval.bm25 import BM25Index, ScoredChunk
from supportiq.retrieval.vector import VectorHit, VectorIndex
from supportiq.utils.cache import InMemoryCache, RedisCache
from supportiq.utils.text import hash_text


@dataclass(slots=True)
class RetrievalResult:
    doc_id: str
    source: str
    chunk_id: str
    text: str
    score: float
    channel: str


class HybridRetriever:
    def __init__(
        self,
        bm25_index: BM25Index,
        vector_index: VectorIndex,
        cache: InMemoryCache | RedisCache,
    ):
        self.bm25_index = bm25_index
        self.vector_index = vector_index
        self.cache = cache

    @staticmethod
    def _to_result(item: ScoredChunk | VectorHit) -> RetrievalResult:
        return RetrievalResult(
            doc_id=item.chunk.doc_id,
            source=item.chunk.source,
            chunk_id=item.chunk.chunk_id,
            text=item.chunk.text,
            score=float(item.score),
            channel=item.channel,
        )

    def search(self, query: str, bm25_k: int, vector_k: int, top_k: int) -> list[RetrievalResult]:
        cache_key = f"retrieval:{hash_text(f'{query}|{bm25_k}|{vector_k}|{top_k}')}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return [RetrievalResult(**item) for item in cached]

        bm25_hits = [self._to_result(h) for h in self.bm25_index.search(query, top_k=bm25_k)]
        vector_hits = [self._to_result(h) for h in self.vector_index.search(query, top_k=vector_k)]

        merged: dict[str, RetrievalResult] = {}
        for hit in bm25_hits + vector_hits:
            prior = merged.get(hit.chunk_id)
            if prior is None:
                merged[hit.chunk_id] = hit
                continue
            if hit.score > prior.score:
                prior.score = hit.score
            prior.channel = "hybrid"

        ranked = sorted(merged.values(), key=lambda x: x.score, reverse=True)[:top_k]
        self.cache.set(cache_key, [asdict(r) for r in ranked])
        return ranked
