import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from supportiq.utils.text import Chunk, tokenize


@dataclass(slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    channel: str


class BM25Index:
    def __init__(self, bm25: BM25Okapi, chunks: list[Chunk]):
        self.bm25 = bm25
        self.chunks = chunks

    @classmethod
    def build(cls, chunks: list[Chunk]) -> "BM25Index":
        tokenized = [tokenize(c.text) for c in chunks]
        return cls(BM25Okapi(tokenized), chunks)

    def search(self, query: str, top_k: int) -> list[ScoredChunk]:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        if scores.size == 0:
            return []
        idx = np.argsort(scores)[::-1][:top_k]
        max_score = float(scores[idx[0]]) if idx.size > 0 else 1.0
        scale = max(max_score, 1e-6)
        return [
            ScoredChunk(chunk=self.chunks[i], score=float(scores[i] / scale), channel="bm25")
            for i in idx
            if scores[i] > 0
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "BM25Index":
        with path.open("rb") as f:
            return pickle.load(f)
