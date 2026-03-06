from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from supportiq.utils.cache import InMemoryCache, RedisCache
from supportiq.utils.text import Chunk, hash_text

logger = logging.getLogger(__name__)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return vectors / norms


class Embedder:
    def __init__(
        self,
        openai_api_key: str | None,
        openai_embed_model: str,
        cache: InMemoryCache | RedisCache,
        fast_embeddings: bool = False,
    ):
        self.openai_api_key = openai_api_key
        self.openai_embed_model = openai_embed_model
        self.cache = cache
        self.fast_embeddings = fast_embeddings
        self._local_model: SentenceTransformer | None = None
        self._openai_client: OpenAI | None = None

        if openai_api_key:
            self._openai_client = OpenAI(api_key=openai_api_key)

    @property
    def uses_openai(self) -> bool:
        return self._openai_client is not None

    def _get_local_model(self) -> SentenceTransformer:
        if self.fast_embeddings:
            raise RuntimeError("Fast embedding mode enabled")
        if self._local_model is None:
            self._local_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._local_model

    @staticmethod
    def _hash_embed(text: str, dim: int = 384) -> list[float]:
        """Deterministic lightweight embedding fallback for offline/CI checks."""
        vec = np.zeros(dim, dtype=np.float32)
        tokens = text.lower().split()
        for token in tokens:
            slot = int(hash_text(token), 16) % dim
            vec[slot] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        missing_idx: list[int] = []
        for idx, text in enumerate(texts):
            key = f"embed:{hash_text(text)}"
            cached = self.cache.get(key)
            if cached is not None:
                vectors.append(cached)
            else:
                vectors.append([])
                missing_idx.append(idx)

        if missing_idx:
            missing_texts = [texts[i] for i in missing_idx]
            if self.uses_openai:
                resp = self._openai_client.embeddings.create(  # type: ignore[union-attr]
                    model=self.openai_embed_model,
                    input=missing_texts,
                )
                new_vecs = [item.embedding for item in resp.data]
            else:
                try:
                    model = self._get_local_model()
                    new_vecs = model.encode(missing_texts, normalize_embeddings=False).tolist()
                except Exception as exc:
                    logger.warning(
                        "Falling back to hash embeddings due to local model issue: %s",
                        str(exc),
                    )
                    new_vecs = [self._hash_embed(text) for text in missing_texts]

            for i, vec in zip(missing_idx, new_vecs, strict=False):
                vectors[i] = vec
                self.cache.set(f"embed:{hash_text(texts[i])}", vec)

        return np.asarray(vectors, dtype=np.float32)


@dataclass(slots=True)
class VectorHit:
    chunk: Chunk
    score: float
    channel: str


class VectorIndex:
    def __init__(self, index: faiss.Index, chunks: list[Chunk], embedder: Embedder):
        self.index = index
        self.chunks = chunks
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> VectorIndex:
        vectors = embedder.embed_texts([c.text for c in chunks])
        vectors = _normalize(vectors)
        dim = vectors.shape[1]
        idx = faiss.IndexFlatIP(dim)
        idx.add(vectors)
        return cls(index=idx, chunks=chunks, embedder=embedder)

    def search(self, query: str, top_k: int) -> list[VectorHit]:
        q = self.embedder.embed_texts([query])
        q = _normalize(q)
        scores, ids = self.index.search(q, top_k)
        out: list[VectorHit] = []
        for score, item_id in zip(scores[0], ids[0], strict=False):
            if item_id == -1:
                continue
            out.append(
                VectorHit(
                    chunk=self.chunks[int(item_id)],
                    score=float(max(score, 0.0)),
                    channel="vector",
                )
            )
        return out

    def save(self, index_path: Path, meta_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.chunks], f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, index_path: Path, meta_path: Path, embedder: Embedder) -> VectorIndex:
        index = faiss.read_index(str(index_path))
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in data]
        return cls(index=index, chunks=chunks, embedder=embedder)
