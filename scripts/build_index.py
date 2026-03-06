import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    from supportiq.ingest.ingest import ingest_documents, save_chunks_jsonl
    from supportiq.retrieval.bm25 import BM25Index
    from supportiq.retrieval.vector import Embedder, VectorIndex
    from supportiq.settings import get_settings
    from supportiq.utils.cache import get_cache

    load_dotenv()
    settings = get_settings()
    chunks = ingest_documents(
        kb_path=settings.kb_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    index_dir = Path(settings.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    save_chunks_jsonl(chunks, index_dir / "chunks.jsonl")

    bm25 = BM25Index.build(chunks)
    bm25.save(index_dir / "bm25.pkl")

    cache = get_cache(settings.redis_url, settings.cache_ttl_seconds)
    embedder = Embedder(
        settings.openai_api_key,
        settings.openai_embed_model,
        cache,
        fast_embeddings=settings.supportiq_fast_embeddings,
    )
    vector = VectorIndex.build(chunks, embedder=embedder)
    vector.save(index_dir / "faiss.index", index_dir / "chunks_meta.json")

    print(f"Indexed {len(chunks)} chunks from {settings.kb_path}")
    print(f"Artifacts written to {index_dir}")


if __name__ == "__main__":
    main()
