from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from supportiq.llm.ollama_client import OllamaClient
from supportiq.llm.openai_client import OpenAIClient
from supportiq.rag.pipeline import RagPipeline
from supportiq.retrieval.bm25 import BM25Index
from supportiq.retrieval.hybrid import HybridRetriever
from supportiq.retrieval.rerank import CrossEncoderReranker
from supportiq.retrieval.vector import Embedder, VectorIndex
from supportiq.settings import get_settings
from supportiq.utils.cache import get_cache

from .metrics import mean, mrr, recall_at_k


def load_eval_queries(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


async def run_eval(
    eval_path: Path, top_k: int, out_path: Path, retrieval_only: bool = False
) -> dict:
    settings = get_settings()
    cache = get_cache(settings.redis_url, settings.cache_ttl_seconds)
    embedder = Embedder(
        settings.openai_api_key,
        settings.openai_embed_model,
        cache,
        fast_embeddings=settings.supportiq_fast_embeddings,
    )
    bm25 = BM25Index.load(settings.index_dir / "bm25.pkl")
    vector = VectorIndex.load(
        settings.index_dir / "faiss.index", settings.index_dir / "chunks_meta.json", embedder
    )
    retriever = HybridRetriever(bm25, vector, cache)
    reranker = CrossEncoderReranker() if settings.enable_reranker else None

    openai_client = (
        OpenAIClient(settings.openai_api_key, settings.openai_chat_model)
        if settings.openai_api_key
        else None
    )
    ollama_client = OllamaClient(settings.ollama_base_url, settings.ollama_model)
    pipeline = RagPipeline(settings, retriever, openai_client, ollama_client, reranker)

    records = load_eval_queries(eval_path)
    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    faithfulness_scores: list[float] = []

    for rec in records:
        query = rec["query"]
        expected = set(rec.get("expected_doc_ids", []))
        retrieved = retriever.search(
            query=query,
            bm25_k=settings.bm25_candidates,
            vector_k=settings.vector_candidates,
            top_k=top_k,
        )
        retrieved_doc_ids = [r.doc_id for r in retrieved]
        recall_scores.append(recall_at_k(retrieved_doc_ids, expected, k=top_k))
        mrr_scores.append(mrr(retrieved_doc_ids, expected))

        if not retrieval_only:
            answer = await pipeline.answer(query=query, top_k=top_k, use_reranker=False)
            faithfulness_scores.append(answer.guardrails.faithfulness)

    report = {
        "num_queries": len(records),
        "top_k": top_k,
        "recall_at_k": round(mean(recall_scores), 4),
        "mrr": round(mean(mrr_scores), 4),
        "faithfulness": round(mean(faithfulness_scores), 4) if not retrieval_only else None,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SupportIQ evaluation")
    parser.add_argument("--eval-path", default="data/eval/queries.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-path", default="data/eval/report.json")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    report = asyncio.run(
        run_eval(
            Path(args.eval_path),
            args.top_k,
            Path(args.out_path),
            retrieval_only=args.retrieval_only,
        )
    )
    print("\nSupportIQ Evaluation")
    print("-------------------")
    print(f"Queries      : {report['num_queries']}")
    print(f"Recall@{report['top_k']}   : {report['recall_at_k']:.4f}")
    print(f"MRR          : {report['mrr']:.4f}")
    if report["faithfulness"] is None:
        print("Faithfulness : skipped (retrieval-only mode)")
    else:
        print(f"Faithfulness : {report['faithfulness']:.4f}")
    print(f"Saved report : {args.out_path}")


if __name__ == "__main__":
    main()
