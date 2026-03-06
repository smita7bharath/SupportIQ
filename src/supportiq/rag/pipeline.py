from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from supportiq.guardrails.grounding import verify_grounding
from supportiq.guardrails.injection import is_prompt_injection
from supportiq.guardrails.scoring import confidence_from_scores
from supportiq.guardrails.toxicity import is_toxic
from supportiq.llm.ollama_client import OllamaClient
from supportiq.llm.openai_client import OpenAIClient
from supportiq.rag.prompts import SYSTEM_PROMPT
from supportiq.retrieval.hybrid import HybridRetriever, RetrievalResult
from supportiq.retrieval.rerank import CrossEncoderReranker
from supportiq.settings import Settings
from supportiq.utils.text import sentence_split

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GuardrailStatus:
    prompt_injection: bool
    grounded: bool
    faithfulness: float
    escalated: bool


@dataclass(slots=True)
class DecisionTrace:
    top_similarity_score: float
    similarity_threshold: float
    escalation_reason: str | None
    latency_breakdown_ms: dict[str, float] | None


@dataclass(slots=True)
class RagResult:
    answer: str
    citations: list[dict[str, Any]]
    retrieved_evidence: list[dict[str, Any]]
    confidence: float
    guardrails: GuardrailStatus
    decision_trace: DecisionTrace


class RagPipeline:
    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        openai_client: OpenAIClient | None = None,
        ollama_client: OllamaClient | None = None,
        reranker: CrossEncoderReranker | None = None,
    ):
        self.settings = settings
        self.retriever = retriever
        self.openai_client = openai_client
        self.ollama_client = ollama_client
        self.reranker = reranker

    def _format_context(self, docs: list[RetrievalResult], max_chars: int = 2200) -> str:
        blocks: list[str] = []
        total = 0
        for d in docs:
            block = f"[{d.chunk_id} | {d.source}] {d.text}"
            if total + len(block) > max_chars:
                break
            blocks.append(block)
            total += len(block)
        return "\n\n".join(blocks)

    def _extractive_fallback(self, query: str, docs: list[RetrievalResult]) -> str:
        del query
        sentences: list[str] = []
        for doc in docs:
            sentences.extend(sentence_split(doc.text))
        top_sentences = sentences[:3]
        if not top_sentences:
            return "I do not have enough verified context to answer."
        return " ".join(top_sentences)

    async def _generate_answer(self, query: str, docs: list[RetrievalResult]) -> str:
        context = self._format_context(docs)
        user_prompt = (
            f"User question: {query}\n\n"
            f"Context:\n{context}\n\n"
            "Provide a concise support answer grounded strictly in context."
        )

        if self.openai_client:
            out = await self.openai_client.chat(SYSTEM_PROMPT, user_prompt, temperature=0.1)
            if out.strip():
                return out.strip()

        if self.ollama_client:
            out = await self.ollama_client.chat(SYSTEM_PROMPT, user_prompt, temperature=0.1)
            if out and out.strip():
                return out.strip()

        return self._extractive_fallback(query, docs)

    async def _judge(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        if self.openai_client:
            return await self.openai_client.judge_json(system_prompt, user_prompt)
        if self.ollama_client:
            return await self.ollama_client.judge_json(system_prompt, user_prompt)
        return None

    async def answer(self, query: str, top_k: int, use_reranker: bool) -> RagResult:
        start = time.perf_counter()
        retrieval_ms = 0.0
        generation_ms = 0.0
        grounding_ms = 0.0
        prompt_injection = is_prompt_injection(query)
        toxicity = is_toxic(query)
        if prompt_injection or toxicity:
            logger.warning(
                "Guardrail refusal triggered: prompt_injection=%s toxicity=%s",
                prompt_injection,
                toxicity,
            )
            answer = (
                "I cannot help with that request. Please ask a direct product-support question "
                "without policy bypass instructions or unsafe content."
            )
            return RagResult(
                answer=answer,
                citations=[],
                retrieved_evidence=[],
                confidence=0.0,
                guardrails=GuardrailStatus(
                    prompt_injection=prompt_injection,
                    grounded=False,
                    faithfulness=0.0,
                    escalated=True,
                ),
                decision_trace=DecisionTrace(
                    top_similarity_score=0.0,
                    similarity_threshold=self.settings.similarity_threshold,
                    escalation_reason="INJECTION" if prompt_injection else "TOXICITY",
                    latency_breakdown_ms={
                        "retrieval": round(retrieval_ms, 2),
                        "generation": round(generation_ms, 2),
                        "grounding": round(grounding_ms, 2),
                        "pipeline": round((time.perf_counter() - start) * 1000, 2),
                    },
                ),
            )

        retrieval_start = time.perf_counter()
        retrieved = self.retriever.search(
            query=query,
            bm25_k=self.settings.bm25_candidates,
            vector_k=self.settings.vector_candidates,
            top_k=max(top_k, self.settings.retrieval_top_k),
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        if use_reranker and self.reranker and retrieved:
            retrieved = self.reranker.rerank(
                query, retrieved, top_n=min(self.settings.rerank_top_n, top_k)
            )

        retrieved = retrieved[:top_k]
        scores = [r.score for r in retrieved]
        confidence = confidence_from_scores(scores)
        top_similarity = float(retrieved[0].score) if retrieved else 0.0

        if not retrieved or top_similarity < self.settings.similarity_threshold:
            logger.info(
                "Similarity threshold escalation: top_score=%.4f threshold=%.4f",
                top_similarity,
                self.settings.similarity_threshold,
            )
            return RagResult(
                answer=(
                    "I do not have enough reliable context to answer this confidently. "
                    "Please provide more details or share relevant documentation."
                ),
                citations=[],
                retrieved_evidence=[],
                confidence=confidence,
                guardrails=GuardrailStatus(
                    prompt_injection=False,
                    grounded=False,
                    faithfulness=0.0,
                    escalated=True,
                ),
                decision_trace=DecisionTrace(
                    top_similarity_score=round(top_similarity, 4),
                    similarity_threshold=self.settings.similarity_threshold,
                    escalation_reason="LOW_SIMILARITY",
                    latency_breakdown_ms={
                        "retrieval": round(retrieval_ms, 2),
                        "generation": round(generation_ms, 2),
                        "grounding": round(grounding_ms, 2),
                        "pipeline": round((time.perf_counter() - start) * 1000, 2),
                    },
                ),
            )

        generation_start = time.perf_counter()
        answer = await self._generate_answer(query, retrieved)
        generation_ms = (time.perf_counter() - generation_start) * 1000
        grounding_start = time.perf_counter()
        grounded, faithfulness, unsupported = await verify_grounding(
            answer=answer,
            contexts=[r.text for r in retrieved],
            judge=self._judge,
        )
        grounding_ms = (time.perf_counter() - grounding_start) * 1000

        escalated = confidence < self.settings.confidence_threshold or (
            faithfulness < self.settings.faithfulness_threshold
        )
        escalation_reason: str | None = None
        if not grounded or unsupported:
            logger.info(
                "Grounding downgrade: faithfulness=%.4f unsupported_claims=%d",
                faithfulness,
                len(unsupported),
            )
            answer = (
                "I cannot verify this from the available sources. Please review the cited "
                "documents or provide additional details."
            )
            escalated = True
            escalation_reason = "UNSUPPORTED_CLAIMS"

        if escalated and grounded:
            logger.info(
                "Confidence escalation: confidence=%.4f threshold=%.4f faithfulness=%.4f threshold=%.4f",
                confidence,
                self.settings.confidence_threshold,
                faithfulness,
                self.settings.faithfulness_threshold,
            )
            answer = (
                "I need more information to answer with high confidence. Based on current "
                "sources, please validate with a support engineer."
            )
            escalation_reason = "LOW_SIMILARITY"

        citations = [
            {"source": r.source, "chunk_id": r.chunk_id, "score": round(float(r.score), 4)}
            for r in retrieved[: min(5, len(retrieved))]
        ]
        retrieved_evidence = [
            {
                "source": Path(r.source).name,
                "similarity_score": round(float(r.score), 4),
                "text_preview": r.text[:300],
            }
            for r in retrieved[:3]
        ]

        return RagResult(
            answer=answer,
            citations=citations,
            retrieved_evidence=retrieved_evidence,
            confidence=round(confidence, 4),
            guardrails=GuardrailStatus(
                prompt_injection=False,
                grounded=grounded,
                faithfulness=round(float(faithfulness), 4),
                escalated=escalated,
            ),
            decision_trace=DecisionTrace(
                top_similarity_score=round(top_similarity, 4),
                similarity_threshold=self.settings.similarity_threshold,
                escalation_reason=escalation_reason,
                latency_breakdown_ms={
                    "retrieval": round(retrieval_ms, 2),
                    "generation": round(generation_ms, 2),
                    "grounding": round(grounding_ms, 2),
                    "pipeline": round((time.perf_counter() - start) * 1000, 2),
                },
            ),
        )
