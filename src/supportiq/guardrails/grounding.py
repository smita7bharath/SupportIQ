from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from supportiq.rag.prompts import JUDGE_PROMPT
from supportiq.utils.text import sentence_split, tokenize

JudgeCallable = Callable[[str, str], Awaitable[dict[str, Any] | None]]


def _sentence_supported(sentence: str, context_sentences: list[str]) -> bool:
    claim_tokens = set(tokenize(sentence))
    if not claim_tokens:
        return True
    for ctx in context_sentences:
        ctx_tokens = set(tokenize(ctx))
        overlap = len(claim_tokens & ctx_tokens) / max(len(claim_tokens), 1)
        if overlap >= 0.5:
            return True
    return False


async def verify_grounding(
    answer: str,
    contexts: list[str],
    judge: JudgeCallable | None = None,
) -> tuple[bool, float, list[str]]:
    all_context_sentences = []
    for ctx in contexts:
        all_context_sentences.extend(sentence_split(ctx))

    if judge is not None:
        user_prompt = (
            f"Context:\n{json.dumps(contexts, ensure_ascii=False)}\n\n"
            f"Answer:\n{answer}\n\nEvaluate support."
        )
        judged = await judge(JUDGE_PROMPT, user_prompt)
        if judged:
            score = float(judged.get("faithfulness", 0.0))
            unsupported = judged.get("unsupported_claims", [])
            if isinstance(unsupported, list):
                unsupported_claims = [str(x) for x in unsupported]
            else:
                unsupported_claims = []
            return score >= 0.6 and len(unsupported_claims) == 0, score, unsupported_claims

    unsupported: list[str] = []
    answer_sentences = sentence_split(answer)
    for s in answer_sentences:
        if not _sentence_supported(s, all_context_sentences):
            unsupported.append(s)
    faithfulness = 1.0 - (len(unsupported) / max(len(answer_sentences), 1))
    return len(unsupported) == 0, faithfulness, unsupported
