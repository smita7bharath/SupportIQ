from __future__ import annotations

from collections.abc import Iterable


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    if not expected_doc_ids:
        return 0.0
    top = set(retrieved_doc_ids[:k])
    return len(top & expected_doc_ids) / len(expected_doc_ids)


def mrr(retrieved_doc_ids: list[str], expected_doc_ids: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_doc_ids:
            return 1.0 / rank
    return 0.0


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return 0.0
    return sum(vals) / len(vals)
