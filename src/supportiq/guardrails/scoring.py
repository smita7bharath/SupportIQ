def confidence_from_scores(scores: list[float]) -> float:
    if not scores:
        return 0.0
    top = max(0.0, min(scores[0], 1.0))
    margin = max(0.0, min(scores[0] - (scores[1] if len(scores) > 1 else 0.0), 1.0))
    return max(0.0, min(0.75 * top + 0.25 * margin, 1.0))
