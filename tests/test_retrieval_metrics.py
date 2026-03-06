import asyncio
from pathlib import Path

from src.supportiq.eval.run_eval import run_eval


def test_retrieval_eval_schema(ensure_index: None) -> None:
    del ensure_index
    report_path = Path("data/eval/report_test.json")
    report = asyncio.run(
        run_eval(
            eval_path=Path("data/eval/queries.jsonl"),
            top_k=5,
            out_path=report_path,
            retrieval_only=True,
        )
    )

    assert report_path.exists()
    for key in ["num_queries", "top_k", "recall_at_k", "mrr", "faithfulness"]:
        assert key in report
    assert report["num_queries"] > 0
    assert report["top_k"] == 5
    assert 0.0 <= report["recall_at_k"] <= 1.0
    assert 0.0 <= report["mrr"] <= 1.0
    assert report["recall_at_k"] > 0.0
    assert report["mrr"] > 0.0
    assert report["faithfulness"] is None
