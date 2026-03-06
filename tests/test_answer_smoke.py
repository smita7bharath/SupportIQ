from fastapi.testclient import TestClient

from supportiq.api import app


def test_answer_smoke(ensure_index: None) -> None:
    del ensure_index
    payload = {
        "query": "How do I reset MFA for an employee?",
        "top_k": 5,
        "use_reranker": False,
    }
    with TestClient(app) as client:
        response = client.post("/answer", json=payload)

    assert response.status_code == 200
    body = response.json()
    for key in ["answer", "citations", "confidence", "guardrails", "latency_ms"]:
        assert key in body

    escalated = bool(body["guardrails"].get("escalated"))
    assert isinstance(body["citations"], list)
    assert (len(body["citations"]) > 0) or escalated
    if len(body["citations"]) == 0:
        assert body["confidence"] < 0.9
