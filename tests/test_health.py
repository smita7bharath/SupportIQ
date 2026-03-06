from fastapi.testclient import TestClient

from supportiq.api import app


def test_health_endpoint(ensure_index: None) -> None:
    del ensure_index
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
