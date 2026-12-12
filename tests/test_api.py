from fastapi.testclient import TestClient

import main
from config import settings

client = TestClient(main.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_info_reports_configured_model():
    response = client.get("/api/info")
    assert response.status_code == 200
    assert response.json()["model"] == settings.llm_model


def test_query_rejects_empty_question():
    response = client.post("/api/query", json={"query": ""})
    assert response.status_code == 422
