"""Testes da API FastAPI (TestClient)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from churn.api.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "model_loaded" in body


def test_predict_validation_rejects_invalid_payload() -> None:
    with TestClient(app) as client:
        resp = client.post("/predict", json={"gender": "Other"})
        assert resp.status_code == 422


def test_predict_returns_503_or_200(sample_payload: dict) -> None:
    """
    Sem artefatos treinados -> 503 (esperado em CI).
    Com artefatos -> 200 com probabilidade válida.
    """
    with TestClient(app) as client:
        resp = client.post("/predict", json=sample_payload)
        assert resp.status_code in (200, 503)
        if resp.status_code == 200:
            body = resp.json()
            assert 0.0 <= body["churn_probability"] <= 1.0
            assert body["churn_class"] in (0, 1)
