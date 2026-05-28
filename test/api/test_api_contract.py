import pytest

pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from src.api.app import create_app


def test_health_contract():
    client = TestClient(create_app())
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "default_model" in payload


def test_models_contract():
    client = TestClient(create_app())
    response = client.get("/models")

    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload, list)

    if payload:
        model = payload[0]
        assert "name" in model
        assert "model_type" in model
        assert "model_hash" in model
