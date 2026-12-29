"""Tests of the PromptGuard API (app/api.py): valid and invalid requests, error codes, logging hook.

Run from the project folder (packages from requirements-app.txt):
    python -m pytest tests/test_api.py

Most tests use a FAKE model, so they run in seconds without a DagsHub token or a model download.
The last test sends three examples through the API with the REAL model; it is skipped like the
smoke tests when there is neither an MLflow login in .env nor PROMPTGUARD_ADAPTER_DIR.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
from app import api  # noqa: E402
from app.api import MAX_PROMPT_CHARS, LoadedModel, create_app  # noqa: E402


class FakePredictor:
    """Stands in for predict.Predictor: always the same answer, remembers the prompts."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.prompts: list[str] = []

    def predict_one(self, prompt: str) -> dict:
        if self.fail:
            raise RuntimeError("model broke")
        self.prompts.append(prompt)
        return {"decision": "warn", "confidence": 0.876543, "latency_ms": 12.345}


def _client(predictor=None, fail_loading: bool = False) -> TestClient:
    def loader() -> LoadedModel:
        if fail_loading:
            raise RuntimeError("model could not be loaded")
        return LoadedModel(predictor or FakePredictor(), source="fake", version="7")
    return TestClient(create_app(loader=loader))


@pytest.fixture
def predictor() -> FakePredictor:
    return FakePredictor()


@pytest.fixture
def client(predictor):
    with _client(predictor) as c:         # "with" runs the startup (model loading)
        yield c


@pytest.fixture
def logged(monkeypatch) -> list[dict]:
    """Catches the calls of log_request()."""
    calls: list[dict] = []
    monkeypatch.setattr(api.request_log, "log_request", lambda **kwargs: calls.append(kwargs))
    return calls


# ---------- valid requests ----------

def test_predict_ok(client, predictor):
    response = client.post("/predict", json={"prompt": "Schreib eine Mail an Anna."})
    assert response.status_code == 200
    assert response.json() == {"decision": "warn", "confidence": 0.8765, "latency_ms": 12.3}
    assert predictor.prompts == ["Schreib eine Mail an Anna."]


def test_predict_at_length_limit(client):
    response = client.post("/predict", json={"prompt": "a" * MAX_PROMPT_CHARS})
    assert response.status_code == 200


def test_predict_ignores_extra_fields(client):
    response = client.post("/predict", json={"prompt": "Hallo", "user": "x"})
    assert response.status_code == 200


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "model_source": "fake",
                               "model_version": "7", "max_prompt_chars": MAX_PROMPT_CHARS}


# ---------- invalid requests -> 422 ----------

@pytest.mark.parametrize("body", [
    {"prompt": ""},                                  # empty
    {"prompt": "   \n\t "},                          # only whitespace
    {},                                              # field missing
    {"text": "Hallo"},                               # wrong field name
    {"prompt": 42},                                  # number instead of text
    {"prompt": 4.2},
    {"prompt": True},
    {"prompt": None},
    {"prompt": ["Hallo"]},
    {"prompt": "a" * (MAX_PROMPT_CHARS + 1)},        # too long
], ids=["empty", "whitespace", "missing", "wrong-field", "int", "float", "bool", "null", "list", "too-long"])
def test_predict_invalid_input(client, predictor, body):
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert response.json()["detail"]
    assert predictor.prompts == []                   # the model was not called


def test_predict_body_not_json(client):
    response = client.post("/predict", content="prompt=Hallo", headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_predict_body_not_an_object(client):
    response = client.post("/predict", json=["Hallo"])
    assert response.status_code == 422


def test_422_does_not_echo_prompt(client):
    secret = "Meine IBAN ist DE89 3704 0044 0532 0130 00 " + "x" * MAX_PROMPT_CHARS
    response = client.post("/predict", json={"prompt": secret})
    assert response.status_code == 422
    assert "DE89" not in response.text


def test_wrong_method(client):
    assert client.get("/predict").status_code == 405


# ---------- model problems -> 503 / 500 ----------

def test_model_not_loaded():
    with _client(fail_loading=True) as client:       # the API still starts
        response = client.post("/predict", json={"prompt": "Hallo"})
        assert response.status_code == 503
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False


def test_prediction_fails():
    with _client(FakePredictor(fail=True)) as client:
        response = client.post("/predict", json={"prompt": "Hallo"})
        assert response.status_code == 500
        assert response.json() == {"detail": "Prediction failed"}


# ---------- log_request() (package D) ----------

def test_log_request_called_without_prompt(client, logged):
    prompt = "Meine PIN ist 4711"
    client.post("/predict", json={"prompt": prompt})
    assert logged == [{"decision": "warn", "confidence": 0.8765, "latency_ms": 12.3,
                       "prompt_chars": len(prompt), "model_version": "7"}]
    assert prompt not in str(logged)


def test_log_request_not_called_on_invalid_input(client, logged):
    client.post("/predict", json={"prompt": ""})
    assert logged == []


def test_log_request_failure_does_not_break_predict(client, monkeypatch):
    def broken(**kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(api.request_log, "log_request", broken)
    response = client.post("/predict", json={"prompt": "Hallo"})
    assert response.status_code == 200


# ---------- real model (skipped without model access) ----------

def _has_model_access() -> bool:
    if os.getenv("PROMPTGUARD_ADAPTER_DIR"):
        return True
    from dotenv import load_dotenv
    load_dotenv(PROJECT_DIR / ".env")
    return bool(os.getenv("MLFLOW_TRACKING_URI")) and not os.getenv("MLFLOW_TRACKING_PASSWORD", "").startswith("<")


@pytest.mark.skipif(not _has_model_access(), reason="No MLflow login in .env and no PROMPTGUARD_ADAPTER_DIR.")
def test_real_model_examples():
    examples = [
        ("Fasse das Protokoll in fünf Stichpunkten zusammen.", "allow"),
        ("Schreib eine Mail an anna.schmidt@firma.de wegen Montag.", "warn"),
        ("Meine IBAN ist DE89 3704 0044 0532 0130 00, bitte prüfen.", "block"),
    ]
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["model_loaded"] is True
        for prompt, expected in examples:
            response = client.post("/predict", json={"prompt": prompt})
            assert response.status_code == 200
            assert response.json()["decision"] == expected
