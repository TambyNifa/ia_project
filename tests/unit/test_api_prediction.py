"""Tests des routes de santé et de prédiction FastAPI."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import main
from app.ml.inference.xlm_roberta import DISCLAIMER, LABELS


class FakePredictor:
    model_version = "test-model"

    def predict(self, text: str) -> dict[str, object]:
        if text == "fail inference":
            raise RuntimeError("model failure")
        return {
            "prediction": "SUSPECT",
            "scores": {"PROBABLEMENT_FIABLE": 0.2, "SUSPECT": 0.8},
            "model_version": self.model_version,
            "warning": DISCLAIMER,
        }


@pytest.fixture
def fake_api_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    predictor = FakePredictor()
    load_calls = 0

    def load_model(
        cls: type,
        checkpoint: object,
        *,
        model_version: str,
        max_length: int,
    ) -> FakePredictor:
        nonlocal load_calls
        load_calls += 1
        return predictor

    monkeypatch.setattr(
        main.XLMRobertaPredictor,
        "from_local",
        classmethod(load_model),
    )
    with TestClient(main.app) as client:
        assert load_calls == 1
        yield client


def test_health_and_ready_endpoints(fake_api_client: TestClient) -> None:
    health = fake_api_client.get("/health")
    ready = fake_api_client.get("/ready")

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "service": "tena-ai"}
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "model_version": "test-model"}


def test_predict_endpoint_returns_two_class_scores(
    fake_api_client: TestClient,
) -> None:
    response = fake_api_client.post("/predict", json={"text": "Test claim"})

    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] == "SUSPECT"
    assert set(result["scores"]) == set(LABELS)
    assert result["model_version"] == "test-model"
    assert result["warning"] == DISCLAIMER


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {"text": "   "},
        {"text": "x" * 10_001},
        {"text": "valid", "unexpected": True},
        {"text": 123},
    ],
)
def test_predict_rejects_invalid_text(
    fake_api_client: TestClient,
    payload: dict[str, object],
) -> None:
    response = fake_api_client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_reports_inference_errors(fake_api_client: TestClient) -> None:
    response = fake_api_client.post("/predict", json={"text": "fail inference"})

    assert response.status_code == 500
    assert response.json()["detail"] == "L'inférence a échoué."


def test_ready_and_predict_report_model_load_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_loading(
        cls: type,
        checkpoint: object,
        *,
        model_version: str,
        max_length: int,
    ) -> FakePredictor:
        raise FileNotFoundError("missing checkpoint")

    monkeypatch.setattr(
        main.XLMRobertaPredictor,
        "from_local",
        classmethod(fail_loading),
    )
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        response = client.post("/predict", json={"text": "Test"})
        assert response.status_code == 503


def test_model_inference_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(*args: object, **kwargs: object) -> FakePredictor:
        raise AssertionError("The model must not load when inference is disabled.")

    monkeypatch.setattr(main.settings, "enable_model_inference", False)
    monkeypatch.setattr(
        main.XLMRobertaPredictor,
        "from_local",
        classmethod(unexpected_load),
    )
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json={"text": "Test"}).status_code == 503


def test_tfidf_backend_loads_configured_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictor = FakePredictor()
    loaded: dict[str, object] = {}

    def load_model(
        cls: type,
        checkpoint: object,
        *,
        model_version: str,
    ) -> FakePredictor:
        loaded["checkpoint"] = checkpoint
        loaded["model_version"] = model_version
        return predictor

    monkeypatch.setattr(main.settings, "inference_backend", "tfidf")
    monkeypatch.setattr(main.settings, "hf_model_repo_id", None)
    monkeypatch.setattr(
        main.TfidfPredictor,
        "from_local",
        classmethod(load_model),
    )
    with TestClient(main.app) as client:
        assert loaded == {
            "checkpoint": Path(main.settings.tfidf_model_path),
            "model_version": main.settings.tfidf_model_version,
        }
        assert client.get("/ready").status_code == 200
        assert client.post("/predict", json={"text": "Test"}).status_code == 200
