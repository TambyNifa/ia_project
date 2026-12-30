"""Tests du client HTTP utilisé par Streamlit."""

import httpx
import pytest

from frontend import api_client


def make_response(status_code: int, body: object, url: str) -> httpx.Response:
    request = httpx.Request("POST", url)
    return httpx.Response(status_code, json=body, request=request)


def test_predict_text_uses_configured_api_and_parses_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: dict[str, object] = {}

    def fake_post(url: str, *, json: dict[str, str], timeout: float) -> httpx.Response:
        requested.update({"url": url, "json": json, "timeout": timeout})
        return make_response(
            200,
            {
                "prediction": "SUSPECT",
                "scores": {"PROBABLEMENT_FIABLE": 0.15, "SUSPECT": 0.85},
                "model_version": "test-model",
                "warning": "Estimation algorithmique.",
            },
            url,
        )

    monkeypatch.setenv("API_BASE_URL", "http://api:8000/")
    monkeypatch.setattr(api_client.httpx, "post", fake_post)

    result = api_client.predict_text("Texte à analyser")

    assert requested == {
        "url": "http://api:8000/predict",
        "json": {"text": "Texte à analyser"},
        "timeout": 90.0,
    }
    assert result.prediction == "SUSPECT"
    assert result.scores == {"PROBABLEMENT_FIABLE": 0.15, "SUSPECT": 0.85}
    assert result.model_version == "test-model"


def test_predict_text_surfaces_api_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        return make_response(503, {"detail": "Modèle non prêt."}, url)

    monkeypatch.setattr(api_client.httpx, "post", fake_post)

    with pytest.raises(api_client.APIClientError, match="HTTP 503"):
        api_client.predict_text("Texte")


def test_predict_text_surfaces_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_request(url: str, **kwargs: object) -> httpx.Response:
        request = httpx.Request("POST", url)
        raise httpx.ConnectError("Connection refused", request=request)

    monkeypatch.setattr(api_client.httpx, "post", fail_request)

    with pytest.raises(api_client.APIClientError, match="Impossible de joindre"):
        api_client.predict_text("Texte")


def test_predict_text_rejects_malformed_success_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        return make_response(200, {"prediction": "SUSPECT"}, url)

    monkeypatch.setattr(api_client.httpx, "post", fake_post)

    with pytest.raises(api_client.APIClientError, match="ne respecte pas le contrat"):
        api_client.predict_text("Texte")
