"""Client HTTP minimal pour le service FastAPI."""

import math
import os
from dataclasses import dataclass
from typing import Any

import httpx

PREDICTION_LABELS = ("PROBABLEMENT_FIABLE", "SUSPECT")
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


class APIClientError(RuntimeError):
    """Erreur de connexion ou réponse invalide du service d'analyse."""


@dataclass(frozen=True)
class PredictionResult:
    """Résultat validé renvoyé par l'API."""

    prediction: str
    scores: dict[str, float]
    model_version: str
    warning: str


def predict_text(text: str) -> PredictionResult:
    """Appelle l'API de prédiction et valide sa réponse."""
    base_url = os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).rstrip("/")
    try:
        response = httpx.post(
            f"{base_url}/predict",
            json={"text": text},
            timeout=90.0,
        )
    except httpx.RequestError as error:
        raise APIClientError(
            "Impossible de joindre l'API. Vérifiez qu'elle est démarrée "
            "et que API_BASE_URL est correct."
        ) from error

    if response.is_error:
        try:
            error_body: Any = response.json()
        except ValueError:
            error_body = None
        detail = error_body.get("detail") if isinstance(error_body, dict) else None
        message = str(detail) if detail else response.reason_phrase
        raise APIClientError(f"HTTP {response.status_code} : {message}")

    try:
        body: Any = response.json()
    except ValueError as error:
        raise APIClientError("L'API a renvoyé une réponse JSON invalide.") from error
    if not isinstance(body, dict):
        raise APIClientError("La réponse de l'API n'a pas le format attendu.")

    prediction = body.get("prediction")
    raw_scores = body.get("scores")
    model_version = body.get("model_version")
    warning = body.get("warning")
    if (
        prediction not in PREDICTION_LABELS
        or not isinstance(raw_scores, dict)
        or not isinstance(model_version, str)
        or not isinstance(warning, str)
        or set(raw_scores) != set(PREDICTION_LABELS)
    ):
        raise APIClientError("La réponse de l'API ne respecte pas le contrat.")

    scores: dict[str, float] = {}
    for label in PREDICTION_LABELS:
        score = raw_scores[label]
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0.0 <= score <= 1.0
        ):
            raise APIClientError("L'API a renvoyé un score invalide.")
        scores[label] = float(score)

    return PredictionResult(
        prediction=prediction,
        scores=scores,
        model_version=model_version,
        warning=warning,
    )
