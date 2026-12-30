"""Route d'inférence XLM-RoBERTa."""

import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.prediction import PredictionRequest, PredictionResponse

LOGGER = logging.getLogger(__name__)
router = APIRouter(tags=["prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    """Classe un texte avec le modèle local chargé au démarrage."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle d'inférence n'est pas prêt.",
        )

    try:
        result = predictor.predict(payload.text)
    except (OSError, RuntimeError, ValueError) as error:
        LOGGER.exception("Échec de l'inférence XLM-RoBERTa.")
        raise HTTPException(
            status_code=500,
            detail="L'inférence a échoué.",
        ) from error

    return PredictionResponse(**result)
