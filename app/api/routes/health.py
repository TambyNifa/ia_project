"""Route de vérification de disponibilité."""

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(tags=["system"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Retourne l'état de disponibilité de l'API."""
    return {"status": "ok", "service": "tena-ai"}


@router.get("/ready")
def readiness_check(request: Request) -> dict[str, str]:
    """Indique si le modèle requis par l'inférence est chargé."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle d'inférence n'est pas prêt.",
        )
    return {"status": "ready", "model_version": predictor.model_version}
