"""Point d'entrée de l'API FastAPI."""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.api.routes.prediction import router as prediction_router
from app.core.config import settings
from app.ml.inference.model_source import resolve_checkpoint_path
from app.ml.inference.xlm_roberta import XLMRobertaPredictor

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Charge le checkpoint local une fois et expose son état de disponibilité."""
    application.state.predictor = None
    application.state.model_load_error = None
    if not settings.enable_model_inference:
        application.state.model_load_error = (
            "Chargement du modèle désactivé par ENABLE_MODEL_INFERENCE."
        )
        LOGGER.warning(application.state.model_load_error)
        yield
        return

    try:
        checkpoint = resolve_checkpoint_path(
            Path(settings.xlm_roberta_model_path),
            repo_id=settings.hf_model_repo_id,
            revision=settings.hf_model_revision,
            token=os.getenv("HF_TOKEN"),
        )
        application.state.predictor = XLMRobertaPredictor.from_local(
            checkpoint,
            model_version=settings.xlm_roberta_model_version,
            max_length=settings.xlm_roberta_max_length,
        )
    except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
        application.state.model_load_error = str(error)
        LOGGER.exception("Impossible de charger le checkpoint XLM-RoBERTa.")
    yield


app = FastAPI(
    title=settings.app_name,
    description=(
        "API d'aide à l'analyse de la fiabilité d'informations. "
        "Les résultats sont des estimations, pas des vérifications factuelles."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(prediction_router)
