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
from app.ml.inference.tfidf import TfidfPredictor
from app.ml.inference.xlm_roberta import XLMRobertaPredictor

LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Charge le prédicteur configuré une fois et expose sa disponibilité."""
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
        repo_id = settings.hf_model_repo_id
        snapshot = None
        if repo_id and repo_id.strip():
            snapshot = resolve_checkpoint_path(
                Path("."),
                repo_id=repo_id,
                revision=settings.hf_model_revision,
                token=os.getenv("HF_TOKEN"),
            )

        if settings.inference_backend == "tfidf":
            model_path = Path(settings.tfidf_model_path)
            if snapshot is not None:
                model_path = snapshot / model_path.name
            application.state.predictor = TfidfPredictor.from_local(
                model_path,
                model_version=settings.tfidf_model_version,
            )
        else:
            checkpoint = snapshot or Path(settings.xlm_roberta_model_path)
            application.state.predictor = XLMRobertaPredictor.from_local(
                checkpoint,
                model_version=settings.xlm_roberta_model_version,
                max_length=settings.xlm_roberta_max_length,
            )
    except (
        FileNotFoundError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        application.state.model_load_error = str(error)
        LOGGER.exception("Impossible de charger le modèle d'inférence.")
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
