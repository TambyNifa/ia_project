"""Contrats Pydantic de l'API de prédiction."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PredictionLabel = Literal["PROBABLEMENT_FIABLE", "SUSPECT"]


class PredictionRequest(BaseModel):
    """Texte à analyser."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=10_000)

    @field_validator("text")
    @classmethod
    def require_non_whitespace_text(cls, value: str) -> str:
        """Refuse les textes vides ou composés uniquement d'espaces."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Le texte ne peut pas être vide.")
        return stripped


class PredictionScores(BaseModel):
    """Scores des deux seules classes présentes dans le checkpoint."""

    PROBABLEMENT_FIABLE: float = Field(ge=0.0, le=1.0)
    SUSPECT: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Résultat et avertissement scientifique associés à une prédiction."""

    prediction: PredictionLabel
    scores: PredictionScores
    model_version: str
    warning: str
