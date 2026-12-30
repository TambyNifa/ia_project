"""Inférence légère avec un pipeline TF-IDF et régression logistique."""

import math
import pickle
from pathlib import Path
from typing import Any

from app.ml.inference.common import DISCLAIMER, LABELS
from app.ml.preprocessing.text import clean_text


class TfidfPredictor:
    """Charge un pipeline TF-IDF entraîné et retourne ses scores binaires."""

    def __init__(self, *, model: Any, model_version: str) -> None:
        self.model = model
        self.classes = tuple(str(label) for label in model.classes_)
        self.model_version = model_version

    @classmethod
    def from_local(cls, checkpoint: Path, *, model_version: str) -> "TfidfPredictor":
        """Charge un artefact joblib local créé par le pipeline TENA AI."""
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Artefact TF-IDF introuvable : {checkpoint}")

        import joblib

        try:
            model = joblib.load(checkpoint)
        except (
            AttributeError,
            EOFError,
            ImportError,
            KeyError,
            OSError,
            pickle.UnpicklingError,
            TypeError,
            ValueError,
        ) as error:
            raise RuntimeError("Impossible de charger l'artefact TF-IDF.") from error

        classes = tuple(str(label) for label in getattr(model, "classes_", ()))
        if len(classes) != len(LABELS) or set(classes) != set(LABELS):
            raise ValueError(
                "Le pipeline doit contenir exactement les labels "
                f"{', '.join(LABELS)}."
            )
        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError("Le pipeline doit fournir predict_proba().")

        return cls(model=model, model_version=model_version)

    def predict(self, text: str) -> dict[str, object]:
        """Retourne les scores du pipeline pour un texte non vide."""
        cleaned_text = clean_text(text)
        if not cleaned_text:
            raise ValueError("Le texte doit contenir du contenu.")

        probabilities = self.model.predict_proba([cleaned_text])[0]
        if len(probabilities) != len(self.classes) or not all(
            math.isfinite(float(score)) and 0.0 <= float(score) <= 1.0
            for score in probabilities
        ):
            raise RuntimeError("Le pipeline a retourné des scores invalides.")

        scores = {
            label: float(score) for label, score in zip(self.classes, probabilities)
        }
        if not math.isclose(sum(scores.values()), 1.0, abs_tol=1e-5):
            raise RuntimeError("Les scores du pipeline ne sont pas normalisés.")

        prediction = max(LABELS, key=lambda label: scores[label])
        return {
            "prediction": prediction,
            "scores": scores,
            "model_version": self.model_version,
            "warning": DISCLAIMER,
        }
