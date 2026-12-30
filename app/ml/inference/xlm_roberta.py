"""Inférence CPU avec un checkpoint XLM-RoBERTa local."""

import math
from pathlib import Path
from typing import Any

from app.ml.preprocessing.text import clean_text

LABELS = ("PROBABLEMENT_FIABLE", "SUSPECT")
DISCLAIMER = (
    "Les résultats sont des estimations algorithmiques et ne constituent "
    "pas une vérification factuelle."
)


class XLMRobertaPredictor:
    """Garde en mémoire le tokenizer et le modèle chargés depuis le disque."""

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        torch: Any,
        model_version: str,
        max_length: int,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.torch = torch
        self.model_version = model_version
        self.max_length = max_length

    @classmethod
    def from_local(
        cls,
        checkpoint: Path,
        *,
        model_version: str,
        max_length: int,
    ) -> "XLMRobertaPredictor":
        """Charge uniquement un checkpoint présent localement, sans réseau."""
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint}")
        if max_length < 1:
            raise ValueError("La longueur maximale doit être positive.")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint,
            local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint,
            local_files_only=True,
        )
        config = model.config
        id_to_label = config.id2label
        configured_labels = tuple(
            id_to_label.get(index, id_to_label.get(str(index)))
            for index in range(len(LABELS))
        )
        if config.num_labels != len(LABELS) or configured_labels != LABELS:
            raise ValueError(
                "Le checkpoint doit contenir exactement les labels "
                f"{', '.join(LABELS)} dans cet ordre."
            )

        model.to(torch.device("cpu"))
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            torch=torch,
            model_version=model_version,
            max_length=max_length,
        )

    def predict(self, text: str) -> dict[str, object]:
        """Retourne les scores des deux classes pour un texte non vide."""
        cleaned_text = clean_text(text)
        if not cleaned_text:
            raise ValueError("Le texte doit contenir du contenu.")

        inputs = self.tokenizer(
            cleaned_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            probabilities = (
                self.torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()
            )

        if len(probabilities) != len(LABELS) or not all(
            math.isfinite(float(score)) for score in probabilities
        ):
            raise RuntimeError("Le modèle a retourné des scores invalides.")

        scores = {
            label: float(probability)
            for label, probability in zip(LABELS, probabilities)
        }
        prediction = max(LABELS, key=lambda label: scores[label])
        return {
            "prediction": prediction,
            "scores": scores,
            "model_version": self.model_version,
            "warning": DISCLAIMER,
        }
