"""Tests du prédicteur TF-IDF compact."""

from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml.inference.common import DISCLAIMER, LABELS
from app.ml.inference.tfidf import TfidfPredictor


def train_pipeline(labels: tuple[str, ...] = LABELS) -> Pipeline:
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(random_state=0)),
        ]
    )
    examples_by_label = {
        "PROBABLEMENT_FIABLE": "official verified report",
        "SUSPECT": "rumor false claim",
        "DIFFICILE_A_DETERMINER": "unclear information",
    }
    model.fit(
        [examples_by_label[label] for label in labels],
        list(labels),
    )
    return model


def test_tfidf_predictor_returns_only_the_two_trained_scores(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "model.joblib"
    joblib.dump(train_pipeline(), artifact)

    predictor = TfidfPredictor.from_local(artifact, model_version="test-tfidf")
    result = predictor.predict("An official verified report")

    assert result["prediction"] in LABELS
    assert set(result["scores"]) == set(LABELS)
    assert sum(result["scores"].values()) == pytest.approx(1.0)
    assert result["model_version"] == "test-tfidf"
    assert result["warning"] == DISCLAIMER


def test_tfidf_predictor_rejects_three_class_artifacts(tmp_path: Path) -> None:
    artifact = tmp_path / "model.joblib"
    labels = (*LABELS, "DIFFICILE_A_DETERMINER")
    joblib.dump(train_pipeline(labels), artifact)

    with pytest.raises(ValueError, match="exactement les labels"):
        TfidfPredictor.from_local(artifact, model_version="invalid")
