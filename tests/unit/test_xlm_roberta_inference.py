"""Tests du chargeur et de l'inférence XLM-RoBERTa sans téléchargement."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from app.ml.inference.xlm_roberta import (
    DISCLAIMER,
    LABELS,
    XLMRobertaPredictor,
)

CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "models" / "xlm_roberta" / "best_model"
)


class FakeProbabilities:
    def __getitem__(self, index: int) -> "FakeProbabilities":
        assert index == 0
        return self

    def detach(self) -> "FakeProbabilities":
        return self

    def cpu(self) -> "FakeProbabilities":
        return self

    def tolist(self) -> list[float]:
        return [0.2, 0.8]


class FakeModel:
    def __init__(self, labels: tuple[str, ...] = LABELS) -> None:
        self.config = SimpleNamespace(
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
        )
        self.device = None
        self.evaluating = False

    def to(self, device: str) -> "FakeModel":
        self.device = device
        return self

    def eval(self) -> None:
        self.evaluating = True

    def __call__(self, **inputs: object) -> SimpleNamespace:
        assert inputs == {"input_ids": "tokens"}
        return SimpleNamespace(logits="logits")


def install_fake_transformer_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    labels: tuple[str, ...] = LABELS,
) -> tuple[FakeModel, list[tuple[str, dict[str, object]]]]:
    model = FakeModel(labels)
    calls: list[tuple[str, dict[str, object]]] = []
    tokenizer = lambda text, **kwargs: {"input_ids": "tokens"}

    class FakeAutoLoader:
        @classmethod
        def from_pretrained(cls, checkpoint: Path, **kwargs: object) -> object:
            calls.append((str(checkpoint), kwargs))
            return tokenizer if cls.__name__ == "FakeTokenizer" else model

    class FakeTokenizer(FakeAutoLoader):
        pass

    class FakeAutoModel(FakeAutoLoader):
        pass

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = FakeTokenizer
    transformers.AutoModelForSequenceClassification = FakeAutoModel

    torch = ModuleType("torch")
    torch.device = lambda name: name
    torch.inference_mode = nullcontext
    torch.softmax = lambda logits, dim: FakeProbabilities()

    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return model, calls


def test_loads_only_local_two_class_model_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "best_model"
    checkpoint.mkdir()
    model, calls = install_fake_transformer_modules(monkeypatch)

    predictor = XLMRobertaPredictor.from_local(
        checkpoint,
        model_version="test-model",
        max_length=256,
    )

    assert predictor.model is model
    assert model.device == "cpu"
    assert model.evaluating is True
    assert len(calls) == 2
    assert all(call_path == str(checkpoint) for call_path, _ in calls)
    assert all(kwargs == {"local_files_only": True} for _, kwargs in calls)
    assert tuple(model.config.id2label.values()) == LABELS


def test_rejects_checkpoint_with_unexpected_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "best_model"
    checkpoint.mkdir()
    install_fake_transformer_modules(
        monkeypatch,
        labels=("PROBABLEMENT_FIABLE", "SUSPECT", "DIFFICILE_A_DETERMINER"),
    )

    with pytest.raises(ValueError, match="exactement les labels"):
        XLMRobertaPredictor.from_local(
            checkpoint,
            model_version="test-model",
            max_length=256,
        )


def test_predict_returns_both_scores_and_disclaimer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "best_model"
    checkpoint.mkdir()
    install_fake_transformer_modules(monkeypatch)
    predictor = XLMRobertaPredictor.from_local(
        checkpoint,
        model_version="test-model",
        max_length=256,
    )
    received_text: list[str] = []
    predictor.tokenizer = lambda text, **kwargs: (
        received_text.append(text) or {"input_ids": "tokens"}
    )

    result = predictor.predict("  Un <b>texte</b> à évaluer.  ")

    assert received_text == ["Un texte à évaluer."]
    assert result == {
        "prediction": "SUSPECT",
        "scores": {"PROBABLEMENT_FIABLE": 0.2, "SUSPECT": 0.8},
        "model_version": "test-model",
        "warning": DISCLAIMER,
    }


def test_predict_rejects_empty_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "best_model"
    checkpoint.mkdir()
    install_fake_transformer_modules(monkeypatch)
    predictor = XLMRobertaPredictor.from_local(
        checkpoint,
        model_version="test-model",
        max_length=256,
    )

    with pytest.raises(ValueError, match="contenu"):
        predictor.predict(" <p> </p> ")


@pytest.mark.skipif(
    not CHECKPOINT.is_dir(),
    reason="Checkpoint local absent ; aucun téléchargement automatique n'est permis.",
)
def test_loads_real_local_checkpoint_without_network() -> None:
    predictor = XLMRobertaPredictor.from_local(
        CHECKPOINT,
        model_version="xlm_roberta_v1",
        max_length=256,
    )

    assert predictor.model.config.num_labels == 2
    assert tuple(predictor.model.config.id2label.values()) == LABELS
