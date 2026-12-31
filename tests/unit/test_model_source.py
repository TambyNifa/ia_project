"""Tests de résolution des sources du checkpoint."""

import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import pytest

from app.ml.inference.model_source import resolve_checkpoint_path


def test_resolve_checkpoint_uses_local_path_without_repository() -> None:
    checkpoint = Path("models/xlm_roberta/best_model")

    resolved = resolve_checkpoint_path(
        checkpoint,
        repo_id=None,
        revision="main",
        token=None,
    )

    assert resolved == checkpoint


def test_resolve_checkpoint_downloads_configured_hub_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setenv("HF_HOME", str(tmp_path))

    def snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return "downloaded/snapshot"

    hub_module = ModuleType("huggingface_hub")
    hub_module.__path__ = []  # type: ignore[attr-defined]
    hub_module.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)

    resolved = resolve_checkpoint_path(
        Path("local"),
        repo_id=" owner/model ",
        revision="abc123",
        token="hf-test-token",
    )

    assert resolved == Path("downloaded/snapshot")
    assert calls == [
        {
            "repo_id": "owner/model",
            "revision": "abc123",
            "token": "hf-test-token",
            "local_dir": tmp_path
            / "tena-ai-snapshots"
            / sha256(b"owner/model@abc123").hexdigest(),
        }
    ]


def test_resolve_checkpoint_reports_hub_download_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub_module = ModuleType("huggingface_hub")
    hub_module.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setenv("HF_HOME", str(tmp_path))

    def fail_download(**kwargs: object) -> str:
        raise ConnectionError("private details")

    hub_module.snapshot_download = fail_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)

    with pytest.raises(RuntimeError, match="owner/model") as error:
        resolve_checkpoint_path(
            Path("local"),
            repo_id="owner/model",
            revision="main",
            token=None,
        )

    assert "private details" not in str(error.value)
