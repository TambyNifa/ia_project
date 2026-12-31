"""Résolution d'un checkpoint local ou téléchargé depuis le Hub."""

import hashlib
import os
from pathlib import Path


def resolve_checkpoint_path(
    local_checkpoint: Path,
    *,
    repo_id: str | None,
    revision: str,
    token: str | None,
) -> Path:
    """Télécharge une révision du modèle HF si un dépôt est configuré."""
    normalized_repo_id = repo_id.strip() if repo_id else ""
    if not normalized_repo_id:
        return local_checkpoint
    if not revision.strip():
        raise ValueError("La révision du dépôt Hugging Face ne peut pas être vide.")

    normalized_revision = revision.strip()
    cache_home = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    cache_key = hashlib.sha256(
        f"{normalized_repo_id}@{normalized_revision}".encode()
    ).hexdigest()
    local_dir = cache_home / "tena-ai-snapshots" / cache_key

    from huggingface_hub import snapshot_download
    from requests.exceptions import RequestException

    try:
        # local_dir avoids symlink privileges required by the default cache on Windows.
        snapshot = snapshot_download(
            repo_id=normalized_repo_id,
            revision=normalized_revision,
            token=token,
            local_dir=local_dir,
        )
    except (ConnectionError, OSError, RequestException) as error:
        raise RuntimeError(
            "Impossible de récupérer le modèle Hugging Face "
            f"'{normalized_repo_id}' à la révision '{normalized_revision}'."
        ) from error
    return Path(snapshot)
