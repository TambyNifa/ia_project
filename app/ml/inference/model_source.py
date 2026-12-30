"""Résolution d'un checkpoint local ou téléchargé depuis le Hub."""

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

    from huggingface_hub import snapshot_download
    from requests.exceptions import RequestException

    try:
        snapshot = snapshot_download(
            repo_id=normalized_repo_id,
            revision=revision.strip(),
            token=token,
        )
    except (ConnectionError, OSError, RequestException) as error:
        raise RuntimeError(
            "Impossible de récupérer le modèle Hugging Face "
            f"'{normalized_repo_id}' à la révision '{revision.strip()}'."
        ) from error
    return Path(snapshot)
