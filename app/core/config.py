"""Configuration centralisée de l'application."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Paramètres chargés depuis l'environnement et le fichier .env."""

    app_name: str = "TENA AI"
    environment: str = "development"
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    database_url: str = "sqlite:///./tena_ai.db"
    model_path: str = "models/tena_ai.joblib"
    model_metadata_path: str = "models/model_metadata.json"
    xlm_roberta_model_path: str = "models/xlm_roberta/best_model"
    xlm_roberta_model_version: str = "xlm_roberta_v1"
    xlm_roberta_max_length: int = 256
    enable_model_inference: bool = True
    inference_backend: Literal["xlm_roberta", "tfidf"] = "xlm_roberta"
    tfidf_model_path: str = "models/tena_ai_x_fact_v1.joblib"
    tfidf_model_version: str = "x_fact_v1_tfidf"
    hf_model_repo_id: str | None = None
    hf_model_revision: str = "main"
    random_state: int = 42

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
