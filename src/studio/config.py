"""Environment-driven settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///data/studio.db"
    auto_create_tables: bool = True
    runs_dir: Path = Path("runs")  # per-run artifacts: adapters, logs, model cards
    uploads_dir: Path = Path("data/uploads")  # datasets
    max_concurrent_jobs: int = Field(1, ge=1, le=8)
    python_executable: str | None = None  # interpreter used to launch training jobs

    hf_token: SecretStr | None = None  # only needed to push to the Hugging Face Hub
    hub_namespace: str | None = None
    mlflow_tracking_uri: str | None = None  # when set (and mlflow installed), metrics are mirrored

    api_key: SecretStr | None = None
    cors_origins: str = "http://localhost:5173"
    log_level: str = "INFO"

    @field_validator(
        "hf_token", "api_key", "hub_namespace", "mlflow_tracking_uri", "python_executable",
        mode="before",
    )  # fmt: skip
    @classmethod
    def _blank_is_none(cls, v):
        return None if isinstance(v, str) and not v.strip() else v


@lru_cache
def get_settings() -> Settings:
    return Settings()
