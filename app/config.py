"""Application configuration loaded from the environment."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. Secrets come from the environment or Secret Manager."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["local", "production", "test"] = "local"
    log_level: str = "INFO"

    inventory_store: Literal["memory", "postgres"] = "memory"
    gemini_provider: Literal["mock", "vertex"] = "mock"
    embedding_provider: Literal["mock", "vertex"] = "mock"

    host: str = "0.0.0.0"
    port: int = 8080

    database_url: str = ""
    database_url_secret: str = ""

    google_cloud_project: str = ""
    google_cloud_location: str = "us-central1"
    gemini_model: str = "gemini-2.5-flash"
    embedding_model: str = "text-embedding-004"
    embedding_dimensions: int = 256

    discovery_api_token: str = ""

    mcp_allowed_hosts: str = "localhost,localhost:*,127.0.0.1,127.0.0.1:*,testserver,testserver:*"
    mcp_allowed_origins: str = "http://localhost:8080,http://127.0.0.1:8080"

    seed_on_startup: bool = True
    retrieval_top_k: int = 6
    max_ranking_candidates: int = 8

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.upper()

    @property
    def allowed_hosts(self) -> list[str]:
        return _split_csv(self.mcp_allowed_hosts)

    @property
    def allowed_origins(self) -> list[str]:
        return _split_csv(self.mcp_allowed_origins)

    @property
    def uses_mock_models(self) -> bool:
        return self.gemini_provider == "mock" and self.embedding_provider == "mock"


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    get_settings.cache_clear()
