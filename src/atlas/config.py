"""Validated Atlas settings; secrets remain environment-only."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ATLAS_", extra="ignore")

    data_dir: Path = Field(default_factory=lambda: Path.home() / ".atlas")
    default_model: str = "ollama_chat/qwen2.5:7b"
    reviewer_models: tuple[str, ...] = (
        "ollama_chat/qwen2.5:7b",
        "deepseek/deepseek-chat",
    )
    default_budget_usd: float = Field(default=40.0, gt=0)
    execution_backend: Literal["docker", "modal"] = "docker"
    retrieval_max_iterations: int = Field(default=4, ge=1, le=20)
    retrieval_max_papers: int = Field(default=200, ge=1)


settings = Settings()
