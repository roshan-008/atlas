"""Hydra-style hierarchical configuration without a hard Hydra dependency."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, Field, field_validator


class SubsystemConfig(BaseModel):
    provider: str
    enabled: bool = True
    options: dict[str, Any] = Field(default_factory=dict)


class RetrievalConfig(BaseModel):
    providers: tuple[str, ...] = ("semantic_scholar", "arxiv")
    max_results: int = Field(default=20, ge=1, le=1000)
    ranker: str = "ranker_v2"
    cache: bool = True
    options: dict[str, Any] = Field(default_factory=dict)


class KnowledgeConfig(BaseModel):
    provider: str = "atlas_fact_store"
    require_grounding: bool = True
    contradiction_policy: Literal["keep", "drop", "quarantine"] = "keep"
    options: dict[str, Any] = Field(default_factory=dict)


class ExecutionConfig(BaseModel):
    backend: Literal["local", "docker", "modal", "ray"] = "local"
    max_parallel: int = Field(default=1, ge=1)
    default_budget_usd: float = Field(default=40.0, gt=0)
    options: dict[str, Any] = Field(default_factory=dict)


class EvaluationConfig(BaseModel):
    suites: tuple[str, ...] = ("retro_novelty",)
    bars: dict[str, float] = Field(default_factory=dict)
    output_format: Literal["json", "markdown", "both"] = "both"
    options: dict[str, Any] = Field(default_factory=dict)


class WorkflowConfig(BaseModel):
    name: str = "atlas_research_os"
    version: str = "1"
    checkpoint: bool = True
    retry_default: int = Field(default=0, ge=0, le=10)
    options: dict[str, Any] = Field(default_factory=dict)


class TrackingConfig(BaseModel):
    experiment_name: str = "atlas"
    root: Path = Path("runs")
    log_artifacts: bool = True
    mirror_mlflow: bool = False
    mirror_wandb: bool = False


class ArtifactConfig(BaseModel):
    root: Path = Path("artifacts")
    retention_policy: Literal["keep_all", "manual"] = "keep_all"


class AtlasConfig(BaseModel):
    """One validated config object for the full platform."""

    profile: str = "default"
    seed: int = 0
    data_dir: Path = Path(".atlas")
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    knowledge: KnowledgeConfig = Field(default_factory=KnowledgeConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    artifacts: ArtifactConfig = Field(default_factory=ArtifactConfig)
    subsystems: dict[str, SubsystemConfig] = Field(default_factory=dict)

    @field_validator("profile")
    @classmethod
    def profile_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("profile must not be blank")
        return value


def default_config() -> AtlasConfig:
    return AtlasConfig()


def load_config(
    path: str | Path | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> AtlasConfig:
    """Load config with recursive `extends` support and dot-path overrides.

    Supported file formats: TOML and JSON. A config may include:
        extends = "base.toml"
    or:
        extends = ["base.toml", "local.toml"]
    Later files and overrides win.
    """

    payload: dict[str, Any] = {}
    if path is not None:
        payload = _load_with_extends(Path(path), seen=set())
    if overrides:
        payload = _deep_merge(payload, _expand_dot_overrides(overrides))
    payload = _interpolate_env(payload)
    return AtlasConfig.model_validate(payload)


def config_hash(config: AtlasConfig | Mapping[str, Any]) -> str:
    if isinstance(config, AtlasConfig):
        payload = config.model_dump(mode="json")
    else:
        payload = dict(config)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _load_with_extends(path: Path, *, seen: set[Path]) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path in seen:
        raise ValueError(f"config extends cycle detected at {path}")
    seen.add(path)
    payload = _read_config(path)
    parent_refs = payload.pop("extends", [])
    if isinstance(parent_refs, str):
        parent_refs = [parent_refs]
    if not isinstance(parent_refs, list):
        raise ValueError("extends must be a string or list of strings")
    merged: dict[str, Any] = {}
    for ref in parent_refs:
        parent = (path.parent / ref).resolve()
        merged = _deep_merge(merged, _load_with_extends(parent, seen=seen))
    return _deep_merge(merged, payload)


def _read_config(path: Path) -> dict[str, Any]:
    if path.suffix == ".toml":
        return dict(tomllib.loads(path.read_text(encoding="utf-8")))
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"unsupported config format: {path.suffix}")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _expand_dot_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in overrides.items():
        cursor = out
        parts = key.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return out


_ENV_PATTERN = re.compile(r"^\$\{ENV:([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?}$")


def _interpolate_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _interpolate_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env(v) for v in value]
    if isinstance(value, str):
        match = _ENV_PATTERN.match(value)
        if match:
            name, default = match.groups()
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise KeyError(f"environment variable {name!r} is required by config")
    return value
