"""Variation-mode patch contract and deterministic safety review (§7.2)."""

from __future__ import annotations

from pathlib import PurePosixPath

from pydantic import BaseModel, Field, field_validator

from atlas.kernel.objects import ExperimentSpec


class GeneratedFile(BaseModel):
    path: str
    content: str

    @field_validator("path")
    @classmethod
    def workspace_relative(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("generated files must stay inside the workspace")
        return value


class GeneratedPatch(BaseModel):
    files: list[GeneratedFile] = Field(default_factory=list)
    rationale: str


class PatchViolation(Exception):
    pass


_NETWORK_MARKERS = ("requests.get(", "httpx.get(", "urllib.request", "socket.socket(")


def review_patch(spec: ExperimentSpec, patch: GeneratedPatch) -> tuple[str, ...]:
    """Checklist review against the spec; it never asks whether code 'looks good'."""
    violations: list[str] = []
    combined = "\n".join(item.content for item in patch.files)
    if not patch.files:
        violations.append("patch contains no files")
    if any(marker in combined for marker in _NETWORK_MARKERS):
        violations.append("patch contains an undeclared network call")
    if "ATLAS_METRICS_PATH" not in combined:
        violations.append("patch does not write the declared metrics stream")
    for metric in spec.metrics:
        if metric.name not in combined:
            violations.append(f"declared metric {metric.name!r} is not logged")
    if "ATLAS_SEEDS" not in combined:
        violations.append("patch does not consume the pre-registered seeds")
    if "ATLAS_MAX_STEPS" not in combined:
        violations.append("patch does not obey the runner step cap")
    return tuple(violations)
