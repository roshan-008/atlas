"""Automated ablation plan generation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class Ablation:
    ablation_id: str
    name: str
    patch: Mapping[str, Any]
    rationale: str


@dataclass(frozen=True, slots=True)
class AblationPlan:
    base_config: Mapping[str, Any]
    ablations: tuple[Ablation, ...]


DEFAULT_AXES: tuple[tuple[str, Any, str], ...] = (
    ("optimizer", "adamw", "optimizer choice often explains reproduction gaps"),
    ("scheduler", "cosine", "learning-rate schedule can dominate training curves"),
    ("normalization", "disabled", "normalization ablation tests architectural dependence"),
    ("backbone_scale", "small", "smaller backbone isolates scale dependence"),
    ("latent_dim", 128, "latent dimension checks representation bottlenecks"),
    ("seed_sweep", (1, 2, 3, 4, 5), "seed sweep estimates variance and stability"),
)


def generate_ablation_plan(
    base_config: Mapping[str, Any],
    *,
    axes: tuple[tuple[str, Any, str], ...] = DEFAULT_AXES,
    max_ablations: int = 8,
) -> AblationPlan:
    ablations = []
    for key, value, rationale in axes[:max_ablations]:
        patch = {key: value}
        digest = hashlib.sha256(repr(sorted(patch.items())).encode()).hexdigest()[:8]
        ablations.append(
            Ablation(
                ablation_id=f"abl_{digest}",
                name=f"Set {key}={value}",
                patch=patch,
                rationale=rationale,
            )
        )
    return AblationPlan(dict(base_config), tuple(ablations))
