"""Statistical validation helpers for experiment comparisons."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StatisticalSummary:
    mean_a: float
    mean_b: float
    delta: float
    effect_size_d: float | None
    paired_t: float | None
    win_rate: float | None


def summarize_paired(a: tuple[float, ...], b: tuple[float, ...]) -> StatisticalSummary:
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    if not a:
        raise ValueError("paired samples must be non-empty")
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    delta = sum(diffs) / len(diffs)
    std = _sample_std(tuple(diffs))
    paired_t = delta / (std / math.sqrt(len(diffs))) if std and len(diffs) > 1 else None
    pooled = _pooled_std(a, b)
    effect = (mean_a - mean_b) / pooled if pooled else None
    wins = sum(x > y for x, y in zip(a, b, strict=True))
    return StatisticalSummary(
        mean_a=round(mean_a, 6),
        mean_b=round(mean_b, 6),
        delta=round(delta, 6),
        effect_size_d=round(effect, 6) if effect is not None else None,
        paired_t=round(paired_t, 6) if paired_t is not None else None,
        win_rate=round(wins / len(a), 6),
    )


def bootstrap_ci(values: tuple[float, ...], *, alpha: float = 0.05) -> tuple[float, float]:
    """Deterministic lightweight CI using normal approximation over the mean."""

    if not values:
        raise ValueError("values must be non-empty")
    mean = sum(values) / len(values)
    std = _sample_std(values)
    z = 1.96 if alpha == 0.05 else 1.0
    half = z * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return (round(mean - half, 6), round(mean + half, 6))


def _sample_std(values: tuple[float, ...]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _pooled_std(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if len(a) <= 1 or len(b) <= 1:
        return 0.0
    var_a = _sample_std(a) ** 2
    var_b = _sample_std(b) ** 2
    return math.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2))
