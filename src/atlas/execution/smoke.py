"""The cheap smoke gate that must pass before a full run (§7.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from atlas.execution.runner import RawRun
from atlas.kernel.objects import ExperimentSpec


@dataclass(frozen=True, slots=True)
class SmokeReport:
    passed: bool
    reasons: tuple[str, ...]
    projected_cost_usd: float


def check_smoke(spec: ExperimentSpec, raw: RawRun) -> SmokeReport:
    reasons: list[str] = []
    if raw.exit_code != 0 or raw.infra_error:
        reasons.append(raw.infra_error or f"smoke exited {raw.exit_code}")
    required = {metric.name for metric in spec.metrics}
    missing = required - raw.metric_series.keys()
    if missing:
        reasons.append(f"missing declared metrics: {', '.join(sorted(missing))}")
    for name, series in raw.metric_series.items():
        if not series or any(not math.isfinite(value) for value in series):
            reasons.append(f"metric {name} is empty or non-finite")
    loss = raw.metric_series.get("loss")
    if loss is not None and len(loss) >= 2 and loss[-1] >= loss[0]:
        reasons.append("loss did not decrease during smoke run")
    fraction = max(spec.smoke.data_fraction, 1 / max(spec.max_steps, 1))
    projected = raw.cost_usd / fraction
    if projected > spec.budget_usd + 1e-12:
        reasons.append(
            f"projected full cost ${projected:.4f} exceeds branch cap ${spec.budget_usd:.4f}"
        )
    return SmokeReport(not reasons, tuple(reasons), projected)
