"""Deterministic result resolution; despite the directory, this is not an LLM."""

from __future__ import annotations

import math
import statistics

from atlas.execution.runner import RawRun
from atlas.execution.spec import CriteriaError, evaluate_criteria
from atlas.kernel.objects import ExperimentSpec, RunStatus


class ResolutionError(Exception):
    pass


def summarize_metrics(raw: RawRun) -> dict[str, float]:
    summary: dict[str, float] = {}
    for name, series in raw.metric_series.items():
        if not series or any(not math.isfinite(value) for value in series):
            raise ResolutionError(f"metric {name!r} is empty or non-finite")
        summary[name] = float(series[-1])
        summary[f"{name}.mean"] = float(statistics.fmean(series))
        summary[f"{name}.min"] = float(min(series))
        summary[f"{name}.max"] = float(max(series))
    return summary


def resolve(
    spec: ExperimentSpec,
    raw: RawRun,
    baseline_values: dict[str, float] | None = None,
) -> tuple[RunStatus, dict[str, float]]:
    if raw.exit_code != 0 or raw.infra_error:
        return RunStatus.INFRA_FAILURE, {}
    summary = summarize_metrics(raw)
    for metric, (lower, upper) in spec.plausibility_bounds.items():
        value = summary.get(metric)
        if value is None:
            raise ResolutionError(f"plausibility bound references missing metric {metric!r}")
        if not lower <= value <= upper:
            return RunStatus.IMPLAUSIBLE_RESULT, summary
    criteria_values = dict(summary)
    for name, value in (baseline_values or {}).items():
        criteria_values[f"baseline.{name}"] = value
    try:
        supported = evaluate_criteria(spec.success_criteria, criteria_values)
    except CriteriaError as exc:
        raise ResolutionError(str(exc)) from exc
    return (RunStatus.SUPPORTED if supported else RunStatus.CONTRADICTED), summary
