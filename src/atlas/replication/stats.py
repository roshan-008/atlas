"""Statistical comparison for paper replication."""

from __future__ import annotations

import math

from atlas.replication.schema import MetricComparison, ObservedMetric, ReportedMetric


def compare_metrics(
    reported: tuple[ReportedMetric, ...],
    observed: tuple[ObservedMetric, ...],
) -> tuple[MetricComparison, ...]:
    by_name = {_normalize(item.name): item for item in observed}
    rows = []
    for metric in reported:
        obs = by_name.get(_normalize(metric.name))
        if obs is None:
            rows.append(
                MetricComparison(
                    metric=metric.name,
                    reported=metric.value,
                    observed=None,
                    delta=None,
                    relative_delta=None,
                    tolerance=metric.tolerance,
                    confidence_interval=None,
                    status="MISSING_OBSERVATION",
                    note="no observed metric was supplied or produced",
                )
            )
            continue
        delta = obs.value - metric.value
        relative = delta / metric.value if metric.value else None
        ci = confidence_interval(obs)
        reproduced = abs(delta) <= metric.tolerance
        if ci is not None:
            reproduced = reproduced or (ci[0] <= metric.value <= ci[1])
        status = "REPRODUCED" if reproduced else "DEVIATED"
        if obs.n is not None and obs.n < 3 and status == "DEVIATED":
            status = "UNDERPOWERED"
        rows.append(
            MetricComparison(
                metric=metric.name,
                reported=metric.value,
                observed=obs.value,
                delta=round(delta, 6),
                relative_delta=round(relative, 6) if relative is not None else None,
                tolerance=metric.tolerance,
                confidence_interval=ci,
                status=status,
                note=_note(status, metric, obs, ci),
            )
        )
    return tuple(rows)


def confidence_interval(metric: ObservedMetric) -> tuple[float, float] | None:
    if metric.std is None or metric.n is None or metric.n <= 1:
        return None
    half = 1.96 * metric.std / math.sqrt(metric.n)
    return (round(metric.value - half, 6), round(metric.value + half, 6))


def _normalize(name: str) -> str:
    return " ".join(name.lower().replace("_", " ").split())


def _note(
    status: str,
    reported: ReportedMetric,
    observed: ObservedMetric,
    ci: tuple[float, float] | None,
) -> str:
    if status == "REPRODUCED":
        return "observed value is within tolerance or confidence interval overlaps the reported value"
    if status == "UNDERPOWERED":
        return "observed value differs, but too few runs were supplied for a stable conclusion"
    interval = f" with 95% CI [{ci[0]}, {ci[1]}]" if ci else ""
    return (
        f"observed {observed.value}{reported.unit}{interval} differs from "
        f"reported {reported.value}{reported.unit} beyond tolerance {reported.tolerance}{reported.unit}"
    )
