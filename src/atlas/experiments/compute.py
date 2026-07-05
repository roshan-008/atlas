"""Budget-aware compute planner."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ComputeBudget:
    gpu_hours: float
    max_cost_usd: float
    gpus: str = "local"


@dataclass(frozen=True, slots=True)
class ExperimentCandidate:
    experiment_id: str
    priority: float
    expected_value: float
    gpu_hours: float
    cost_usd: float


@dataclass(frozen=True, slots=True)
class ScheduledExperiment:
    experiment_id: str
    order: int
    gpu_hours: float
    cost_usd: float
    score: float


def plan_compute(
    candidates: tuple[ExperimentCandidate, ...],
    budget: ComputeBudget,
) -> tuple[ScheduledExperiment, ...]:
    """Greedy value-density schedule under GPU-hour and dollar constraints."""

    remaining_hours = budget.gpu_hours
    remaining_cost = budget.max_cost_usd
    scheduled = []
    ranked = sorted(
        candidates,
        key=lambda item: (
            item.priority * item.expected_value / max(item.cost_usd, 1e-9),
            item.expected_value,
        ),
        reverse=True,
    )
    for candidate in ranked:
        if candidate.gpu_hours > remaining_hours or candidate.cost_usd > remaining_cost:
            continue
        remaining_hours -= candidate.gpu_hours
        remaining_cost -= candidate.cost_usd
        scheduled.append(
            ScheduledExperiment(
                candidate.experiment_id,
                len(scheduled) + 1,
                candidate.gpu_hours,
                candidate.cost_usd,
                round(candidate.priority * candidate.expected_value, 6),
            )
        )
    return tuple(scheduled)
