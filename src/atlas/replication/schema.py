"""Typed schema for paper replication artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping


ComparisonStatus = Literal["REPRODUCED", "DEVIATED", "UNDERPOWERED", "MISSING_OBSERVATION"]
ExperimentStatus = Literal["PLANNED", "PROXY_SMOKE", "OBSERVED"]


@dataclass(frozen=True, slots=True)
class Assumption:
    text: str
    kind: str = "method"


@dataclass(frozen=True, slots=True)
class DatasetRef:
    name: str
    split: str | None = None
    evidence: str | None = None


@dataclass(frozen=True, slots=True)
class ReportedMetric:
    name: str
    value: float
    unit: str = ""
    higher_is_better: bool = True
    tolerance: float = 0.02
    evidence: str | None = None


@dataclass(frozen=True, slots=True)
class ObservedMetric:
    name: str
    value: float
    std: float | None = None
    n: int | None = None
    source: str = "observed"


@dataclass(frozen=True, slots=True)
class ImplementationHint:
    kind: str
    value: str


@dataclass(frozen=True, slots=True)
class ReplicationTarget:
    paper_id: str
    title: str
    assumptions: tuple[Assumption, ...] = ()
    datasets: tuple[DatasetRef, ...] = ()
    metrics: tuple[ReportedMetric, ...] = ()
    implementation_hints: tuple[ImplementationHint, ...] = ()


@dataclass(frozen=True, slots=True)
class ExperimentNode:
    node_id: str
    name: str
    action: str
    depends_on: tuple[str, ...] = ()
    inputs: Mapping[str, Any] = field(default_factory=dict)
    outputs: tuple[str, ...] = ()
    success_criteria: str | None = None


@dataclass(frozen=True, slots=True)
class ExperimentGraph:
    graph_id: str
    nodes: tuple[ExperimentNode, ...]


@dataclass(frozen=True, slots=True)
class MetricComparison:
    metric: str
    reported: float
    observed: float | None
    delta: float | None
    relative_delta: float | None
    tolerance: float
    confidence_interval: tuple[float, float] | None
    status: ComparisonStatus
    note: str


@dataclass(frozen=True, slots=True)
class DeviationExplanation:
    metric: str
    severity: Literal["info", "warning", "critical"]
    explanation: str
    next_check: str


@dataclass(frozen=True, slots=True)
class FollowupHypothesis:
    hypothesis_id: str
    hypothesis: str
    motivation: str
    suggested_experiment: str


@dataclass(frozen=True, slots=True)
class ReplicationReport:
    target: ReplicationTarget
    graph: ExperimentGraph
    comparisons: tuple[MetricComparison, ...]
    deviations: tuple[DeviationExplanation, ...]
    followup_hypotheses: tuple[FollowupHypothesis, ...]
    status: ExperimentStatus
    run_kind: str
