"""Central state object for Atlas research projects.

Atlas is not a graph database wearing a lab coat. The project state is a typed
object that modules transform over time; graphs are used only for citations,
workflow/dependency DAGs and experiment branches where edges are the natural
representation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Literal, Mapping


ProjectStage = Literal[
    "IDEA",
    "LITERATURE_REVIEW",
    "HYPOTHESIS_PLANNING",
    "EXPERIMENT_DESIGN",
    "EXECUTION",
    "EVALUATION",
    "REPLICATION",
    "REPORTING",
]

PROJECT_TRANSITIONS: dict[str, frozenset[str]] = {
    "IDEA": frozenset({"LITERATURE_REVIEW"}),
    "LITERATURE_REVIEW": frozenset({"HYPOTHESIS_PLANNING", "REPORTING"}),
    "HYPOTHESIS_PLANNING": frozenset({"EXPERIMENT_DESIGN", "LITERATURE_REVIEW"}),
    "EXPERIMENT_DESIGN": frozenset({"EXECUTION", "REPORTING"}),
    "EXECUTION": frozenset({"EVALUATION"}),
    "EVALUATION": frozenset({"REPLICATION", "REPORTING", "EXPERIMENT_DESIGN"}),
    "REPLICATION": frozenset({"REPORTING", "EXPERIMENT_DESIGN"}),
    "REPORTING": frozenset({"LITERATURE_REVIEW", "EXPERIMENT_DESIGN"}),
}


class ProjectStateError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class LiteratureItem:
    paper_id: str
    title: str
    source: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HypothesisState:
    hypothesis_id: str
    text: str
    confidence: float = 0.5
    evidence_ids: tuple[str, ...] = ()
    open_questions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ProjectExperiment:
    experiment_id: str
    title: str
    status: str = "PLANNED"
    metric_ids: tuple[str, ...] = ()
    artifact_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResearchMemoryItem:
    item_id: str
    kind: Literal["evidence", "failed_experiment", "successful_experiment", "open_question", "decision"]
    text: str
    confidence_delta: float = 0.0
    linked_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResearchProject:
    project_id: str
    idea: str
    stage: ProjectStage = "IDEA"
    literature: tuple[LiteratureItem, ...] = ()
    hypotheses: tuple[HypothesisState, ...] = ()
    experiments: tuple[ProjectExperiment, ...] = ()
    artifacts: tuple[str, ...] = ()
    reports: tuple[str, ...] = ()
    memory: tuple[ResearchMemoryItem, ...] = ()
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def advance(self, stage: ProjectStage) -> "ResearchProject":
        allowed = PROJECT_TRANSITIONS.get(self.stage, frozenset())
        if stage != self.stage and stage not in allowed:
            raise ProjectStateError(f"project stage {self.stage} -> {stage} is not allowed")
        return replace(self, stage=stage, updated_at=_now())

    def with_literature(self, *items: LiteratureItem) -> "ResearchProject":
        return replace(self, literature=self.literature + tuple(items), updated_at=_now())

    def with_hypotheses(self, *items: HypothesisState) -> "ResearchProject":
        return replace(self, hypotheses=self.hypotheses + tuple(items), updated_at=_now())

    def with_experiments(self, *items: ProjectExperiment) -> "ResearchProject":
        return replace(self, experiments=self.experiments + tuple(items), updated_at=_now())

    def with_artifacts(self, *artifact_ids: str) -> "ResearchProject":
        return replace(self, artifacts=self.artifacts + tuple(artifact_ids), updated_at=_now())

    def with_reports(self, *report_ids: str) -> "ResearchProject":
        return replace(self, reports=self.reports + tuple(report_ids), updated_at=_now())

    def remember(self, *items: ResearchMemoryItem) -> "ResearchProject":
        return replace(self, memory=self.memory + tuple(items), updated_at=_now())

    def confidence_table(self) -> list[dict[str, Any]]:
        """Return table-shaped hypothesis confidence rows, not a graph."""

        return [
            {
                "hypothesis_id": item.hypothesis_id,
                "confidence": item.confidence,
                "evidence_count": len(item.evidence_ids),
                "open_questions": len(item.open_questions),
            }
            for item in self.hypotheses
        ]

    def apply(self, event: "ProjectEvent") -> "ResearchProject":
        if event.project_id != self.project_id:
            raise ValueError(f"event project_id {event.project_id!r} does not match {self.project_id!r}")
        if event.event_type == "advance":
            return self.advance(event.payload["stage"])
        if event.event_type == "add_literature":
            return self.with_literature(LiteratureItem(**event.payload))
        if event.event_type == "add_hypothesis":
            return self.with_hypotheses(HypothesisState(**event.payload))
        if event.event_type == "add_experiment":
            return self.with_experiments(ProjectExperiment(**event.payload))
        if event.event_type == "add_artifact":
            return self.with_artifacts(str(event.payload["artifact_id"]))
        if event.event_type == "add_report":
            return self.with_reports(str(event.payload["report_id"]))
        if event.event_type == "remember":
            return self.remember(ResearchMemoryItem(**event.payload))
        raise ValueError(f"unknown project event type {event.event_type!r}")


@dataclass(frozen=True, slots=True)
class ProjectEvent:
    project_id: str
    event_type: Literal[
        "advance",
        "add_literature",
        "add_hypothesis",
        "add_experiment",
        "add_artifact",
        "add_report",
        "remember",
    ]
    payload: Mapping[str, Any]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
