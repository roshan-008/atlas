"""Typed subsystem contracts for the Atlas research platform.

These Protocols are the replacement boundary for ad-hoc module coupling. The
API, CLI, or a future UI should talk to engines through these interfaces; new
retrievers, parsers, planners, evaluators, and runners become plugins when they
implement the contract and register a factory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable


JsonDict = dict[str, Any]


@dataclass(frozen=True, slots=True)
class EngineHealth:
    """Machine-readable health/readiness report for a replaceable subsystem."""

    name: str
    ok: bool
    detail: str = ""
    metrics: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    query: str
    max_results: int = 20
    providers: tuple[str, ...] = ()
    filters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    candidates: tuple[Any, ...]
    provider_metrics: Mapping[str, float] = field(default_factory=dict)
    receipts: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class KnowledgeRequest:
    items: tuple[Any, ...]
    goal: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class KnowledgeResult:
    facts: tuple[Any, ...]
    graph: Mapping[str, Any] = field(default_factory=dict)
    receipts: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExecutionRequest:
    spec: Any
    workspace: Path
    budget_usd: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    status: str
    metrics: Mapping[str, float] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationRequest:
    benchmark: str
    predictions: tuple[Any, ...]
    bars: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    metrics: Mapping[str, float]
    passed: bool
    failures: tuple[str, ...] = ()
    report_artifact_id: str | None = None


@runtime_checkable
class Subsystem(Protocol):
    name: str

    def health(self) -> EngineHealth:
        """Return a cheap readiness report; must not perform destructive work."""


@runtime_checkable
class RetrievalEngine(Subsystem, Protocol):
    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """Return typed retrieval candidates plus receipts/metrics."""


@runtime_checkable
class KnowledgeEngine(Subsystem, Protocol):
    def build(self, request: KnowledgeRequest) -> KnowledgeResult:
        """Turn retrieved/evidence objects into durable knowledge state."""


@runtime_checkable
class ExecutionEngine(Subsystem, Protocol):
    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """Run a pre-registered experiment or tool invocation."""


@runtime_checkable
class EvaluationFramework(Subsystem, Protocol):
    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        """Score predictions/results against objective benchmark data."""


@runtime_checkable
class ArtifactStore(Protocol):
    root: Path

    def put_bytes(
        self,
        *,
        run_id: str,
        name: str,
        payload: bytes,
        media_type: str = "application/octet-stream",
        labels: Mapping[str, str] | None = None,
        source: str | None = None,
    ) -> Any:
        """Persist immutable bytes and return metadata."""

    def read_bytes(self, artifact_id: str) -> bytes:
        """Read bytes back by content-addressed artifact id."""

