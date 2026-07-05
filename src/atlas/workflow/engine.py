"""LangGraph-style explicit workflow engine with durable checkpoints."""

from __future__ import annotations

import json
import os
import tempfile
import traceback
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from atlas.core.artifacts import FileArtifactStore
from atlas.core.config import AtlasConfig
from atlas.core.experiments import FileExperimentTracker


JsonDict = dict[str, Any]
NodeHandler = Callable[["WorkflowContext", "NodeSpec", JsonDict], Mapping[str, Any]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class NodeStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class WorkflowStatus(str, Enum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class NodeSpec:
    name: str
    subsystem: str
    action: str
    depends_on: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    max_retries: int = 0
    required: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def handler_key(self) -> str:
        return f"{self.subsystem}.{self.action}"


@dataclass(frozen=True, slots=True)
class WorkflowSpec:
    name: str
    version: str
    nodes: tuple[NodeSpec, ...]

    def node_map(self) -> dict[str, NodeSpec]:
        return {node.name: node for node in self.nodes}


@dataclass(frozen=True, slots=True)
class NodeResult:
    node: str
    status: NodeStatus
    started_at: str
    ended_at: str
    attempts: int
    outputs: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, float] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True, slots=True)
class WorkflowRun:
    run_id: str
    spec_name: str
    spec_version: str
    status: WorkflowStatus
    started_at: str
    ended_at: str | None
    state: Mapping[str, Any]
    node_results: Mapping[str, NodeResult]


@dataclass(slots=True)
class WorkflowContext:
    run_id: str
    config: AtlasConfig
    artifacts: FileArtifactStore
    tracker: FileExperimentTracker
    registries: Mapping[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def emit(self, event_type: str, payload: Mapping[str, Any]) -> None:
        self.events.append(
            {
                "timestamp": _utc_now(),
                "event_type": event_type,
                "payload": dict(payload),
            }
        )


class WorkflowEngine:
    """Execute an explicit DAG and checkpoint state after every node."""

    def __init__(
        self,
        spec: WorkflowSpec,
        handlers: Mapping[str, NodeHandler],
        *,
        checkpoint_dir: str | Path,
    ):
        self.spec = spec
        self.handlers = dict(handlers)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._order = self._validate_and_order(spec)

    def run(
        self,
        context: WorkflowContext,
        *,
        initial_state: Mapping[str, Any] | None = None,
        resume: bool = False,
    ) -> WorkflowRun:
        started_at = _utc_now()
        if resume:
            existing = self.load_checkpoint(context.run_id)
            state = dict(existing.state)
            results = dict(existing.node_results)
        else:
            state = dict(initial_state or {})
            results: dict[str, NodeResult] = {}

        status = WorkflowStatus.RUNNING
        for node in self._order:
            if node.name in results and results[node.name].status == NodeStatus.SUCCEEDED:
                continue
            if not all(dep in results and results[dep].status == NodeStatus.SUCCEEDED for dep in node.depends_on):
                if node.required:
                    status = WorkflowStatus.FAILED
                    break
                continue
            missing = [key for key in node.reads if key not in state]
            if missing:
                result = self._failure(node, 0, f"missing required state keys: {', '.join(missing)}")
                results[node.name] = result
                self._checkpoint(context.run_id, started_at, None, status, state, results)
                if node.required:
                    status = WorkflowStatus.FAILED
                    break
                continue
            result = self._execute_node(context, node, state)
            results[node.name] = result
            if result.status == NodeStatus.SUCCEEDED:
                state.update(result.outputs)
                if result.metrics:
                    context.tracker.log_metrics(context.run_id, result.metrics)
            self._checkpoint(context.run_id, started_at, None, status, state, results)
            if result.status == NodeStatus.FAILED and node.required:
                status = WorkflowStatus.FAILED
                break
        else:
            status = WorkflowStatus.SUCCEEDED

        ended_at = _utc_now()
        final = WorkflowRun(
            run_id=context.run_id,
            spec_name=self.spec.name,
            spec_version=self.spec.version,
            status=status,
            started_at=started_at,
            ended_at=ended_at,
            state=state,
            node_results=results,
        )
        self._write_checkpoint(context.run_id, final)
        context.tracker.log_artifact_json(
            context.run_id,
            "workflow_run.json",
            _dump_workflow_run(final),
            labels={"kind": "workflow"},
        )
        if context.events:
            context.tracker.log_artifact_json(
                context.run_id,
                "workflow_events.json",
                context.events,
                labels={"kind": "trace"},
            )
        return final

    def load_checkpoint(self, run_id: str) -> WorkflowRun:
        path = self.checkpoint_dir / f"{run_id}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        return _load_workflow_run(json.loads(path.read_text(encoding="utf-8")))

    def render_mermaid(self) -> str:
        lines = ["flowchart TD"]
        for node in self.spec.nodes:
            label = f"{node.name}\\n{node.subsystem}.{node.action}"
            lines.append(f'  {node.name}["{label}"]')
            for dep in node.depends_on:
                lines.append(f"  {dep} --> {node.name}")
        return "\n".join(lines)

    def _execute_node(self, context: WorkflowContext, node: NodeSpec, state: JsonDict) -> NodeResult:
        handler = self.handlers.get(node.name) or self.handlers.get(node.handler_key)
        if handler is None:
            return self._failure(node, 0, f"no handler registered for {node.name!r} or {node.handler_key!r}")
        attempts = 0
        started_at = _utc_now()
        last_error: str | None = None
        while attempts <= node.max_retries:
            attempts += 1
            try:
                context.emit("WorkflowNodeStarted", {"node": node.name, "attempt": attempts})
                outputs = dict(handler(context, node, state))
                missing_writes = [key for key in node.writes if key not in outputs]
                if missing_writes:
                    raise ValueError(
                        f"handler for {node.name!r} did not produce declared outputs: {', '.join(missing_writes)}"
                    )
                metrics = {
                    str(k.removeprefix("metric:")): float(v)
                    for k, v in outputs.items()
                    if isinstance(k, str) and k.startswith("metric:")
                }
                artifacts = tuple(
                    str(v)
                    for k, v in outputs.items()
                    if isinstance(k, str) and k.startswith("artifact:")
                )
                context.emit("WorkflowNodeSucceeded", {"node": node.name, "attempt": attempts})
                return NodeResult(
                    node=node.name,
                    status=NodeStatus.SUCCEEDED,
                    started_at=started_at,
                    ended_at=_utc_now(),
                    attempts=attempts,
                    outputs=outputs,
                    metrics=metrics,
                    artifacts=artifacts,
                )
            except Exception as exc:
                last_error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                context.emit(
                    "WorkflowNodeFailed",
                    {"node": node.name, "attempt": attempts, "error": last_error},
                )
        return NodeResult(
            node=node.name,
            status=NodeStatus.FAILED,
            started_at=started_at,
            ended_at=_utc_now(),
            attempts=attempts,
            error=last_error,
        )

    @staticmethod
    def _failure(node: NodeSpec, attempts: int, error: str) -> NodeResult:
        now = _utc_now()
        return NodeResult(
            node=node.name,
            status=NodeStatus.FAILED,
            started_at=now,
            ended_at=now,
            attempts=attempts,
            error=error,
        )

    def _checkpoint(
        self,
        run_id: str,
        started_at: str,
        ended_at: str | None,
        status: WorkflowStatus,
        state: Mapping[str, Any],
        results: Mapping[str, NodeResult],
    ) -> None:
        self._write_checkpoint(
            run_id,
            WorkflowRun(
                run_id=run_id,
                spec_name=self.spec.name,
                spec_version=self.spec.version,
                status=status,
                started_at=started_at,
                ended_at=ended_at,
                state=dict(state),
                node_results=dict(results),
            ),
        )

    def _write_checkpoint(self, run_id: str, run: WorkflowRun) -> None:
        path = self.checkpoint_dir / f"{run_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(_dump_workflow_run(run), indent=2, sort_keys=True).encode("utf-8")
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)

    @staticmethod
    def _validate_and_order(spec: WorkflowSpec) -> tuple[NodeSpec, ...]:
        nodes = spec.node_map()
        if len(nodes) != len(spec.nodes):
            raise ValueError("workflow node names must be unique")
        for node in spec.nodes:
            unknown = set(node.depends_on) - nodes.keys()
            if unknown:
                raise ValueError(f"node {node.name!r} depends on unknown nodes: {sorted(unknown)}")

        ordered: list[NodeSpec] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                raise ValueError(f"workflow cycle detected at {name!r}")
            visiting.add(name)
            for dep in nodes[name].depends_on:
                visit(dep)
            visiting.remove(name)
            visited.add(name)
            ordered.append(nodes[name])

        for node in spec.nodes:
            visit(node.name)
        return tuple(ordered)


def new_run_id() -> str:
    return f"wf_{uuid.uuid4().hex[:16]}"


def _dump_workflow_run(run: WorkflowRun) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "spec_name": run.spec_name,
        "spec_version": run.spec_version,
        "status": run.status.value,
        "started_at": run.started_at,
        "ended_at": run.ended_at,
        "state": dict(run.state),
        "node_results": {
            name: _dump_node_result(result) for name, result in run.node_results.items()
        },
    }


def _dump_node_result(result: NodeResult) -> dict[str, Any]:
    data = asdict(result)
    data["status"] = result.status.value
    return data


def _load_workflow_run(payload: Mapping[str, Any]) -> WorkflowRun:
    return WorkflowRun(
        run_id=str(payload["run_id"]),
        spec_name=str(payload["spec_name"]),
        spec_version=str(payload["spec_version"]),
        status=WorkflowStatus(payload["status"]),
        started_at=str(payload["started_at"]),
        ended_at=payload.get("ended_at"),
        state=dict(payload.get("state", {})),
        node_results={
            name: NodeResult(
                node=item["node"],
                status=NodeStatus(item["status"]),
                started_at=item["started_at"],
                ended_at=item["ended_at"],
                attempts=int(item["attempts"]),
                outputs=dict(item.get("outputs", {})),
                metrics=dict(item.get("metrics", {})),
                artifacts=tuple(item.get("artifacts", ())),
                error=item.get("error"),
            )
            for name, item in dict(payload.get("node_results", {})).items()
        },
    )

