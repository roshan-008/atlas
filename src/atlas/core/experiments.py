"""Local MLflow/W&B-style experiment tracking.

This is intentionally file-native so Atlas remains reproducible offline. A
future MLflow or W&B adapter can mirror this event stream, but the source of
truth is local and testable.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping

from atlas.core.artifacts import ArtifactMetadata, FileArtifactStore


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunStatus(str, Enum):
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"
    FAILED = "FAILED"
    KILLED = "KILLED"


@dataclass(frozen=True, slots=True)
class RunInfo:
    run_id: str
    experiment_name: str
    status: RunStatus
    started_at: str
    ended_at: str | None = None
    config_hash: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MetricPoint:
    name: str
    value: float
    step: int | None
    timestamp: str


class FileExperimentTracker:
    """Append-only run tracker with params, metrics, tags, and artifacts."""

    def __init__(self, root: str | Path, artifacts: FileArtifactStore | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.artifacts = artifacts or FileArtifactStore(self.root / "artifacts")

    @contextmanager
    def run(
        self,
        *,
        experiment_name: str,
        config: Mapping[str, Any] | None = None,
        config_hash: str | None = None,
        tags: Mapping[str, str] | None = None,
        run_id: str | None = None,
    ) -> Iterator[RunInfo]:
        info = self.start_run(
            experiment_name=experiment_name,
            config=config,
            config_hash=config_hash,
            tags=tags,
            run_id=run_id,
        )
        try:
            yield info
        except Exception:
            self.end_run(info.run_id, RunStatus.FAILED)
            raise
        else:
            self.end_run(info.run_id, RunStatus.FINISHED)

    def start_run(
        self,
        *,
        experiment_name: str,
        config: Mapping[str, Any] | None = None,
        config_hash: str | None = None,
        tags: Mapping[str, str] | None = None,
        run_id: str | None = None,
    ) -> RunInfo:
        run_id = run_id or f"run_{uuid.uuid4().hex[:16]}"
        info = RunInfo(
            run_id=run_id,
            experiment_name=experiment_name,
            status=RunStatus.RUNNING,
            started_at=_utc_now(),
            config_hash=config_hash,
            tags=dict(tags or {}),
        )
        run_dir = self._run_dir(run_id)
        if (run_dir / "run.json").exists():
            raise FileExistsError(f"run already exists: {run_id}")
        self._write_json(run_dir / "run.json", self._dump_run(info))
        self._write_json(run_dir / "params.json", dict(config or {}))
        (run_dir / "metrics.jsonl").touch(exist_ok=True)
        return info

    def end_run(self, run_id: str, status: RunStatus = RunStatus.FINISHED) -> RunInfo:
        info = self.get_run(run_id)
        updated = RunInfo(
            run_id=info.run_id,
            experiment_name=info.experiment_name,
            status=status,
            started_at=info.started_at,
            ended_at=_utc_now(),
            config_hash=info.config_hash,
            tags=info.tags,
        )
        self._write_json(self._run_dir(run_id) / "run.json", self._dump_run(updated))
        return updated

    def log_metric(self, run_id: str, name: str, value: float, *, step: int | None = None) -> None:
        point = MetricPoint(name=name, value=float(value), step=step, timestamp=_utc_now())
        with (self._run_dir(run_id) / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(point), sort_keys=True) + "\n")
            f.flush()

    def log_metrics(
        self,
        run_id: str,
        metrics: Mapping[str, float],
        *,
        step: int | None = None,
    ) -> None:
        for name, value in metrics.items():
            self.log_metric(run_id, name, value, step=step)

    def log_param(self, run_id: str, name: str, value: Any) -> None:
        path = self._run_dir(run_id) / "params.json"
        params = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        params[name] = value
        self._write_json(path, params)

    def log_artifact_text(
        self,
        run_id: str,
        name: str,
        text: str,
        *,
        media_type: str = "text/plain; charset=utf-8",
        labels: Mapping[str, str] | None = None,
    ) -> ArtifactMetadata:
        return self.artifacts.put_text(
            run_id=run_id,
            name=name,
            text=text,
            media_type=media_type,
            labels=labels,
            source="experiment_tracker",
        )

    def log_artifact_json(
        self,
        run_id: str,
        name: str,
        payload: Any,
        *,
        labels: Mapping[str, str] | None = None,
    ) -> ArtifactMetadata:
        return self.artifacts.put_json(
            run_id=run_id,
            name=name,
            payload=payload,
            labels=labels,
            source="experiment_tracker",
        )

    def get_run(self, run_id: str) -> RunInfo:
        payload = json.loads((self._run_dir(run_id) / "run.json").read_text(encoding="utf-8"))
        payload["status"] = RunStatus(payload["status"])
        return RunInfo(**payload)

    def list_runs(self, *, experiment_name: str | None = None) -> list[RunInfo]:
        runs: list[RunInfo] = []
        for path in sorted((self.root / "runs").glob("*")):
            if not path.is_dir() or not (path / "run.json").exists():
                continue
            info = self.get_run(path.name)
            if experiment_name is None or info.experiment_name == experiment_name:
                runs.append(info)
        return runs

    def latest_metrics(self, run_id: str) -> dict[str, float]:
        metrics: dict[str, float] = {}
        path = self._run_dir(run_id) / "metrics.jsonl"
        if not path.exists():
            return metrics
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            point = json.loads(line)
            metrics[point["name"]] = float(point["value"])
        return metrics

    def compare_runs(
        self,
        metric: str,
        *,
        experiment_name: str | None = None,
        mode: str = "max",
    ) -> list[tuple[RunInfo, float]]:
        rows: list[tuple[RunInfo, float]] = []
        for info in self.list_runs(experiment_name=experiment_name):
            metrics = self.latest_metrics(info.run_id)
            if metric in metrics:
                rows.append((info, metrics[metric]))
        reverse = mode == "max"
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")
        return sorted(rows, key=lambda item: item[1], reverse=reverse)

    def _run_dir(self, run_id: str) -> Path:
        run_dir = self.root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    @staticmethod
    def _dump_run(info: RunInfo) -> dict[str, Any]:
        data = asdict(info)
        data["status"] = info.status.value
        return data

    @staticmethod
    def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)

