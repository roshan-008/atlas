"""SQLite-backed relational experiment registry.

This is deliberately not a graph. Experiment metadata, metrics and artifacts
are relational tables that should be easy to filter, aggregate and export.
JSONL mirrors are still written for GitHub-readable artifacts.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class ExperimentRow:
    experiment_id: str
    hypothesis_id: str
    dataset_hash: str | None
    model_hash: str | None
    commit: str | None
    config_hash: str | None
    hardware: str | None
    seed: int | None
    status: str = "PLANNED"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True, slots=True)
class MetricRow:
    experiment_id: str
    name: str
    value: float
    step: int | None = None
    split: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True, slots=True)
class ExperimentArtifactRow:
    experiment_id: str
    artifact_id: str
    kind: str
    uri: str


class ExperimentRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "experiments.sqlite"
        self.experiments_path = self.root / "experiments.jsonl"
        self.metrics_path = self.root / "metrics.jsonl"
        self.artifacts_path = self.root / "artifacts.jsonl"
        self._init_db()

    def register_experiment(self, row: ExperimentRow) -> None:
        with self._connect() as db:
            db.execute(
                """
                insert or replace into experiments (
                  experiment_id, hypothesis_id, dataset_hash, model_hash, commit_hash,
                  config_hash, hardware, seed, status, created_at
                ) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.experiment_id,
                    row.hypothesis_id,
                    row.dataset_hash,
                    row.model_hash,
                    row.commit,
                    row.config_hash,
                    row.hardware,
                    row.seed,
                    row.status,
                    row.created_at,
                ),
            )
        self._append(self.experiments_path, asdict(row))

    def log_metric(self, row: MetricRow) -> None:
        with self._connect() as db:
            db.execute(
                """
                insert into metrics (
                  experiment_id, name, value, step, split, created_at
                ) values (?, ?, ?, ?, ?, ?)
                """,
                (row.experiment_id, row.name, row.value, row.step, row.split, row.created_at),
            )
        self._append(self.metrics_path, asdict(row))

    def log_artifact(self, row: ExperimentArtifactRow) -> None:
        with self._connect() as db:
            db.execute(
                """
                insert into artifacts (
                  experiment_id, artifact_id, kind, uri
                ) values (?, ?, ?, ?)
                """,
                (row.experiment_id, row.artifact_id, row.kind, row.uri),
            )
        self._append(self.artifacts_path, asdict(row))

    def experiments(self) -> list[ExperimentRow]:
        with self._connect() as db:
            rows = db.execute(
                """
                select experiment_id, hypothesis_id, dataset_hash, model_hash,
                       commit_hash, config_hash, hardware, seed, status, created_at
                from experiments
                order by created_at, experiment_id
                """
            ).fetchall()
        return [
            ExperimentRow(
                experiment_id=row["experiment_id"],
                hypothesis_id=row["hypothesis_id"],
                dataset_hash=row["dataset_hash"],
                model_hash=row["model_hash"],
                commit=row["commit_hash"],
                config_hash=row["config_hash"],
                hardware=row["hardware"],
                seed=row["seed"],
                status=row["status"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def metrics(self, experiment_id: str | None = None) -> list[MetricRow]:
        query = """
            select experiment_id, name, value, step, split, created_at
            from metrics
        """
        params: tuple[str, ...] = ()
        if experiment_id is not None:
            query += " where experiment_id = ?"
            params = (experiment_id,)
        query += " order by created_at, rowid"
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [
            MetricRow(
                experiment_id=row["experiment_id"],
                name=row["name"],
                value=row["value"],
                step=row["step"],
                split=row["split"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def metric_table(self) -> list[dict[str, Any]]:
        latest: dict[tuple[str, str, str | None], MetricRow] = {}
        for row in self.metrics():
            latest[(row.experiment_id, row.name, row.split)] = row
        return [
            {
                "experiment_id": row.experiment_id,
                "metric": row.name,
                "split": row.split,
                "value": row.value,
                "step": row.step,
            }
            for row in latest.values()
        ]

    def compare(self, metric: str, *, split: str | None = None, higher_is_better: bool = True) -> list[MetricRow]:
        rows = [
            row
            for row in self.metrics()
            if row.name == metric and (split is None or row.split == split)
        ]
        return sorted(rows, key=lambda row: row.value, reverse=higher_is_better)

    def artifacts(self, experiment_id: str | None = None) -> list[ExperimentArtifactRow]:
        query = "select experiment_id, artifact_id, kind, uri from artifacts"
        params: tuple[str, ...] = ()
        if experiment_id is not None:
            query += " where experiment_id = ?"
            params = (experiment_id,)
        query += " order by rowid"
        with self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [
            ExperimentArtifactRow(
                experiment_id=row["experiment_id"],
                artifact_id=row["artifact_id"],
                kind=row["kind"],
                uri=row["uri"],
            )
            for row in rows
        ]

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path)
        db.row_factory = sqlite3.Row
        return db

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("pragma journal_mode = wal")
            db.execute(
                """
                create table if not exists experiments (
                  experiment_id text primary key,
                  hypothesis_id text not null,
                  dataset_hash text,
                  model_hash text,
                  commit_hash text,
                  config_hash text,
                  hardware text,
                  seed integer,
                  status text not null,
                  created_at text not null
                )
                """
            )
            db.execute(
                """
                create table if not exists metrics (
                  experiment_id text not null,
                  name text not null,
                  value real not null,
                  step integer,
                  split text,
                  created_at text not null,
                  foreign key(experiment_id) references experiments(experiment_id)
                )
                """
            )
            db.execute(
                """
                create table if not exists artifacts (
                  experiment_id text not null,
                  artifact_id text not null,
                  kind text not null,
                  uri text not null,
                  foreign key(experiment_id) references experiments(experiment_id)
                )
                """
            )
            db.execute("create index if not exists idx_metrics_name on metrics(name)")
            db.execute("create index if not exists idx_metrics_experiment on metrics(experiment_id)")

    @staticmethod
    def _append(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(payload), sort_keys=True) + "\n")
