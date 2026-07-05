"""SQLite (WAL) kernel store — single writer, atomic transactions (§3.2/§11).

One generic `objects` table (id, obj_type, body JSON, created_at) holds every
kernel object kind. Objects are already validated (Pydantic / frozen
dataclass) before they reach the store, so the store's job is durability,
atomicity, and Law 2 (nothing is deleted — same id + different body is
rejected; supersede via a new id instead), not schema enforcement.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from atlas.kernel.objects import (
    Branch,
    BranchStatus,
    Claim,
    ClaimStatus,
    Evidence,
    ExperimentSpec,
    GateRejectReason,
    Location,
    Mission,
    MissionStatus,
    Provenance,
    RunResult,
    RunStatus,
    SourceSpan,
    Verdict,
    VerdictLabel,
)

KernelObject = (
    SourceSpan | Claim | Verdict | Evidence | Branch | ExperimentSpec | RunResult | Mission
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    id TEXT PRIMARY KEY,
    obj_type TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_objects_type ON objects(obj_type);
"""

_OBJ_ID = {
    SourceSpan: lambda o: o.span_id,
    Claim: lambda o: o.claim_id,
    Verdict: lambda o: o.verdict_id,
    Evidence: lambda o: o.evidence_id,
    Branch: lambda o: o.branch_id,
    ExperimentSpec: lambda o: f"spec:{o.branch_id}",
    RunResult: lambda o: o.run_id,
    Mission: lambda o: o.mission_id,
}


class ImmutabilityError(Exception):
    """Raised when a put() would overwrite an existing object with different content (Law 2)."""


def _provenance_from_dict(d: dict) -> Provenance:
    return Provenance(**d)


def _serialize(obj: KernelObject) -> dict:
    if isinstance(obj, ExperimentSpec):
        return obj.model_dump(mode="json")
    return asdict(obj)


def _deserialize(obj_type: str, body: dict) -> KernelObject:
    body = dict(body)
    if obj_type == "SourceSpan":
        body["location"] = Location(**body["location"])
        return SourceSpan(**body)
    if obj_type == "Claim":
        body["status"] = ClaimStatus(body["status"])
        body["provenance"] = _provenance_from_dict(body["provenance"])
        body["cited_span_ids"] = tuple(body["cited_span_ids"])
        return Claim(**body)
    if obj_type == "Verdict":
        body["label"] = VerdictLabel(body["label"])
        body["provenance"] = _provenance_from_dict(body["provenance"])
        return Verdict(**body)
    if obj_type == "Evidence":
        body["span_ids"] = tuple(body["span_ids"])
        body["reject_reason"] = (
            GateRejectReason(body["reject_reason"]) if body["reject_reason"] else None
        )
        body["provenance"] = _provenance_from_dict(body["provenance"])
        return Evidence(**body)
    if obj_type == "Branch":
        body["status"] = BranchStatus(body["status"])
        body["evidence_basis"] = tuple(body["evidence_basis"])
        body["run_result_ids"] = tuple(body["run_result_ids"])
        body["provenance"] = _provenance_from_dict(body["provenance"])
        return Branch(**body)
    if obj_type == "ExperimentSpec":
        return ExperimentSpec.model_validate(body)
    if obj_type == "RunResult":
        body["status"] = RunStatus(body["status"])
        body["artifact_span_ids"] = tuple(body["artifact_span_ids"])
        body["provenance"] = _provenance_from_dict(body["provenance"])
        return RunResult(**body)
    if obj_type == "Mission":
        body["status"] = MissionStatus(body["status"])
        body["provenance"] = _provenance_from_dict(body["provenance"])
        return Mission(**body)
    raise ValueError(f"unknown obj_type: {obj_type}")


class Store:
    """Single-writer SQLite (WAL) store for kernel objects.

    Writes are serialized through a process-local lock; SQLite WAL mode lets
    concurrent readers proceed without blocking on that writer.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._write_lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _write_txn(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def put(self, obj: KernelObject) -> str:
        """Insert an object. Idempotent re-put of identical content is a no-op;
        re-put under the same id with different content raises ImmutabilityError."""
        with self._write_txn() as conn:
            self._put_locked(conn, obj)
        return _OBJ_ID[type(obj)](obj)

    def put_many(self, objs: list[KernelObject]) -> list[str]:
        """Atomic batch insert — all objects commit together or none do."""
        with self._write_txn() as conn:
            for obj in objs:
                self._put_locked(conn, obj)
        return [_OBJ_ID[type(o)](o) for o in objs]

    def _put_locked(self, conn: sqlite3.Connection, obj: KernelObject) -> None:
        obj_type = type(obj).__name__
        obj_id = _OBJ_ID[type(obj)](obj)
        body = json.dumps(_serialize(obj), sort_keys=True)
        existing = conn.execute(
            "SELECT body FROM objects WHERE id = ?", (obj_id,)
        ).fetchone()
        if existing is not None:
            if existing[0] != body:
                raise ImmutabilityError(
                    f"{obj_type} {obj_id!r} already exists with different content — "
                    "objects are immutable; supersede with a new id instead (Law 2)"
                )
            return  # identical content: idempotent no-op
        created_at = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO objects (id, obj_type, body, created_at) VALUES (?, ?, ?, ?)",
            (obj_id, obj_type, body, created_at),
        )

    def get(self, obj_id: str) -> KernelObject | None:
        row = self._conn.execute(
            "SELECT obj_type, body FROM objects WHERE id = ?", (obj_id,)
        ).fetchone()
        if row is None:
            return None
        obj_type, body = row
        return _deserialize(obj_type, json.loads(body))

    def list(self, obj_type: type) -> list[KernelObject]:
        rows = self._conn.execute(
            "SELECT obj_type, body FROM objects WHERE obj_type = ? ORDER BY created_at",
            (obj_type.__name__,),
        ).fetchall()
        return [_deserialize(t, json.loads(b)) for t, b in rows]
