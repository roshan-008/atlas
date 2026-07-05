"""Content-addressed artifact store.

Atlas runs should leave reproducible, inspectable artifacts: configs,
intermediate pools, benchmark rows, traces, reports, stdout/stderr, and final
tables. This store deduplicates by SHA-256 while keeping per-run manifests.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_name(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._/-]+", "_", name.strip()).strip("/.")
    if not value:
        raise ValueError("artifact name must contain at least one safe character")
    if ".." in Path(value).parts:
        raise ValueError("artifact name must not traverse directories")
    return value


def _sha256(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class ArtifactMetadata:
    artifact_id: str
    run_id: str
    name: str
    sha256: str
    size_bytes: int
    media_type: str
    object_path: str
    created_at: str
    labels: Mapping[str, str] = field(default_factory=dict)
    source: str | None = None


class FileArtifactStore:
    """Durable local artifact store with atomic object writes."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.objects_dir = self.root / "objects"
        self.runs_dir = self.root / "runs"
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def put_bytes(
        self,
        *,
        run_id: str,
        name: str,
        payload: bytes,
        media_type: str = "application/octet-stream",
        labels: Mapping[str, str] | None = None,
        source: str | None = None,
    ) -> ArtifactMetadata:
        safe_name = _safe_name(name)
        digest = _sha256(payload)
        obj_path = self._object_path(digest)
        self._atomic_write_once(obj_path, payload)
        meta = ArtifactMetadata(
            artifact_id=f"sha256:{digest}",
            run_id=run_id,
            name=safe_name,
            sha256=digest,
            size_bytes=len(payload),
            media_type=media_type,
            object_path=str(obj_path.relative_to(self.root)),
            created_at=_utc_now(),
            labels=dict(labels or {}),
            source=source,
        )
        self._append_manifest(run_id, meta)
        self._write_ref(run_id, safe_name, meta)
        return meta

    def put_text(
        self,
        *,
        run_id: str,
        name: str,
        text: str,
        media_type: str = "text/plain; charset=utf-8",
        labels: Mapping[str, str] | None = None,
        source: str | None = None,
    ) -> ArtifactMetadata:
        return self.put_bytes(
            run_id=run_id,
            name=name,
            payload=text.encode("utf-8"),
            media_type=media_type,
            labels=labels,
            source=source,
        )

    def put_json(
        self,
        *,
        run_id: str,
        name: str,
        payload: Any,
        labels: Mapping[str, str] | None = None,
        source: str | None = None,
    ) -> ArtifactMetadata:
        data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        return self.put_bytes(
            run_id=run_id,
            name=name,
            payload=data,
            media_type="application/json",
            labels=labels,
            source=source,
        )

    def read_bytes(self, artifact_id: str) -> bytes:
        digest = artifact_id.removeprefix("sha256:")
        path = self._object_path(digest)
        return path.read_bytes()

    def read_text(self, artifact_id: str) -> str:
        return self.read_bytes(artifact_id).decode("utf-8")

    def list_run(self, run_id: str) -> list[ArtifactMetadata]:
        manifest = self._manifest_path(run_id)
        if not manifest.exists():
            return []
        out: list[ArtifactMetadata] = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(ArtifactMetadata(**json.loads(line)))
        return out

    def get_run_ref(self, run_id: str, name: str) -> ArtifactMetadata:
        ref = self._ref_path(run_id, _safe_name(name))
        if not ref.exists():
            raise KeyError(f"no artifact named {name!r} for run {run_id!r}")
        return ArtifactMetadata(**json.loads(ref.read_text(encoding="utf-8")))

    def _object_path(self, digest: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid sha256 digest: {digest!r}")
        return self.objects_dir / digest[:2] / digest

    def _run_dir(self, run_id: str) -> Path:
        run_dir = self.runs_dir / _safe_name(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _manifest_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "manifest.jsonl"

    def _ref_path(self, run_id: str, name: str) -> Path:
        return self._run_dir(run_id) / "refs" / f"{name.replace('/', '__')}.json"

    def _append_manifest(self, run_id: str, meta: ArtifactMetadata) -> None:
        line = json.dumps(asdict(meta), sort_keys=True)
        path = self._manifest_path(run_id)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def _write_ref(self, run_id: str, name: str, meta: ArtifactMetadata) -> None:
        ref = self._ref_path(run_id, name)
        ref.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_replace(ref, json.dumps(asdict(meta), indent=2, sort_keys=True).encode("utf-8"))

    @staticmethod
    def _atomic_write_once(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
        finally:
            Path(tmp).unlink(missing_ok=True)

    @staticmethod
    def _atomic_replace(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)

