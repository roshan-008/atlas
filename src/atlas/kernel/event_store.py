"""Append-only JSONL event log through a serialized writer (§2, Law 4).

Every state transition, gate rejection, and pipeline decision is an event.
Nothing here computes anything — it appends and reads. This is the audit
trail (`atlas log`), not a "replay" mechanism (§7.6): LLM reasoning is
never replayed, only recorded.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _new_event_id() -> str:
    return f"evt_{uuid.uuid4().hex[:16]}"


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    mission_id: str
    event_type: str  # e.g. "GateRejected", "ClaimStatusChanged", "SearchQuery"
    payload: dict[str, Any]  # machine-readable reason (Law 4)
    timestamp: str
    parent_event_id: str | None = None


class EventStore:
    """Single append-only JSONL file; writes serialized through a lock."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._path.touch(exist_ok=True)

    def append(
        self,
        mission_id: str,
        event_type: str,
        payload: dict[str, Any],
        parent_event_id: str | None = None,
    ) -> Event:
        event = Event(
            event_id=_new_event_id(),
            mission_id=mission_id,
            event_type=event_type,
            payload=payload,
            timestamp=datetime.now(timezone.utc).isoformat(),
            parent_event_id=parent_event_id,
        )
        line = json.dumps(asdict(event), sort_keys=True)
        with self._write_lock:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        return event

    def read_all(self) -> list[Event]:
        return list(self._iter_events())

    def read_mission(self, mission_id: str) -> list[Event]:
        return [e for e in self._iter_events() if e.mission_id == mission_id]

    def read_by_type(self, mission_id: str, event_type: str) -> list[Event]:
        return [
            e
            for e in self._iter_events()
            if e.mission_id == mission_id and e.event_type == event_type
        ]

    def _iter_events(self) -> Iterator[Event]:
        if not self._path.exists():
            return
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield Event(**json.loads(line))
