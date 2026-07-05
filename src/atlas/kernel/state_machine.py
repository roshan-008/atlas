"""Object lifecycle transitions (§3.5).

Event-sourced: a status change is recorded as an event, never as a re-stored
mutated object. The Claim/Branch/Mission object in the Store stays exactly as
first written (Law 2 — nothing is deleted or mutated); "current status" is
folded from the event log (Law 4 — every transition has an event with a
machine-readable reason).
"""

from __future__ import annotations

from enum import Enum
from typing import TypeVar

from atlas.kernel.event_store import EventStore
from atlas.kernel.objects import BranchStatus, ClaimStatus, MissionStatus

E = TypeVar("E", bound=Enum)


class InvalidTransition(Exception):
    pass


CLAIM_TRANSITIONS: dict[ClaimStatus, frozenset[ClaimStatus]] = {
    ClaimStatus.PROPOSED: frozenset({ClaimStatus.GATED}),
    ClaimStatus.GATED: frozenset(
        {ClaimStatus.VERIFIED, ClaimStatus.CONTRADICTED, ClaimStatus.UNESTABLISHED}
    ),
    ClaimStatus.VERIFIED: frozenset(),
    ClaimStatus.CONTRADICTED: frozenset(),
    ClaimStatus.UNESTABLISHED: frozenset(),
}

BRANCH_TRANSITIONS: dict[BranchStatus, frozenset[BranchStatus]] = {
    BranchStatus.DRAFT: frozenset({BranchStatus.PLANNED}),
    BranchStatus.PLANNED: frozenset({BranchStatus.APPROVED, BranchStatus.AWAITING_EXECUTION}),
    BranchStatus.AWAITING_EXECUTION: frozenset({BranchStatus.APPROVED}),
    BranchStatus.APPROVED: frozenset({BranchStatus.RUNNING}),
    BranchStatus.RUNNING: frozenset(
        {
            BranchStatus.SUPPORTED,
            BranchStatus.CONTRADICTED,
            BranchStatus.IMPLAUSIBLE,
            BranchStatus.INFRA_FAILURE,
        }
    ),
    BranchStatus.SUPPORTED: frozenset(),
    BranchStatus.CONTRADICTED: frozenset(),
    BranchStatus.IMPLAUSIBLE: frozenset(),
    BranchStatus.INFRA_FAILURE: frozenset(),
}

MISSION_TRANSITIONS: dict[MissionStatus, frozenset[MissionStatus]] = {
    MissionStatus.INTAKE: frozenset({MissionStatus.SEARCHED}),
    MissionStatus.SEARCHED: frozenset({MissionStatus.REVIEWED}),
    MissionStatus.REVIEWED: frozenset({MissionStatus.REPORTED}),
    MissionStatus.REPORTED: frozenset({MissionStatus.TREE_BUILT}),
    MissionStatus.TREE_BUILT: frozenset({MissionStatus.APPROVED}),
    MissionStatus.APPROVED: frozenset({MissionStatus.EXECUTING}),
    MissionStatus.EXECUTING: frozenset({MissionStatus.RESOLVED}),
    MissionStatus.RESOLVED: frozenset(),
}

# (transition table, event type, payload id field)
_TABLES: dict[type, tuple[dict, str, str]] = {
    ClaimStatus: (CLAIM_TRANSITIONS, "ClaimStatusChanged", "claim_id"),
    BranchStatus: (BRANCH_TRANSITIONS, "BranchStatusChanged", "branch_id"),
    MissionStatus: (MISSION_TRANSITIONS, "MissionStatusChanged", "mission_id"),
}


def transition(
    object_id: str,
    mission_id: str,
    current: E,
    new_status: E,
    events: EventStore,
    reason: str,
    run_result_ids: tuple[str, ...] = (),
) -> None:
    """Validate and log a lifecycle transition. Raises InvalidTransition and
    logs nothing if the move isn't legal."""
    table, event_type, id_field = _TABLES[type(current)]
    allowed = table.get(current, frozenset())
    if new_status not in allowed:
        raise InvalidTransition(
            f"{type(current).__name__} {current.value} -> {new_status.value} not allowed"
        )
    if new_status is BranchStatus.SUPPORTED and len(run_result_ids) == 0:
        raise InvalidTransition(
            "Branch -> SUPPORTED requires >=1 RunResult linked via TESTS "
            "with verified write-back spans (§3.5)"
        )
    events.append(
        mission_id,
        event_type,
        {
            id_field: object_id,
            "from": current.value,
            "to": new_status.value,
            "reason": reason,
        },
    )


def current_status(object_id: str, mission_id: str, initial: E, events: EventStore) -> E:
    """Fold the event log to find the current status of an object."""
    enum_cls = type(initial)
    _, event_type, id_field = _TABLES[enum_cls]
    status = initial
    for e in events.read_by_type(mission_id, event_type):
        if e.payload.get(id_field) == object_id:
            status = enum_cls(e.payload["to"])
    return status
