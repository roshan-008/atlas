"""Stage 5 tree generation and Stage 6 human approval.

This is protocol code, not an LLM. Each proposal atom becomes one auditable
hypothesis branch whose evidence basis comes only from gate-passed Evidence.
"""

from __future__ import annotations

import hashlib

from atlas.kernel.event_store import EventStore
from atlas.kernel.objects import (
    Branch,
    BranchStatus,
    Claim,
    Evidence,
    Mission,
    MissionStatus,
)
from atlas.kernel.provenance import make_provenance
from atlas.kernel.state_machine import current_status, transition
from atlas.kernel.store import Store
from atlas.tree.schema import ResearchTree, load_tree


class TreeWorkflowError(Exception):
    pass


def _branch_id(mission_id: str, claim_id: str) -> str:
    digest = hashlib.sha256(f"{mission_id}:{claim_id}".encode()).hexdigest()[:12]
    return f"branch_{digest}"


def build_tree(store: Store, events: EventStore, mission_id: str) -> ResearchTree:
    mission = store.get(mission_id)
    if not isinstance(mission, Mission):
        raise TreeWorkflowError(f"unknown mission {mission_id!r}")
    mission_status = current_status(
        mission_id, mission_id, MissionStatus.INTAKE, events
    )
    if mission_status not in (MissionStatus.REPORTED, MissionStatus.TREE_BUILT):
        raise TreeWorkflowError(
            f"mission {mission_id} must be REPORTED before tree generation; "
            f"current={mission_status.value}"
        )

    existing = [
        obj
        for obj in store.list(Branch)
        if isinstance(obj, Branch) and obj.mission_id == mission_id
    ]
    if existing:
        return load_tree(mission_id, existing, events)

    claims = [
        obj
        for obj in store.list(Claim)
        if isinstance(obj, Claim) and obj.mission_id == mission_id
    ]
    evidence = [obj for obj in store.list(Evidence) if isinstance(obj, Evidence)]
    by_claim: dict[str, list[Evidence]] = {}
    for item in evidence:
        if item.gate_passed:
            by_claim.setdefault(item.claim_id, []).append(item)

    branches: list[Branch] = []
    for claim in claims:
        basis = tuple(
            sorted(
                {
                    span_id
                    for item in by_claim.get(claim.claim_id, [])
                    for span_id in item.span_ids
                }
            )
        )
        branch = Branch(
            branch_id=_branch_id(mission_id, claim.claim_id),
            mission_id=mission_id,
            hypothesis=f"Experimentally evaluate: {claim.atom_text}",
            status=BranchStatus.DRAFT,
            provenance=make_provenance("system", inputs=claim.atom_text),
            evidence_basis=basis,
        )
        store.put(branch)
        transition(
            branch.branch_id,
            mission_id,
            BranchStatus.DRAFT,
            BranchStatus.PLANNED,
            events,
            reason=f"deterministic branch generated from claim {claim.claim_id}",
        )
        branches.append(branch)

    transition(
        mission_id,
        mission_id,
        MissionStatus.REPORTED,
        MissionStatus.TREE_BUILT,
        events,
        reason=f"research tree built with {len(branches)} branch(es)",
    )
    return load_tree(mission_id, branches, events)


def approve_tree(
    store: Store,
    events: EventStore,
    mission_id: str,
    branch_ids: set[str] | None = None,
) -> ResearchTree:
    mission = store.get(mission_id)
    if not isinstance(mission, Mission):
        raise TreeWorkflowError(f"unknown mission {mission_id!r}")
    mission_status = current_status(
        mission_id, mission_id, MissionStatus.INTAKE, events
    )
    if mission_status not in (MissionStatus.TREE_BUILT, MissionStatus.APPROVED):
        raise TreeWorkflowError(
            f"mission {mission_id} must be TREE_BUILT before approval; "
            f"current={mission_status.value}"
        )
    branches = [
        obj
        for obj in store.list(Branch)
        if isinstance(obj, Branch) and obj.mission_id == mission_id
    ]
    known = {branch.branch_id for branch in branches}
    selected = known if branch_ids is None else set(branch_ids)
    unknown = selected - known
    if unknown:
        raise TreeWorkflowError(f"unknown branches: {', '.join(sorted(unknown))}")
    if not selected:
        raise TreeWorkflowError("human approval must select at least one branch")

    for branch in branches:
        status = current_status(
            branch.branch_id, mission_id, BranchStatus.DRAFT, events
        )
        if branch.branch_id in selected:
            if status in (BranchStatus.PLANNED, BranchStatus.AWAITING_EXECUTION):
                transition(
                    branch.branch_id,
                    mission_id,
                    status,
                    BranchStatus.APPROVED,
                    events,
                    reason="explicit human approval",
                )
        elif status is BranchStatus.PLANNED:
            transition(
                branch.branch_id,
                mission_id,
                BranchStatus.PLANNED,
                BranchStatus.AWAITING_EXECUTION,
                events,
                reason="not selected at human approval gate",
            )

    if mission_status is MissionStatus.TREE_BUILT:
        transition(
            mission_id,
            mission_id,
            MissionStatus.TREE_BUILT,
            MissionStatus.APPROVED,
            events,
            reason=f"human approved {len(selected)} branch(es)",
        )
    return load_tree(mission_id, branches, events)
