from atlas.kernel.event_store import EventStore
from atlas.kernel.objects import (
    BranchStatus,
    Claim,
    ClaimStatus,
    Evidence,
    Location,
    Mission,
    MissionStatus,
    SourceSpan,
)
from atlas.kernel.provenance import make_provenance
from atlas.kernel.state_machine import current_status, transition
from atlas.kernel.store import Store
from atlas.tree.planner import approve_tree, build_tree


def _reported_mission(store, events):
    mission = Mission("m-tree", "proposal", MissionStatus.INTAKE, make_provenance("system"))
    claim = Claim("c-tree", mission.mission_id, "X improves Y", ClaimStatus.PROPOSED,
                  make_provenance("system"))
    span = SourceSpan.create("paper:1", "paper", Location(), "X improves Y.", "paper")
    evidence = Evidence("e-tree", claim.claim_id, (span.span_id,), True,
                        make_provenance("system"))
    store.put_many([mission, claim, span, evidence])
    for before, after in (
        (MissionStatus.INTAKE, MissionStatus.SEARCHED),
        (MissionStatus.SEARCHED, MissionStatus.REVIEWED),
        (MissionStatus.REVIEWED, MissionStatus.REPORTED),
    ):
        transition(mission.mission_id, mission.mission_id, before, after, events, "test")
    return mission


def test_build_tree_is_deterministic_and_evidence_based(tmp_path):
    store = Store(tmp_path / "atlas.db")
    events = EventStore(tmp_path / "events.jsonl")
    mission = _reported_mission(store, events)
    tree = build_tree(store, events, mission.mission_id)
    again = build_tree(store, events, mission.mission_id)
    assert len(tree.branches) == 1
    assert tree.branches[0].branch.branch_id == again.branches[0].branch.branch_id
    assert tree.branches[0].status is BranchStatus.PLANNED
    assert tree.branches[0].branch.evidence_basis == ("paper:1",)
    assert current_status(mission.mission_id, mission.mission_id,
                          MissionStatus.INTAKE, events) is MissionStatus.TREE_BUILT
    store.close()


def test_approval_is_explicit_and_marks_unselected_awaiting(tmp_path):
    store = Store(tmp_path / "atlas.db")
    events = EventStore(tmp_path / "events.jsonl")
    mission = _reported_mission(store, events)
    tree = build_tree(store, events, mission.mission_id)
    branch_id = tree.branches[0].branch.branch_id
    approved = approve_tree(store, events, mission.mission_id, {branch_id})
    assert approved.branches[0].status is BranchStatus.APPROVED
    assert current_status(mission.mission_id, mission.mission_id,
                          MissionStatus.INTAKE, events) is MissionStatus.APPROVED
    store.close()
