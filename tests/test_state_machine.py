import pytest

from atlas.kernel.event_store import EventStore
from atlas.kernel.objects import BranchStatus, ClaimStatus, MissionStatus
from atlas.kernel.state_machine import InvalidTransition, current_status, transition


@pytest.fixture
def events(tmp_path):
    return EventStore(tmp_path / "events.jsonl")


def test_valid_claim_transition_logs_event(events):
    transition("c1", "m1", ClaimStatus.PROPOSED, ClaimStatus.GATED, events, reason="cited")
    logged = events.read_by_type("m1", "ClaimStatusChanged")
    assert len(logged) == 1
    assert logged[0].payload == {
        "claim_id": "c1",
        "from": "PROPOSED",
        "to": "GATED",
        "reason": "cited",
    }


def test_invalid_claim_transition_raises_and_logs_nothing(events):
    with pytest.raises(InvalidTransition):
        transition("c1", "m1", ClaimStatus.PROPOSED, ClaimStatus.VERIFIED, events, reason="skip")
    assert events.read_by_type("m1", "ClaimStatusChanged") == []


def test_current_status_folds_event_log(events):
    transition("c1", "m1", ClaimStatus.PROPOSED, ClaimStatus.GATED, events, reason="cited")
    transition("c1", "m1", ClaimStatus.GATED, ClaimStatus.VERIFIED, events, reason="entailed")
    status = current_status("c1", "m1", ClaimStatus.PROPOSED, events)
    assert status is ClaimStatus.VERIFIED


def test_current_status_scoped_to_object_id(events):
    transition("c1", "m1", ClaimStatus.PROPOSED, ClaimStatus.GATED, events, reason="cited")
    status = current_status("c2", "m1", ClaimStatus.PROPOSED, events)
    assert status is ClaimStatus.PROPOSED  # untouched


def test_branch_supported_requires_run_result(events):
    with pytest.raises(InvalidTransition, match="RunResult"):
        transition("b1", "m1", BranchStatus.RUNNING, BranchStatus.SUPPORTED, events, reason="win")


def test_branch_supported_passes_with_run_result(events):
    transition(
        "b1",
        "m1",
        BranchStatus.RUNNING,
        BranchStatus.SUPPORTED,
        events,
        reason="win",
        run_result_ids=("r1",),
    )
    assert current_status("b1", "m1", BranchStatus.DRAFT, events) is BranchStatus.SUPPORTED


def test_branch_terminal_states_have_no_outgoing_transitions(events):
    with pytest.raises(InvalidTransition):
        transition("b1", "m1", BranchStatus.SUPPORTED, BranchStatus.RUNNING, events, reason="retry")


def test_mission_full_lifecycle_up_to_reported(events):
    transition("m1", "m1", MissionStatus.INTAKE, MissionStatus.SEARCHED, events, reason="ladder built")
    transition("m1", "m1", MissionStatus.SEARCHED, MissionStatus.REVIEWED, events, reason="reviewer done")
    transition("m1", "m1", MissionStatus.REVIEWED, MissionStatus.REPORTED, events, reason="report rendered")
    assert current_status("m1", "m1", MissionStatus.INTAKE, events) is MissionStatus.REPORTED


def test_mission_cannot_skip_stages(events):
    with pytest.raises(InvalidTransition):
        transition("m1", "m1", MissionStatus.INTAKE, MissionStatus.REPORTED, events, reason="shortcut")
