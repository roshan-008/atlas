import pytest

from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore, RetryCapExceeded, gate
from atlas.kernel.objects import Claim, ClaimStatus, GateRejectReason, Location, SourceSpan
from atlas.kernel.provenance import make_provenance
from atlas.kernel.store import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "atlas.db")
    yield s
    s.close()


@pytest.fixture
def events(tmp_path):
    return EventStore(tmp_path / "events.jsonl")


@pytest.fixture
def fact_store(store, events):
    return FactStore(store, events)


def make_span(span_id="s1", text="a span of real text") -> SourceSpan:
    return SourceSpan.create(span_id, "doc1", Location(), text, "paper")


def make_claim(claim_id="c1", mission_id="m1") -> Claim:
    return Claim(
        claim_id=claim_id,
        mission_id=mission_id,
        atom_text="an atomic claim",
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance("system"),
    )


# --- gate() pure checks ---------------------------------------------------


def test_gate_rejects_ungrounded_claim(store):
    claim = make_claim()
    result = gate(claim, [], store, traced_span_ids=set())
    assert not result.passed
    assert result.reason is GateRejectReason.UNGROUNDED


def test_gate_rejects_missing_span(store):
    claim = make_claim()
    result = gate(claim, ["nonexistent"], store, traced_span_ids={"nonexistent"})
    assert not result.passed
    assert result.reason is GateRejectReason.MISSING


def test_gate_rejects_untraced_span(store):
    store.put(make_span("s1"))
    claim = make_claim()
    result = gate(claim, ["s1"], store, traced_span_ids=set())  # exists but not traced
    assert not result.passed
    assert result.reason is GateRejectReason.UNTRACED


def test_gate_passes_when_all_checks_satisfied(store):
    store.put(make_span("s1"))
    claim = make_claim()
    result = gate(claim, ["s1"], store, traced_span_ids={"s1"})
    assert result.passed
    assert result.reason is None
    assert result.span_ids == ("s1",)


# --- FactStore orchestration ----------------------------------------------


def test_submit_claim_passes_when_span_traced(fact_store, store):
    store.put(make_span("s1"))
    fact_store.record_span_traced("m1", "s1")
    claim = make_claim()
    evidence = fact_store.submit_claim(claim, ["s1"], agent="researcher")
    assert evidence.gate_passed
    assert evidence.span_ids == ("s1",)


def test_submit_claim_logs_rejection_event(fact_store, events):
    claim = make_claim()
    fact_store.submit_claim(claim, [], agent="researcher")
    rejections = events.read_by_type("m1", "GateRejected")
    assert len(rejections) == 1
    assert rejections[0].payload["reason"] == "UNGROUNDED"
    assert rejections[0].payload["agent"] == "researcher"


def test_retry_cap_exceeded_after_two_rejections(fact_store):
    claim = make_claim()
    fact_store.submit_claim(claim, [], agent="researcher")  # rejection 1, ok
    with pytest.raises(RetryCapExceeded):
        fact_store.submit_claim(claim, [], agent="researcher")  # rejection 2, cap hit


def test_traced_span_ids_tracks_writeback_source(fact_store):
    fact_store.record_span_traced("m1", "s1", source="writeback")
    assert "s1" in fact_store.traced_span_ids("m1")


def test_traced_span_ids_scoped_per_mission(fact_store):
    fact_store.record_span_traced("m1", "s1")
    fact_store.record_span_traced("m2", "s2")
    assert fact_store.traced_span_ids("m1") == {"s1"}
    assert fact_store.traced_span_ids("m2") == {"s2"}
