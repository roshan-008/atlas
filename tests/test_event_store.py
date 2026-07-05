import threading

from atlas.kernel.event_store import EventStore


def test_append_and_read_all(tmp_path):
    store = EventStore(tmp_path / "events.jsonl")
    e1 = store.append("m1", "ClaimProposed", {"claim_id": "c1"})
    e2 = store.append("m1", "GateRejected", {"claim_id": "c1", "reason": "UNGROUNDED"})

    events = store.read_all()
    assert [e.event_id for e in events] == [e1.event_id, e2.event_id]
    assert events[1].payload["reason"] == "UNGROUNDED"


def test_read_mission_filters(tmp_path):
    store = EventStore(tmp_path / "events.jsonl")
    store.append("m1", "ClaimProposed", {"claim_id": "c1"})
    store.append("m2", "ClaimProposed", {"claim_id": "c2"})

    m1_events = store.read_mission("m1")
    assert len(m1_events) == 1
    assert m1_events[0].mission_id == "m1"


def test_read_by_type(tmp_path):
    store = EventStore(tmp_path / "events.jsonl")
    store.append("m1", "ClaimProposed", {"claim_id": "c1"})
    store.append("m1", "GateRejected", {"claim_id": "c1", "reason": "MISSING"})
    store.append("m1", "GateRejected", {"claim_id": "c1", "reason": "MISSING"})

    rejections = store.read_by_type("m1", "GateRejected")
    assert len(rejections) == 2


def test_parent_event_id_chains(tmp_path):
    store = EventStore(tmp_path / "events.jsonl")
    root = store.append("m1", "ClaimProposed", {"claim_id": "c1"})
    child = store.append("m1", "GateRejected", {"claim_id": "c1"}, parent_event_id=root.event_id)
    assert child.parent_event_id == root.event_id


def test_events_persist_across_store_instances(tmp_path):
    path = tmp_path / "events.jsonl"
    EventStore(path).append("m1", "ClaimProposed", {"claim_id": "c1"})
    reopened = EventStore(path)
    assert len(reopened.read_all()) == 1


def test_concurrent_appends_are_serialized_and_lossless(tmp_path):
    store = EventStore(tmp_path / "events.jsonl")
    n = 50
    errors = []

    def writer(i):
        try:
            store.append("m1", "ClaimProposed", {"i": i})
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    events = store.read_all()
    assert len(events) == n
    assert {e.payload["i"] for e in events} == set(range(n))
