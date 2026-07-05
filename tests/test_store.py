import threading

import pytest

from atlas.kernel.objects import (
    Claim,
    ClaimStatus,
    Location,
    Provenance,
    SourceSpan,
)
from atlas.kernel.store import ImmutabilityError, Store


def make_provenance() -> Provenance:
    return Provenance(created_at="2026-01-01T00:00:00Z", created_by="system", git_sha="deadbeef")


def make_span(span_id="s1", text="hello world") -> SourceSpan:
    return SourceSpan.create(span_id, "doc1", Location(char_start=0, char_end=len(text)), text, "paper")


def make_claim(claim_id="c1") -> Claim:
    return Claim(
        claim_id=claim_id,
        mission_id="m1",
        atom_text="atom",
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance(),
    )


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "atlas.db")
    yield s
    s.close()


def test_round_trip_source_span(store):
    span = make_span()
    store.put(span)
    loaded = store.get("s1")
    assert loaded == span


def test_round_trip_claim_with_nested_provenance(store):
    claim = make_claim()
    store.put(claim)
    loaded = store.get("c1")
    assert loaded == claim
    assert isinstance(loaded, Claim)
    assert loaded.provenance == claim.provenance


def test_get_missing_returns_none(store):
    assert store.get("nope") is None


def test_list_filters_by_type(store):
    store.put(make_span("s1"))
    store.put(make_span("s2", text="different text"))
    store.put(make_claim("c1"))
    spans = store.list(SourceSpan)
    assert {s.span_id for s in spans} == {"s1", "s2"}


def test_put_is_idempotent_for_identical_content(store):
    span = make_span()
    store.put(span)
    store.put(span)  # no-op, same content
    assert store.get("s1") == span


def test_put_rejects_mutation_of_existing_id(store):
    store.put(make_span("s1", text="original"))
    with pytest.raises(ImmutabilityError):
        store.put(make_span("s1", text="tampered"))


def test_put_many_is_atomic_on_failure(store):
    good = make_span("s1", text="original")
    store.put(good)
    conflicting = make_span("s1", text="different")  # will violate immutability mid-batch
    other = make_span("s2", text="fresh")
    with pytest.raises(ImmutabilityError):
        store.put_many([other, conflicting])
    # the whole batch must have rolled back — s2 must NOT have been committed
    assert store.get("s2") is None


def test_single_writer_serializes_concurrent_puts(store):
    n = 50
    errors = []

    def writer(i):
        try:
            store.put(make_span(f"s{i}", text=f"text-{i}"))
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(store.list(SourceSpan)) == n
