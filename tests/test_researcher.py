from unittest.mock import patch

import pytest

from atlas.agents.researcher import research_claim
from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import Claim, ClaimStatus
from atlas.kernel.provenance import make_provenance
from atlas.kernel.store import Store
from atlas.retrieval.ladder import ConceptLadder
from atlas.retrieval.loop import LoopResult
from atlas.retrieval.search import Candidate


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "atlas.db")
    yield s
    s.close()


@pytest.fixture
def fact_store(store, tmp_path):
    return FactStore(store, EventStore(tmp_path / "events.jsonl"))


def make_claim() -> Claim:
    return Claim(
        claim_id="c1",
        mission_id="m1",
        atom_text="flow matching improves sample efficiency",
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance("system"),
    )


def _fake_ladder() -> ConceptLadder:
    return ConceptLadder(canonical_names=["flow matching"])


def test_research_claim_spans_and_traces_candidates(store, fact_store):
    candidates = [
        Candidate("p1", "Paper One", "Flow matching is a generative technique.", None, "arxiv"),
    ]
    loop_result = LoopResult(candidates=tuple(candidates), stop_reason="SATURATION", iterations_run=1)

    with (
        patch("atlas.agents.researcher.build_ladder", return_value=_fake_ladder()),
        patch("atlas.agents.researcher.run_loop", return_value=loop_result),
    ):
        result = research_claim(make_claim(), store, fact_store)

    assert result.loop_result.stop_reason == "SATURATION"
    assert len(result.atom_span_pairs) >= 1
    atom_text, span_id, span_text = result.atom_span_pairs[0]
    assert atom_text == "flow matching improves sample efficiency"
    assert "Flow matching" in span_text

    # every span is persisted and traced into the mission
    assert store.get(span_id) is not None
    assert span_id in fact_store.traced_span_ids("m1")


def test_research_claim_skips_candidates_with_no_text(store, fact_store):
    candidates = [Candidate("p1", "", "", None, "arxiv")]
    loop_result = LoopResult(candidates=tuple(candidates), stop_reason="SATURATION", iterations_run=1)

    with (
        patch("atlas.agents.researcher.build_ladder", return_value=_fake_ladder()),
        patch("atlas.agents.researcher.run_loop", return_value=loop_result),
    ):
        result = research_claim(make_claim(), store, fact_store)

    assert result.atom_span_pairs == ()


def test_research_claim_passes_ladder_queries_into_loop(store, fact_store):
    loop_result = LoopResult(candidates=(), stop_reason="SATURATION", iterations_run=1)

    with (
        patch("atlas.agents.researcher.build_ladder", return_value=_fake_ladder()),
        patch("atlas.agents.researcher.run_loop", return_value=loop_result) as mock_loop,
    ):
        research_claim(make_claim(), store, fact_store)

    args, kwargs = mock_loop.call_args
    assert args[0] == "flow matching improves sample efficiency"
    assert args[1] == ["flow matching"]


def test_research_claim_evidence_traces_only_this_mission(store, fact_store):
    candidates = [Candidate("p1", "T", "Some abstract text here.", None, "arxiv")]
    loop_result = LoopResult(candidates=tuple(candidates), stop_reason="SATURATION", iterations_run=1)

    with (
        patch("atlas.agents.researcher.build_ladder", return_value=_fake_ladder()),
        patch("atlas.agents.researcher.run_loop", return_value=loop_result),
    ):
        research_claim(make_claim(), store, fact_store)

    assert fact_store.traced_span_ids("m2") == set()  # different mission untouched
