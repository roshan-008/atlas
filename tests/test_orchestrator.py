from unittest.mock import patch
from types import SimpleNamespace

import pytest

from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import (
    Claim,
    ClaimStatus,
    Location,
    MissionStatus,
    SourceSpan,
    Verdict,
    VerdictLabel,
)
from atlas.kernel.provenance import make_provenance
from atlas.kernel.state_machine import current_status
from atlas.kernel.store import Store
from atlas.orchestrator import run_propose
from atlas.retrieval.loop import LoopResult
from atlas.tree.report import NoveltyVerdict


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


@pytest.fixture
def proposal_file(tmp_path):
    p = tmp_path / "proposal.md"
    p.write_text("We propose flow matching for latent world-model rollouts.", encoding="utf-8")
    return p


def _claim(
    mission_id: str,
    *,
    atom_text: str = "flow matching for latent world-model rollouts",
) -> Claim:
    return Claim(
        claim_id="claim_fixed",
        mission_id=mission_id,
        atom_text=atom_text,
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance("system"),
    )


def test_run_propose_end_to_end_prior_art_found(proposal_file, store, fact_store, events):
    span = SourceSpan.create("s1", "doc1", Location(), "Flow matching improves efficiency.", "paper")
    store.put(span)

    def fake_decompose(text, mission_id, **kwargs):
        return [_claim(mission_id)]

    def fake_research_claim(claim, store_, fact_store_, **kwargs):
        fact_store_.record_span_traced(claim.mission_id, "s1", source="retrieval")
        return SimpleNamespace(
            claim=claim,
            loop_result=LoopResult(candidates=(), stop_reason="SATURATION", iterations_run=2),
            atom_span_pairs=((claim.atom_text, "s1", span.text),),
            queries=("flow matching",),
        )

    def fake_review_checklist(pairs, mission_id, **kwargs):
        atom_text, span_id, _ = pairs[0]
        return [
            Verdict(
                verdict_id="v1",
                mission_id=mission_id,
                atom_text=atom_text,
                span_id=span_id,
                label=VerdictLabel.ENTAILS,
                reviewer_model="ollama_chat/qwen2.5:7b",
                provenance=make_provenance("system"),
            )
        ]

    artifacts = run_propose(
        str(proposal_file),
        store,
        fact_store,
        events,
        decompose_fn=fake_decompose,
        research_fn=fake_research_claim,
        review_fn=fake_review_checklist,
    )

    assert artifacts.mission.status is MissionStatus.INTAKE  # object snapshot, not current status
    assert (
        current_status(artifacts.mission.mission_id, artifacts.mission.mission_id, MissionStatus.INTAKE, events)
        is MissionStatus.REPORTED
    )
    assert len(artifacts.report.atoms) == 1
    assert artifacts.report.atoms[0].verdict is NoveltyVerdict.PRIOR_ART_FOUND
    assert artifacts.report.atoms[0].grounding_span is not None
    assert artifacts.report.atoms[0].claim.cited_span_ids

    claim_id = artifacts.report.atoms[0].claim.claim_id
    assert (
        current_status(claim_id, artifacts.mission.mission_id, ClaimStatus.PROPOSED, events)
        is ClaimStatus.VERIFIED
    )


def test_run_propose_grounded_claim_with_no_retrieval_becomes_unestablished(
    proposal_file, store, fact_store, events
):
    def fake_decompose(text, mission_id, **kwargs):
        return [_claim(mission_id)]

    def fake_research_claim(claim, store_, fact_store_, **kwargs):
        return SimpleNamespace(
            claim=claim,
            loop_result=LoopResult(candidates=(), stop_reason="SATURATION", iterations_run=1),
            atom_span_pairs=(),  # nothing found
            queries=(),
        )

    def fake_review_checklist(pairs, mission_id, **kwargs):
        return []

    artifacts = run_propose(
        str(proposal_file),
        store,
        fact_store,
        events,
        decompose_fn=fake_decompose,
        research_fn=fake_research_claim,
        review_fn=fake_review_checklist,
    )

    assert artifacts.report.atoms[0].verdict is NoveltyVerdict.NO_PRIOR_ART_FOUND_IN_SCOPE
    claim_id = artifacts.report.atoms[0].claim.claim_id
    assert (
        current_status(claim_id, artifacts.mission.mission_id, ClaimStatus.PROPOSED, events)
        is ClaimStatus.UNESTABLISHED
    )


def test_run_propose_rejects_claim_not_grounded_in_proposal(proposal_file, store, fact_store, events):
    def fake_decompose(text, mission_id, **kwargs):
        return [_claim(mission_id, atom_text="adversarial robustness improves on ocean currents")]

    artifacts = run_propose(
        str(proposal_file),
        store,
        fact_store,
        events,
        decompose_fn=fake_decompose,
        research_fn=lambda *args, **kwargs: pytest.fail("ungrounded claims must not be researched"),
        review_fn=lambda *args, **kwargs: pytest.fail("ungrounded claims must not be reviewed"),
    )

    assert artifacts.report.atoms == ()
    assert len(artifacts.report.rejected_claims) == 1
    rejected = artifacts.report.rejected_claims[0]
    assert rejected.reason == "no exact supporting proposal span found"
    assert (
        current_status(rejected.claim.claim_id, artifacts.mission.mission_id, ClaimStatus.PROPOSED, events)
        is ClaimStatus.UNESTABLISHED
    )
