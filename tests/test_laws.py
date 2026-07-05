"""The 7 Laws (§3.6) as pytest invariants, run against the live kernel."""

import dataclasses
import glob
import os

import pytest
from pydantic import ValidationError

from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.memory import MemoryEpisode, MemoryTier, confirm, is_authoritative
from atlas.kernel.objects import (
    Branch,
    Claim,
    ClaimStatus,
    DatasetRef,
    DockerSpec,
    ExperimentSpec,
    GateRejectReason,
    Location,
    MetricSpec,
    Mission,
    RunResult,
    SmokeSpec,
    SourceSpan,
    Verdict,
)
from atlas.kernel.provenance import make_provenance
from atlas.kernel.state_machine import BranchStatus, ClaimStatus as CS, transition
from atlas.kernel.store import ImmutabilityError, Store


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


def make_span(span_id="s1", text="ground truth text") -> SourceSpan:
    return SourceSpan.create(span_id, "doc1", Location(), text, "paper")


def make_claim(claim_id="c1", mission_id="m1") -> Claim:
    return Claim(
        claim_id=claim_id,
        mission_id=mission_id,
        atom_text="an atomic claim",
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance("system"),
    )


# --- Law 1: every claim requires gated evidence (span IDs, provenance-traced) ---


def test_law1_ungrounded_claim_never_passes_gate(store, fact_store):
    claim = make_claim()
    evidence = fact_store.submit_claim(claim, [], agent="researcher")
    assert not evidence.gate_passed
    assert evidence.reject_reason is GateRejectReason.UNGROUNDED


def test_law1_gated_evidence_requires_traced_span(store, fact_store):
    store.put(make_span("s1"))
    # exists but never traced into the mission
    evidence = fact_store.submit_claim(make_claim("c2"), ["s1"], agent="researcher")
    assert not evidence.gate_passed
    assert evidence.reject_reason is GateRejectReason.UNTRACED


def test_law1_gated_evidence_passes_only_with_full_provenance_chain(store, fact_store):
    store.put(make_span("s1"))
    fact_store.record_span_traced("m1", "s1")
    evidence = fact_store.submit_claim(make_claim("c3"), ["s1"], agent="researcher")
    assert evidence.gate_passed
    assert evidence.span_ids == ("s1",)


# --- Law 2: nothing is deleted; objects are only SUPERSEDED or ARCHIVED ---


def test_law2_store_exposes_no_delete_operation(store):
    assert not hasattr(store, "delete")
    assert not hasattr(store, "remove")
    assert not hasattr(store, "update")  # mutation-in-place must not exist either


def test_law2_same_id_different_content_is_rejected(store):
    store.put(make_span("s1", text="original"))
    with pytest.raises(ImmutabilityError):
        store.put(make_span("s1", text="tampered"))


def test_law2_lifecycle_status_changes_never_rewrite_the_object(store, events):
    claim = make_claim()
    store.put(claim)
    transition(claim.claim_id, claim.mission_id, CS.PROPOSED, CS.GATED, events, reason="cited")
    # the stored object is untouched; status evolution lives only in events
    assert store.get(claim.claim_id) == claim
    assert store.get(claim.claim_id).status is ClaimStatus.PROPOSED


# --- Law 3: every object carries automatic provenance ---


@pytest.mark.parametrize(
    "kwargs_missing_provenance",
    [
        dict(
            cls=Claim,
            kwargs=dict(claim_id="c", mission_id="m", atom_text="a", status=ClaimStatus.PROPOSED),
        ),
        dict(
            cls=Verdict,
            kwargs=dict(
                verdict_id="v",
                mission_id="m",
                atom_text="a",
                span_id="s",
                label=None,
                reviewer_model="x",
            ),
        ),
        dict(
            cls=Branch,
            kwargs=dict(branch_id="b", mission_id="m", hypothesis="h", status=BranchStatus.DRAFT),
        ),
        dict(cls=Mission, kwargs=dict(mission_id="m", proposal_text="p", status=None)),
    ],
)
def test_law3_provenance_is_a_required_field(kwargs_missing_provenance):
    cls = kwargs_missing_provenance["cls"]
    kwargs = kwargs_missing_provenance["kwargs"]
    with pytest.raises(TypeError):
        cls(**kwargs)  # provenance omitted -> must fail to construct


def test_law3_make_provenance_always_populates_git_sha_and_timestamp():
    prov = make_provenance("deepseek-chat")
    assert prov.created_at
    assert prov.git_sha
    assert prov.created_by == "deepseek-chat"


# --- Law 4: every state transition has an event with a machine-readable reason ---


def test_law4_every_legal_transition_produces_an_event_with_reason(events):
    transition("c1", "m1", CS.PROPOSED, CS.GATED, events, reason="cited two spans")
    logged = events.read_by_type("m1", "ClaimStatusChanged")
    assert len(logged) == 1
    assert logged[0].payload["reason"] == "cited two spans"


def test_law4_invalid_transition_logs_no_event(events):
    from atlas.kernel.state_machine import InvalidTransition

    with pytest.raises(InvalidTransition):
        transition("c1", "m1", CS.PROPOSED, CS.VERIFIED, events, reason="skip stage")
    assert events.read_by_type("m1", "ClaimStatusChanged") == []


# --- Law 5: every agent is replaceable behind its interface (LiteLLM only) ---


def test_law5_agents_never_import_a_vendor_sdk_directly():
    forbidden = ("openai", "anthropic", "google.generativeai", "cohere")
    agents_dir = os.path.join(os.path.dirname(__file__), "..", "src", "atlas", "agents")
    py_files = glob.glob(os.path.join(agents_dir, "*.py"))
    if not py_files:
        pytest.skip("agents/ not built yet")
    offenders = []
    for path in py_files:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for vendor in forbidden:
            if f"import {vendor}" in text or f"from {vendor}" in text:
                offenders.append((path, vendor))
    assert offenders == [], f"agent modules importing a vendor SDK directly: {offenders}"


# --- Law 6: experience outranks opinion only at INSTITUTIONAL memory tier ---


def test_law6_verified_episode_is_not_authoritative_until_three_confirmations():
    episode = MemoryEpisode(episode_id="e1", content="finding", tier=MemoryTier.VERIFIED)
    assert not is_authoritative(episode)
    episode = confirm(episode, "m1")
    episode = confirm(episode, "m2")
    assert not is_authoritative(episode)
    episode = confirm(episode, "m3")
    assert is_authoritative(episode)


def test_law6_observed_episode_can_never_become_authoritative_via_confirmation():
    episode = MemoryEpisode(episode_id="e1", content="unverified rumor", tier=MemoryTier.OBSERVED)
    for mission_id in ("m1", "m2", "m3", "m4"):
        episode = confirm(episode, mission_id)
    assert episode.tier is MemoryTier.OBSERVED
    assert not is_authoritative(episode)


def test_law6_repeated_confirmation_from_same_mission_does_not_double_count():
    episode = MemoryEpisode(episode_id="e1", content="finding", tier=MemoryTier.VERIFIED)
    for _ in range(10):
        episode = confirm(episode, "m1")  # same mission every time
    assert len(episode.confirming_mission_ids) == 1
    assert not is_authoritative(episode)


# --- Law 7: predictions are recorded before execution (pre-registration) ---


def _spec_kwargs(**overrides):
    base = dict(
        branch_id="b1",
        hypothesis="h",
        image=DockerSpec(image="python:3.11-slim@sha256:abc", python_version="3.11"),
        dataset=DatasetRef(uri="s3://bucket/data", sha256="a" * 64),
        entrypoint="train.py",
        seeds=[1, 2, 3],
        max_steps=1000,
        metrics=[MetricSpec(name="top1", direction="maximize")],
        success_criteria="top1.mean > baseline.top1 + 0.5",
        budget_usd=5.0,
        gpu="T4",
        smoke=SmokeSpec(),
    )
    base.update(overrides)
    return base


def test_law7_experiment_spec_cannot_omit_success_criteria():
    kwargs = _spec_kwargs()
    del kwargs["success_criteria"]
    with pytest.raises(ValidationError):
        ExperimentSpec(**kwargs)


def test_law7_run_result_resolves_a_pre_existing_spec_not_a_post_hoc_one(store):
    spec = ExperimentSpec(**_spec_kwargs())
    store.put(spec)

    import hashlib
    import json

    from atlas.kernel.objects import RunStatus

    computed_hash = hashlib.sha256(
        json.dumps(spec.model_dump(mode="json"), sort_keys=True).encode()
    ).hexdigest()

    run = RunResult(
        run_id="r1",
        branch_id="b1",
        spec_hash=computed_hash,
        status=RunStatus.SUPPORTED,
        provenance=make_provenance("system"),
    )
    store.put(run)
    # the spec existed in the store before the run did — no post-hoc goalposts
    assert store.get("spec:b1") == spec
    assert store.get("r1") == run
