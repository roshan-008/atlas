import dataclasses

import pytest
from pydantic import ValidationError

from atlas.kernel.objects import (
    Claim,
    ClaimStatus,
    DatasetRef,
    DockerSpec,
    ExperimentSpec,
    Location,
    MetricSpec,
    Provenance,
    RunResult,
    RunStatus,
    SmokeSpec,
    SourceSpan,
    sha256_of,
)


def make_provenance() -> Provenance:
    return Provenance(
        created_at="2026-01-01T00:00:00Z",
        created_by="system",
        git_sha="deadbeef",
    )


# --- SourceSpan -------------------------------------------------------------


def test_source_span_construction_and_sha256():
    span = SourceSpan.create(
        span_id="2401.12345:sec4:p2:s3",
        doc_id="2401.12345",
        location=Location(section="4", paragraph=2, sentence=3),
        text="Flow matching improves sample efficiency.",
        doc_type="paper",
    )
    assert span.sha256 == sha256_of("Flow matching improves sample efficiency.")


def test_source_span_rejects_tampered_sha256():
    with pytest.raises(ValueError, match="sha256 mismatch"):
        SourceSpan(
            span_id="x:1",
            doc_id="x",
            location=Location(),
            text="real text",
            doc_type="paper",
            sha256="0" * 64,  # wrong on purpose
        )


def test_source_span_is_immutable():
    span = SourceSpan.create("x:1", "x", Location(), "hello", "paper")
    with pytest.raises(dataclasses.FrozenInstanceError):
        span.text = "tampered"  # type: ignore[misc]


# --- Claim --------------------------------------------------------------


def test_claim_construction():
    claim = Claim(
        claim_id="c1",
        mission_id="m1",
        atom_text="flow matching for latent world-model rollouts",
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance(),
    )
    assert claim.status is ClaimStatus.PROPOSED
    assert claim.cited_span_ids == ()


def test_claim_is_immutable():
    claim = Claim(
        claim_id="c1",
        mission_id="m1",
        atom_text="atom",
        status=ClaimStatus.PROPOSED,
        provenance=make_provenance(),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        claim.status = ClaimStatus.VERIFIED  # type: ignore[misc]


# --- ExperimentSpec (pydantic) ------------------------------------------


def _spec_kwargs(**overrides):
    base = dict(
        branch_id="b1",
        hypothesis="flow matching beats diffusion at low data",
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


def test_experiment_spec_valid():
    spec = ExperimentSpec(**_spec_kwargs())
    assert len(spec.seeds) == 3


def test_experiment_spec_rejects_fewer_than_three_seeds():
    with pytest.raises(ValidationError, match="seeds"):
        ExperimentSpec(**_spec_kwargs(seeds=[1, 2]))


def test_experiment_spec_rejects_latest_image_tag():
    with pytest.raises(ValidationError):
        DockerSpec(image="python:latest", python_version="3.11")


def test_experiment_spec_rejects_nonpositive_budget():
    with pytest.raises(ValidationError, match="budget_usd"):
        ExperimentSpec(**_spec_kwargs(budget_usd=0))


def test_metric_spec_expected_range_requires_citation():
    with pytest.raises(ValidationError, match="expected_range"):
        MetricSpec(name="top1", direction="maximize", expected_range=(0.8, 0.9))
    # with citation, passes
    MetricSpec(
        name="top1",
        direction="maximize",
        expected_range=(0.8, 0.9),
        expected_range_span_id="2401.12345:sec4:p2:s3",
    )


# --- RunResult ------------------------------------------------------------


def test_run_result_construction():
    run = RunResult(
        run_id="r1",
        branch_id="b1",
        spec_hash="abc123",
        status=RunStatus.SUPPORTED,
        provenance=make_provenance(),
        metric_values={"top1": 0.91},
        cost_usd=1.23,
    )
    assert run.status is RunStatus.SUPPORTED
    assert run.metric_values["top1"] == 0.91
