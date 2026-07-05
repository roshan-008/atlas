"""Typed, immutable kernel objects. No LLM calls here — this is the physics (§3.1).

SourceSpan, Claim, Verdict, Evidence, Branch live as frozen dataclasses with
structural (not learned) invariants. ExperimentSpec is a Pydantic model per
§7.1 since it is a validated external contract, not an internal record.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Provenance — Law 3: every object carries automatic provenance.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Provenance:
    created_at: str  # ISO 8601 UTC
    created_by: str  # model id ("deepseek-chat", "ollama:qwen2.5:7b") or "system" / "human"
    git_sha: str
    parent_event_id: str | None = None
    prompt_hash: str | None = None
    inputs_hash: str | None = None


# ---------------------------------------------------------------------------
# SourceSpan — the ground-truth primitive (§3.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Location:
    section: str | None = None
    paragraph: int | None = None
    sentence: int | None = None
    char_start: int | None = None
    char_end: int | None = None


DocType = Literal["paper", "run_artifact", "proposal"]


@dataclass(frozen=True, slots=True)
class SourceSpan:
    span_id: str  # "2401.12345:sec4:p2:s3" | "run:b3-r1:metrics:l17"
    doc_id: str
    location: Location
    text: str  # verbatim
    doc_type: DocType
    sha256: str  # of text — tamper-evident

    def __post_init__(self) -> None:
        expected = sha256_of(self.text)
        if self.sha256 != expected:
            raise ValueError(
                f"SourceSpan {self.span_id}: sha256 mismatch "
                f"(stored={self.sha256!r}, computed={expected!r}) — tamper-evident check failed"
            )

    @classmethod
    def create(
        cls,
        span_id: str,
        doc_id: str,
        location: Location,
        text: str,
        doc_type: DocType,
    ) -> "SourceSpan":
        return cls(
            span_id=span_id,
            doc_id=doc_id,
            location=location,
            text=text,
            doc_type=doc_type,
            sha256=sha256_of(text),
        )


# ---------------------------------------------------------------------------
# Claim — Stage 1 atom, gated then verified (§3.5)
# ---------------------------------------------------------------------------


class ClaimStatus(str, Enum):
    PROPOSED = "PROPOSED"
    GATED = "GATED"
    VERIFIED = "VERIFIED"
    CONTRADICTED = "CONTRADICTED"
    UNESTABLISHED = "UNESTABLISHED"


@dataclass(frozen=True, slots=True)
class Claim:
    claim_id: str
    mission_id: str
    atom_text: str  # the proposal atom, verbatim
    status: ClaimStatus
    provenance: Provenance
    cited_span_ids: tuple[str, ...] = field(default_factory=tuple)
    supersedes: str | None = None  # Law 2: transitions supersede, never delete


# ---------------------------------------------------------------------------
# Verdict — the Reviewer's isolated entailment judgment (§5)
# ---------------------------------------------------------------------------


class VerdictLabel(str, Enum):
    ENTAILS = "ENTAILS"
    CONTRADICTS = "CONTRADICTS"
    NOT_ADDRESSED = "NOT_ADDRESSED"


@dataclass(frozen=True, slots=True)
class Verdict:
    verdict_id: str
    mission_id: str
    atom_text: str  # proposal_atom triple — stance-blind, no report prose
    span_id: str
    label: VerdictLabel
    reviewer_model: str
    provenance: Provenance


# ---------------------------------------------------------------------------
# Evidence — the fact-store gate's verdict on a claim's citations (§3.3)
# ---------------------------------------------------------------------------


class GateRejectReason(str, Enum):
    MISSING = "MISSING"  # span ID does not exist
    UNTRACED = "UNTRACED"  # span not provenance-traced to this mission
    UNGROUNDED = "UNGROUNDED"  # claim has zero citations


@dataclass(frozen=True, slots=True)
class Evidence:
    evidence_id: str
    claim_id: str
    span_ids: tuple[str, ...]
    gate_passed: bool
    provenance: Provenance
    reject_reason: GateRejectReason | None = None


# ---------------------------------------------------------------------------
# Branch — a research-tree hypothesis (§3.5, §7)
# ---------------------------------------------------------------------------


class BranchStatus(str, Enum):
    DRAFT = "DRAFT"
    PLANNED = "PLANNED"
    AWAITING_EXECUTION = "AWAITING_EXECUTION"
    APPROVED = "APPROVED"
    RUNNING = "RUNNING"
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    IMPLAUSIBLE = "IMPLAUSIBLE"
    INFRA_FAILURE = "INFRA_FAILURE"


@dataclass(frozen=True, slots=True)
class Branch:
    branch_id: str
    mission_id: str
    hypothesis: str
    status: BranchStatus
    provenance: Provenance
    evidence_basis: tuple[str, ...] = field(default_factory=tuple)  # span/evidence ids
    cost_estimate_usd: float | None = None
    run_result_ids: tuple[str, ...] = field(default_factory=tuple)
    supersedes: str | None = None


# ---------------------------------------------------------------------------
# Mission — the overall pipeline run (§3.5)
# ---------------------------------------------------------------------------


class MissionStatus(str, Enum):
    INTAKE = "INTAKE"
    SEARCHED = "SEARCHED"
    REVIEWED = "REVIEWED"
    REPORTED = "REPORTED"
    TREE_BUILT = "TREE_BUILT"
    APPROVED = "APPROVED"
    EXECUTING = "EXECUTING"
    RESOLVED = "RESOLVED"


@dataclass(frozen=True, slots=True)
class Mission:
    mission_id: str
    proposal_text: str
    status: MissionStatus
    provenance: Provenance


# ---------------------------------------------------------------------------
# ExperimentSpec — the load-bearing execution contract (§7.1)
# Pydantic: this is a validated boundary object, not an internal kernel record.
# ---------------------------------------------------------------------------


class DockerSpec(BaseModel):
    image: str
    python_version: str
    pinned_requirements: dict[str, str] = Field(default_factory=dict)  # exact versions, no 'latest'

    @field_validator("image")
    @classmethod
    def no_latest_tag(cls, v: str) -> str:
        if v.endswith(":latest") or ":" not in v:
            raise ValueError("image must be pinned to an explicit tag/digest, never 'latest'")
        return v


class DatasetRef(BaseModel):
    uri: str
    sha256: str


class MetricSpec(BaseModel):
    name: str
    expected_range: tuple[float, float] | None = None
    expected_range_span_id: str | None = None  # citation for expected_range, per §7.1
    direction: Literal["maximize", "minimize", "target"]

    @model_validator(mode="after")
    def range_requires_citation(self) -> "MetricSpec":
        if self.expected_range is not None and self.expected_range_span_id is None:
            raise ValueError("expected_range must cite a span (the paper reporting the baseline)")
        return self


class SmokeSpec(BaseModel):
    data_fraction: float = 0.01
    max_steps: int = 50
    gpu: str = "T4"

    @field_validator("data_fraction")
    @classmethod
    def valid_fraction(cls, value: float) -> float:
        if not 0 < value <= 1:
            raise ValueError("smoke data_fraction must be in (0, 1]")
        return value


class BaselineSpec(BaseModel):
    metric: str
    target: float
    tolerance: float = Field(gt=0)
    target_span_id: str


class ExperimentSpec(BaseModel):
    branch_id: str
    hypothesis: str  # the branch claim, verbatim
    base_repo: str | None = None  # for variation-mode runs
    image: DockerSpec
    dataset: DatasetRef
    entrypoint: str
    seeds: list[int]
    max_steps: int
    metrics: list[MetricSpec]
    success_criteria: str  # machine-checkable expression
    plausibility_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    budget_usd: float
    gpu: Literal["T4", "A10G", "A100", "local"]
    smoke: SmokeSpec
    baseline: BaselineSpec | None = None

    @field_validator("seeds")
    @classmethod
    def min_three_seeds(cls, v: list[int]) -> list[int]:
        if len(v) < 3:
            raise ValueError("Law 7 / §7.1: any claimed comparison needs ≥3 seeds")
        if len(set(v)) != len(v):
            raise ValueError("seeds must be distinct independent runs")
        return v

    @field_validator("budget_usd")
    @classmethod
    def positive_budget(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("budget_usd must be a positive, kernel-enforced hard cap")
        return v

    @field_validator("success_criteria")
    @classmethod
    def criteria_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Law 7: success_criteria must be pre-registered")
        return value

    @field_validator("max_steps")
    @classmethod
    def positive_steps(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_steps must be positive")
        return value

    @model_validator(mode="after")
    def variation_requires_baseline(self) -> "ExperimentSpec":
        if self.base_repo is not None and self.baseline is None:
            raise ValueError("variation-mode specs require a cited baseline reproduction target")
        for name, (lower, upper) in self.plausibility_bounds.items():
            if lower > upper:
                raise ValueError(f"plausibility bound {name!r} has lower > upper")
        return self


# ---------------------------------------------------------------------------
# RunResult — resolution output, written back through the evidence gate (§7.6)
# ---------------------------------------------------------------------------


class RunStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    IMPLAUSIBLE_RESULT = "IMPLAUSIBLE_RESULT"
    INFRA_FAILURE = "INFRA_FAILURE"


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    branch_id: str
    spec_hash: str  # hash of the ExperimentSpec executed — replay integrity
    status: RunStatus
    provenance: Provenance
    metric_values: dict[str, float] = field(default_factory=dict)
    artifact_span_ids: tuple[str, ...] = field(default_factory=tuple)
    cost_usd: float = 0.0
