from pathlib import Path

import pytest

from atlas.execution.engine import execute_mission
from atlas.execution.runner import RawRun
from atlas.execution.spec import CriteriaError, evaluate_criteria
from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import (
    Branch,
    BranchStatus,
    BaselineSpec,
    DatasetRef,
    DockerSpec,
    ExperimentSpec,
    MetricSpec,
    Mission,
    MissionStatus,
    RunStatus,
    SmokeSpec,
    SourceSpan,
    Location,
)
from atlas.kernel.provenance import make_provenance
from atlas.kernel.state_machine import current_status, transition
from atlas.kernel.store import Store


class FakeRunner:
    def __init__(self, smoke: RawRun, full: RawRun):
        self.smoke = smoke
        self.full = full
        self.tiers = []

    def run(self, spec, workspace, *, tier, budget_remaining_usd):
        self.tiers.append(tier)
        return self.smoke if tier == "smoke" else self.full


def _approved(tmp_path, *, variation=False):
    store = Store(tmp_path / "atlas.db")
    events = EventStore(tmp_path / "events.jsonl")
    fact = FactStore(store, events)
    mission = Mission("m-run", "proposal", MissionStatus.INTAKE, make_provenance("system"))
    branch = Branch("b-run", mission.mission_id, "score improves", BranchStatus.DRAFT,
                    make_provenance("system"))
    store.put_many([mission, branch])
    states = [MissionStatus.INTAKE, MissionStatus.SEARCHED, MissionStatus.REVIEWED,
              MissionStatus.REPORTED, MissionStatus.TREE_BUILT, MissionStatus.APPROVED]
    for before, after in zip(states, states[1:]):
        transition(mission.mission_id, mission.mission_id, before, after, events, "test")
    transition(branch.branch_id, mission.mission_id, BranchStatus.DRAFT,
               BranchStatus.PLANNED, events, "test")
    transition(branch.branch_id, mission.mission_id, BranchStatus.PLANNED,
               BranchStatus.APPROVED, events, "human")
    baseline = None
    if variation:
        span = SourceSpan.create(
            "paper:baseline", "paper", Location(), "Baseline score is 0.4.", "paper"
        )
        store.put(span)
        fact.record_span_traced(mission.mission_id, span.span_id)
        baseline = BaselineSpec(
            metric="score", target=0.4, tolerance=0.01, target_span_id=span.span_id
        )
    spec = ExperimentSpec(
        branch_id=branch.branch_id,
        hypothesis=branch.hypothesis,
        image=DockerSpec(image="python:3.11@sha256:abc", python_version="3.11"),
        dataset=DatasetRef(uri="file:///dataset", sha256="a" * 64),
        entrypoint="python train.py",
        seeds=[1, 2, 3],
        max_steps=100,
        metrics=[MetricSpec(name="score", direction="maximize")],
        success_criteria="score.mean > baseline.score" if variation else "score.mean > 0.5",
        plausibility_bounds={"score": (0, 1)},
        budget_usd=5,
        gpu="local",
        smoke=SmokeSpec(),
        base_repo="https://example.invalid/repo" if variation else None,
        baseline=baseline,
    )
    store.put(spec)
    (tmp_path / branch.branch_id).mkdir()
    return store, events, fact, mission, branch


def test_successful_execution_smoke_then_full_and_writeback(tmp_path):
    store, events, fact, mission, branch = _approved(tmp_path)
    runner = FakeRunner(
        RawRun("smoke-1", {"score": (0.6,)}, logs="smoke ok", cost_usd=0.01),
        RawRun("full-1", {"score": (0.7, 0.9)}, logs="full ok", cost_usd=0.2),
    )
    results = execute_mission(mission.mission_id, store, fact, events, runner,
                              Path(tmp_path), mission_budget_usd=10)
    assert runner.tiers == ["smoke", "full"]
    assert results[0].status is RunStatus.SUPPORTED
    assert results[0].cost_usd == pytest.approx(0.21)
    assert results[0].artifact_span_ids
    assert current_status(branch.branch_id, mission.mission_id, BranchStatus.DRAFT,
                          events) is BranchStatus.SUPPORTED
    assert current_status(mission.mission_id, mission.mission_id, MissionStatus.INTAKE,
                          events) is MissionStatus.RESOLVED
    store.close()


def test_smoke_failure_blocks_full_run(tmp_path):
    store, events, fact, mission, branch = _approved(tmp_path)
    runner = FakeRunner(
        RawRun("smoke-bad", {}, logs="missing metrics", cost_usd=0.01),
        RawRun("must-not-run", {"score": (1.0,)}, cost_usd=1),
    )
    results = execute_mission(mission.mission_id, store, fact, events, runner,
                              Path(tmp_path), mission_budget_usd=10)
    assert runner.tiers == ["smoke"]
    assert results[0].status is RunStatus.INFRA_FAILURE
    assert current_status(branch.branch_id, mission.mission_id, BranchStatus.DRAFT,
                          events) is BranchStatus.INFRA_FAILURE
    store.close()


def test_variation_reproduces_baseline_before_full_run(tmp_path):
    store, events, fact, mission, branch = _approved(tmp_path, variation=True)

    class TierRunner:
        tiers = []

        def run(self, spec, workspace, *, tier, budget_remaining_usd):
            self.tiers.append(tier)
            values = {
                "smoke": (0.5,),
                "baseline": (0.4,),
                "full": (0.7, 0.8),
            }
            return RawRun(f"run-{tier}", {"score": values[tier]}, logs=tier, cost_usd=0.01)

    runner = TierRunner()
    results = execute_mission(mission.mission_id, store, fact, events, runner,
                              Path(tmp_path), mission_budget_usd=10)
    assert runner.tiers == ["smoke", "baseline", "full"]
    assert results[0].status is RunStatus.SUPPORTED
    baseline_events = events.read_by_type(mission.mission_id, "BaselineReproductionChecked")
    assert baseline_events[0].payload["reproduced"] is True
    store.close()


def test_criteria_parser_rejects_calls_and_unknown_names():
    assert evaluate_criteria("score.mean > 0.5 and p < 0.05",
                             {"score.mean": 0.7, "p": 0.01})
    with pytest.raises(CriteriaError):
        evaluate_criteria("__import__('os').system('x')", {})
    with pytest.raises(CriteriaError, match="unknown metric"):
        evaluate_criteria("missing > 1", {})
