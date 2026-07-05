"""Stages 7–8: smoke, baseline, full run, evidence write-back, resolution."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import uuid

from atlas.agents.statistician import resolve, summarize_metrics
from atlas.execution.budget import BudgetLedger
from atlas.execution.runner import RawRun, Runner
from atlas.execution.smoke import check_smoke
from atlas.execution.writeback import writeback_run
from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import (
    Branch,
    BranchStatus,
    ExperimentSpec,
    Mission,
    MissionStatus,
    RunResult,
    RunStatus,
    SourceSpan,
)
from atlas.kernel.state_machine import current_status, transition
from atlas.kernel.store import Store


class ExecutionWorkflowError(Exception):
    pass


def _validated_specs(store: Store) -> dict[str, ExperimentSpec]:
    return {
        item.branch_id: item
        for item in store.list(ExperimentSpec)
        if isinstance(item, ExperimentSpec)
    }


def _verify_spec_evidence(
    mission_id: str, spec: ExperimentSpec, store: Store, fact_store: FactStore
) -> None:
    required = {
        metric.expected_range_span_id
        for metric in spec.metrics
        if metric.expected_range_span_id is not None
    }
    if spec.baseline is not None:
        required.add(spec.baseline.target_span_id)
    traced = fact_store.traced_span_ids(mission_id)
    for span_id in required:
        if not isinstance(store.get(span_id), SourceSpan):
            raise ExecutionWorkflowError(f"spec cites missing span {span_id!r}")
        if span_id not in traced:
            raise ExecutionWorkflowError(f"spec cites untraced span {span_id!r}")


def _infra_raw(raw: RawRun | None, message: str) -> RawRun:
    if raw is None:
        return RawRun(
            run_id=f"run_failure_{uuid.uuid4().hex[:12]}",
            logs=message,
            artifacts={"failure": message},
            exit_code=1,
            infra_error=message,
        )
    artifacts = dict(raw.artifacts)
    artifacts["failure"] = message
    return replace(raw, logs=(raw.logs + "\n" + message).strip(), artifacts=artifacts)


def _terminal_branch_status(status: RunStatus) -> BranchStatus:
    return {
        RunStatus.SUPPORTED: BranchStatus.SUPPORTED,
        RunStatus.CONTRADICTED: BranchStatus.CONTRADICTED,
        RunStatus.IMPLAUSIBLE_RESULT: BranchStatus.IMPLAUSIBLE,
        RunStatus.INFRA_FAILURE: BranchStatus.INFRA_FAILURE,
    }[status]


def execute_mission(
    mission_id: str,
    store: Store,
    fact_store: FactStore,
    events: EventStore,
    runner: Runner,
    workspace: Path,
    *,
    mission_budget_usd: float,
) -> list[RunResult]:
    mission = store.get(mission_id)
    if not isinstance(mission, Mission):
        raise ExecutionWorkflowError(f"unknown mission {mission_id!r}")
    mission_status = current_status(
        mission_id, mission_id, MissionStatus.INTAKE, events
    )
    if mission_status is not MissionStatus.APPROVED:
        raise ExecutionWorkflowError(
            f"mission must be APPROVED before execution; current={mission_status.value}"
        )
    branches = [
        item
        for item in store.list(Branch)
        if isinstance(item, Branch)
        and item.mission_id == mission_id
        and current_status(item.branch_id, mission_id, BranchStatus.DRAFT, events)
        is BranchStatus.APPROVED
    ]
    specs = _validated_specs(store)
    missing = [branch.branch_id for branch in branches if branch.branch_id not in specs]
    if missing:
        raise ExecutionWorkflowError(
            "approved branches missing ExperimentSpec: " + ", ".join(sorted(missing))
        )
    if not branches:
        raise ExecutionWorkflowError("mission has no approved branches")

    ledger = BudgetLedger(mission_budget_usd)
    transition(
        mission_id,
        mission_id,
        MissionStatus.APPROVED,
        MissionStatus.EXECUTING,
        events,
        reason=f"execution started with hard cap ${mission_budget_usd:.4f}",
    )
    results: list[RunResult] = []
    workspace = workspace.resolve()

    for branch in branches:
        spec = specs[branch.branch_id]
        if spec.hypothesis != branch.hypothesis:
            raise ExecutionWorkflowError(
                f"spec hypothesis for {branch.branch_id} differs from approved branch"
            )
        _verify_spec_evidence(mission_id, spec, store, fact_store)
        transition(
            branch.branch_id,
            mission_id,
            BranchStatus.APPROVED,
            BranchStatus.RUNNING,
            events,
            reason="approved ExperimentSpec launched",
        )
        reservation = f"budget:{branch.branch_id}"
        raw: RawRun | None = None
        spent = 0.0
        ledger.reserve(reservation, spec.budget_usd)
        final_status = RunStatus.INFRA_FAILURE
        summary: dict[str, float] = {}
        try:
            raw = runner.run(
                spec,
                workspace / branch.branch_id,
                tier="smoke",
                budget_remaining_usd=spec.budget_usd - spent,
            )
            spent += raw.cost_usd
            ledger.assert_usage(reservation, spent)
            smoke = check_smoke(spec, raw)
            events.append(
                mission_id,
                "SmokeCompleted",
                {
                    "branch_id": branch.branch_id,
                    "run_id": raw.run_id,
                    "passed": smoke.passed,
                    "reasons": list(smoke.reasons),
                    "projected_cost_usd": smoke.projected_cost_usd,
                },
            )
            if not smoke.passed:
                message = "smoke gate blocked full run: " + "; ".join(smoke.reasons)
                raw = _infra_raw(raw, message)
                final_status = RunStatus.INFRA_FAILURE
            else:
                baseline_values: dict[str, float] = {}
                baseline_reproduced = True
                if spec.baseline is not None:
                    baseline_raw = runner.run(
                        spec,
                        workspace / branch.branch_id,
                        tier="baseline",
                        budget_remaining_usd=spec.budget_usd - spent,
                    )
                    spent += baseline_raw.cost_usd
                    ledger.assert_usage(reservation, spent)
                    baseline_summary = summarize_metrics(baseline_raw)
                    observed = baseline_summary.get(spec.baseline.metric)
                    reproduced = observed is not None and abs(
                        observed - spec.baseline.target
                    ) <= spec.baseline.tolerance
                    events.append(
                        mission_id,
                        "BaselineReproductionChecked",
                        {
                            "branch_id": branch.branch_id,
                            "run_id": baseline_raw.run_id,
                            "metric": spec.baseline.metric,
                            "target": spec.baseline.target,
                            "observed": observed,
                            "tolerance": spec.baseline.tolerance,
                            "reproduced": reproduced,
                        },
                    )
                    if not reproduced:
                        baseline_reproduced = False
                        raw = _infra_raw(
                            baseline_raw,
                            "baseline reproduction failed; novel run was not launched",
                        )
                        final_status = RunStatus.INFRA_FAILURE
                    else:
                        baseline_values[spec.baseline.metric] = float(observed)
                if baseline_reproduced:
                    raw = runner.run(
                        spec,
                        workspace / branch.branch_id,
                        tier="full",
                        budget_remaining_usd=spec.budget_usd - spent,
                    )
                    spent += raw.cost_usd
                    ledger.assert_usage(reservation, spent)
                    final_status, summary = resolve(spec, raw, baseline_values)
            ledger.commit(reservation, spent)
        except Exception as exc:
            # The broad catch is intentional at the execution boundary: an
            # infrastructure failure must become visible state, never abort the
            # remaining approved branches or masquerade as a scientific result.
            if spent > 0:
                ledger.record_overrun(reservation, spent)
            else:
                ledger.release(reservation)
            raw = _infra_raw(raw, f"{type(exc).__name__}: {exc}")
            final_status = RunStatus.INFRA_FAILURE
            summary = {}

        assert raw is not None
        raw = replace(raw, cost_usd=spent)
        result = writeback_run(
            mission_id, spec, raw, final_status, summary, store, fact_store
        )
        results.append(result)
        terminal = _terminal_branch_status(final_status)
        transition(
            branch.branch_id,
            mission_id,
            BranchStatus.RUNNING,
            terminal,
            events,
            reason=f"run {result.run_id} resolved as {final_status.value}",
            run_result_ids=(result.run_id,),
        )

    transition(
        mission_id,
        mission_id,
        MissionStatus.EXECUTING,
        MissionStatus.RESOLVED,
        events,
        reason=f"{len(results)} approved branch(es) resolved; "
        f"spent ${ledger.snapshot().spent_usd:.4f}",
    )
    return results
