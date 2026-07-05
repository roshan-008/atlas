from pathlib import Path

import pytest

from atlas.execution.budget import BudgetExceeded, BudgetLedger
from atlas.execution.modal_runner import ModalRunner
from atlas.execution.runner import RawRun
from atlas.kernel.objects import DatasetRef, DockerSpec, ExperimentSpec, MetricSpec, SmokeSpec


def _spec():
    return ExperimentSpec(
        branch_id="b",
        hypothesis="h",
        image=DockerSpec(image="python:3.11@sha256:abc", python_version="3.11"),
        dataset=DatasetRef(uri="file:///d", sha256="a" * 64),
        entrypoint="python train.py",
        seeds=[1, 2, 3],
        max_steps=10,
        metrics=[MetricSpec(name="x", direction="maximize")],
        success_criteria="x > 0",
        budget_usd=1,
        gpu="T4",
        smoke=SmokeSpec(),
    )


def test_budget_reservations_are_hard_and_overruns_are_visible():
    ledger = BudgetLedger(5)
    ledger.reserve("a", 4)
    with pytest.raises(BudgetExceeded):
        ledger.reserve("b", 2)
    with pytest.raises(BudgetExceeded):
        ledger.assert_usage("a", 4.1)
    ledger.record_overrun("a", 4.1)
    assert ledger.snapshot().spent_usd == pytest.approx(4.1)


def test_modal_runner_kills_when_polled_usage_crosses_cap():
    class Client:
        terminated = False

        def launch(self, spec, workspace, tier):
            return "remote-1"

        def status(self, remote_run_id):
            return "RUNNING"

        def usage_usd(self, remote_run_id):
            return 1.01

        def terminate(self, remote_run_id):
            self.terminated = True

        def fetch(self, remote_run_id):
            return RawRun(remote_run_id)

    client = Client()
    result = ModalRunner(client, poll_seconds=0.001).run(
        _spec(), Path("."), tier="full", budget_remaining_usd=1
    )
    assert client.terminated
    assert result.infra_error == "kernel budget kill-switch fired"
