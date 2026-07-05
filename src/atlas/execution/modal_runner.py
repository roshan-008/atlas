"""Modal runner protocol with usage polling and a hard kill-switch.

The adapter is dependency-injected so the kernel can be tested without cloud
credentials and without coupling Atlas to a particular Modal SDK release.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal, Protocol

from atlas.execution.runner import RawRun
from atlas.kernel.objects import ExperimentSpec


class ModalClient(Protocol):
    def launch(self, spec: ExperimentSpec, workspace: Path, tier: str) -> str: ...
    def status(self, remote_run_id: str) -> str: ...
    def usage_usd(self, remote_run_id: str) -> float: ...
    def terminate(self, remote_run_id: str) -> None: ...
    def fetch(self, remote_run_id: str) -> RawRun: ...


class ModalRunner:
    TERMINAL = frozenset({"SUCCEEDED", "FAILED", "CANCELLED"})

    def __init__(self, client: ModalClient, poll_seconds: float = 2.0):
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        self._client = client
        self._poll_seconds = poll_seconds

    def run(
        self,
        spec: ExperimentSpec,
        workspace: Path,
        *,
        tier: Literal["smoke", "baseline", "full"],
        budget_remaining_usd: float,
    ) -> RawRun:
        remote_id = self._client.launch(spec, workspace, tier)
        while self._client.status(remote_id) not in self.TERMINAL:
            usage = self._client.usage_usd(remote_id)
            if usage > budget_remaining_usd:
                self._client.terminate(remote_id)
                return RawRun(
                    run_id=remote_id,
                    cost_usd=usage,
                    exit_code=125,
                    infra_error="kernel budget kill-switch fired",
                )
            time.sleep(self._poll_seconds)
        result = self._client.fetch(remote_id)
        if result.cost_usd > budget_remaining_usd:
            self._client.terminate(remote_id)
            return RawRun(
                run_id=result.run_id,
                metric_series=result.metric_series,
                logs=result.logs,
                artifacts=result.artifacts,
                cost_usd=result.cost_usd,
                exit_code=125,
                infra_error="final reported usage exceeded budget",
            )
        return result
