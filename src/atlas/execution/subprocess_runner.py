"""Docker-free local runner: same isolation *contract* as DockerLocalRunner,
run as a plain subprocess.

DockerLocalRunner is the production path (network-off, read-only root, dropped
caps). But CI, dev machines, and quick end-to-end runs often have no Docker
daemon, and the execution *engine* (smoke -> full gating, budget ledger,
success-criteria evaluation, evidence write-back) is identical regardless of the
sandbox. This runner executes `spec.entrypoint` directly with the same
ATLAS_* environment contract, so the whole Stage 7-8 path is exercisable without
Docker. It provides no OS-level isolation and must not run untrusted specs.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from typing import Literal

from atlas.execution.local_runner import GPU_RATE_USD_PER_SECOND, _read_metrics
from atlas.execution.runner import RawRun
from atlas.kernel.objects import ExperimentSpec


class SubprocessRunner:
    """Run an ExperimentSpec as a local subprocess (no container)."""

    def run(
        self,
        spec: ExperimentSpec,
        workspace: Path,
        *,
        tier: Literal["smoke", "baseline", "full"],
        budget_remaining_usd: float,
    ) -> RawRun:
        run_id = f"run_{uuid.uuid4().hex[:16]}"
        workspace = Path(workspace).resolve()
        state_dir = workspace / ".atlas"
        state_dir.mkdir(parents=True, exist_ok=True)
        metrics_host = state_dir / f"{run_id}.metrics.jsonl"
        steps = spec.smoke.max_steps if tier == "smoke" else spec.max_steps
        fraction = spec.smoke.data_fraction if tier == "smoke" else 1.0
        env = {
            "PATH": os.environ.get("PATH", ""),
            "ATLAS_METRICS_PATH": str(metrics_host),
            "ATLAS_RUN_TIER": tier,
            "ATLAS_MAX_STEPS": str(steps),
            "ATLAS_DATA_FRACTION": str(fraction),
            "ATLAS_SEEDS": ",".join(map(str, spec.seeds)),
        }
        rate = GPU_RATE_USD_PER_SECOND[spec.gpu]
        timeout = None if rate == 0 else max(1.0, budget_remaining_usd / rate)
        started = time.monotonic()
        try:
            proc = subprocess.run(
                shlex.split(spec.entrypoint),
                cwd=workspace,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            exit_code = proc.returncode
            logs = proc.stdout
            infra_error = None if exit_code == 0 else f"process exited {exit_code}"
        except subprocess.TimeoutExpired as exc:
            exit_code = 124
            logs = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            infra_error = "budget-derived wall-clock timeout"
        elapsed = time.monotonic() - started
        cost = min(budget_remaining_usd, elapsed * rate)
        try:
            metrics = _read_metrics(metrics_host)
        except ValueError as exc:
            return RawRun(run_id, logs=logs, cost_usd=cost, exit_code=65, infra_error=str(exc))
        return RawRun(
            run_id, metric_series=metrics, logs=logs, cost_usd=cost,
            exit_code=exit_code, infra_error=infra_error,
        )
