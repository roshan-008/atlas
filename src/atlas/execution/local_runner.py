"""Docker-local runner with the same isolation contract as remote execution."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Literal

from atlas.execution.runner import RawRun
from atlas.kernel.objects import ExperimentSpec


GPU_RATE_USD_PER_SECOND = {
    "local": 0.0,
    "T4": 0.0002,
    "A10G": 0.0005,
    "A100": 0.0012,
}


def _read_metrics(path: Path) -> dict[str, tuple[float, ...]]:
    values: dict[str, list[float]] = {}
    if not path.exists():
        return {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid metrics JSONL line {line_number}: {exc.msg}") from exc
        metrics = record.get("metrics", record)
        if not isinstance(metrics, dict):
            raise ValueError(f"metrics line {line_number} must be an object")
        for name, value in metrics.items():
            if name in {"step", "timestamp"}:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.setdefault(name, []).append(float(value))
    return {name: tuple(series) for name, series in values.items()}


class DockerLocalRunner:
    """Run an ExperimentSpec inside a locked-down local Docker container.

    There is no shell interpolation: ``entrypoint`` is tokenized with shlex and
    passed as argv. The container has no network, no capabilities, a read-only
    root, and only the declared workspace mounted writable.
    """

    def run(
        self,
        spec: ExperimentSpec,
        workspace: Path,
        *,
        tier: Literal["smoke", "baseline", "full"],
        budget_remaining_usd: float,
    ) -> RawRun:
        run_id = f"run_{uuid.uuid4().hex[:16]}"
        workspace = workspace.resolve()
        if not workspace.is_dir():
            return RawRun(run_id, exit_code=127, infra_error="workspace does not exist")
        docker = shutil.which("docker")
        if docker is None:
            return RawRun(run_id, exit_code=127, infra_error="docker executable not found")
        state_dir = workspace / ".atlas"
        state_dir.mkdir(exist_ok=True)
        metrics_host = state_dir / f"{run_id}.metrics.jsonl"
        metrics_container = f"/workspace/.atlas/{metrics_host.name}"
        steps = spec.smoke.max_steps if tier == "smoke" else spec.max_steps
        fraction = spec.smoke.data_fraction if tier == "smoke" else 1.0
        argv = [
            docker,
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=256m",
            "--mount",
            f"type=bind,src={workspace},dst=/workspace",
            "--workdir",
            "/workspace",
            "--env",
            f"ATLAS_METRICS_PATH={metrics_container}",
            "--env",
            f"ATLAS_RUN_TIER={tier}",
            "--env",
            f"ATLAS_MAX_STEPS={steps}",
            "--env",
            f"ATLAS_DATA_FRACTION={fraction}",
            "--env",
            f"ATLAS_SEEDS={','.join(map(str, spec.seeds))}",
            spec.image.image,
            *shlex.split(spec.entrypoint),
        ]
        rate = GPU_RATE_USD_PER_SECOND[spec.gpu]
        timeout = None if rate == 0 else max(1.0, budget_remaining_usd / rate)
        started = time.monotonic()
        try:
            process = subprocess.run(
                argv,
                cwd=workspace,
                env={"PATH": os.environ.get("PATH", "")},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            exit_code = process.returncode
            logs = process.stdout
            infra_error = None if exit_code == 0 else f"container exited {exit_code}"
        except subprocess.TimeoutExpired as exc:
            exit_code = 124
            logs = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            infra_error = "budget-derived wall-clock timeout"
        elapsed = time.monotonic() - started
        cost = min(budget_remaining_usd, elapsed * rate)
        try:
            metrics = _read_metrics(metrics_host)
        except ValueError as exc:
            return RawRun(
                run_id,
                logs=logs,
                cost_usd=cost,
                exit_code=65,
                infra_error=str(exc),
            )
        return RawRun(
            run_id,
            metric_series=metrics,
            logs=logs,
            cost_usd=cost,
            exit_code=exit_code,
            infra_error=infra_error,
        )
