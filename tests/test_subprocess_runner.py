"""The Docker-free SubprocessRunner honours the same ATLAS_* contract as the
Docker runner and returns real metrics read from the run's JSONL — so Stage 7-8
is exercisable end-to-end without a Docker daemon."""

import sys
from pathlib import Path

from atlas.execution.subprocess_runner import SubprocessRunner
from atlas.kernel.objects import (
    DatasetRef,
    DockerSpec,
    ExperimentSpec,
    MetricSpec,
    SmokeSpec,
)

_EXPERIMENT = '''
import json, os
p = os.environ["ATLAS_METRICS_PATH"]
steps = int(os.environ["ATLAS_MAX_STEPS"])
os.makedirs(os.path.dirname(p), exist_ok=True)
with open(p, "w") as fh:
    fh.write(json.dumps({"step": 0, "metrics": {"score": 0.1 * steps}}) + "\\n")
print("ran", steps)
'''


def _spec(entrypoint: str) -> ExperimentSpec:
    return ExperimentSpec(
        branch_id="branch_x", hypothesis="h",
        image=DockerSpec(image="python:3.11", python_version="3.11"),
        dataset=DatasetRef(uri="synthetic://x", sha256="b" * 64),
        entrypoint=entrypoint, seeds=[1, 2, 3], max_steps=50,
        metrics=[MetricSpec(name="score", direction="maximize")],
        success_criteria="score.mean > 0.5",
        plausibility_bounds={"score": (0.0, 1.0)}, budget_usd=5.0, gpu="local",
        smoke=SmokeSpec(), baseline=None,
    )


def test_subprocess_runner_reads_real_metrics(tmp_path):
    script = tmp_path / "exp.py"
    script.write_text(_EXPERIMENT)
    ws = tmp_path / "ws"
    ws.mkdir()
    runner = SubprocessRunner()

    smoke = runner.run(_spec(f"{sys.executable} {script}"), ws,
                       tier="smoke", budget_remaining_usd=5.0)
    full = runner.run(_spec(f"{sys.executable} {script}"), ws,
                      tier="full", budget_remaining_usd=5.0)

    assert smoke.exit_code == 0 and full.exit_code == 0
    # full uses spec.max_steps=50 -> score 0.1*50 = 5.0, read back from real JSONL
    assert full.metric_series["score"] == (5.0,)
    assert smoke.metric_series["score"]  # smoke also produced a real metric


def test_subprocess_runner_reports_nonzero_exit(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    raw = SubprocessRunner().run(
        _spec(f"{sys.executable} -c 'import sys; sys.exit(3)'"), ws,
        tier="full", budget_remaining_usd=5.0,
    )
    assert raw.exit_code == 3
    assert raw.infra_error and "3" in raw.infra_error
