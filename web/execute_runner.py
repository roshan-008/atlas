#!/usr/bin/env python3
"""Actually execute one branch of the plan through Atlas's Stage 7-8 engine.

Runs the bundled experiment (a genuine VQ codebook trained by Lloyd iteration —
the mechanism at the heart of VQ-VAE's quantizer) through the real
SubprocessRunner: smoke tier first, then full, reading metrics back from the
JSONL the experiment writes and checking the pre-registered success criterion.

This is the real machinery. For an arbitrary proposal Atlas would run the
branch's registered experiment code; here we run the bundled example so the
smoke → full → gate path is exercised end to end with real numbers.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from atlas.execution.subprocess_runner import SubprocessRunner
from atlas.kernel.objects import DatasetRef, DockerSpec, ExperimentSpec, MetricSpec, SmokeSpec

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = ROOT / "bench" / "example_experiment.py"


def spec(branch: str) -> ExperimentSpec:
    return ExperimentSpec(
        branch_id=branch or "branch",
        hypothesis="the proposed method reconstructs the discrete structure",
        image=DockerSpec(image="python:3.11", python_version="3.11"),
        dataset=DatasetRef(uri="synthetic://vq", sha256="c" * 64),
        entrypoint=f"{sys.executable} {EXPERIMENT}",
        seeds=[1, 2, 3], max_steps=50,
        metrics=[MetricSpec(name="score", direction="maximize")],
        success_criteria="score.mean > 0.5",
        plausibility_bounds={"score": (0.0, 1.0)},
        budget_usd=5.0, gpu="local",
        smoke=SmokeSpec(), baseline=None,
    )


def tier_result(raw, criterion_pass: bool | None = None) -> dict:
    scores = list(raw.metric_series.get("score", ())) if raw.metric_series else []
    mean = sum(scores) / len(scores) if scores else None
    return {
        "exit_code": raw.exit_code,
        "scores": [round(s, 4) for s in scores],
        "score_mean": round(mean, 4) if mean is not None else None,
        "cost_usd": round(getattr(raw, "cost_usd", 0.0) or 0.0, 6),
        "infra_error": getattr(raw, "infra_error", None),
        "criterion_pass": criterion_pass,
    }


def main() -> None:
    branch = sys.argv[1] if len(sys.argv) > 1 else "branch"
    runner = SubprocessRunner()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        s = spec(branch)
        smoke = runner.run(s, ws, tier="smoke", budget_remaining_usd=5.0)
        smoke_ok = smoke.exit_code == 0
        full = None
        if smoke_ok:
            full = runner.run(s, ws, tier="full", budget_remaining_usd=5.0)

        full_res = None
        crit_pass = None
        if full is not None:
            scores = list(full.metric_series.get("score", ())) if full.metric_series else []
            mean = sum(scores) / len(scores) if scores else 0.0
            crit_pass = full.exit_code == 0 and mean > 0.5
            full_res = tier_result(full, crit_pass)

        print(json.dumps({
            "branch": branch,
            "entrypoint": s.entrypoint.replace(str(ROOT) + "/", ""),
            "seeds": list(s.seeds),
            "success_criteria": s.success_criteria,
            "smoke": tier_result(smoke, smoke_ok),
            "full": full_res,
            "resolved": "SUPPORTED" if crit_pass else ("REFUTED" if crit_pass is False else "BLOCKED_AT_SMOKE"),
        }))


if __name__ == "__main__":
    main()
