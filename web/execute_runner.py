#!/usr/bin/env python3
"""Execute one plan branch through Atlas's real Stage 7-8 engine.

Each branch maps to a genuinely different experiment (see branch_experiment.py)
run through the real SubprocessRunner at smoke then full tier. Metrics are read
back from the run's JSONL and reduced into a branch-specific verdict. This is
the real machinery; only the experiment code behind a branch is swapped.
"""
from __future__ import annotations

import json
import statistics
import sys
import tempfile
from pathlib import Path

from atlas.execution.subprocess_runner import SubprocessRunner
from atlas.kernel.objects import DatasetRef, DockerSpec, ExperimentSpec, MetricSpec, SmokeSpec

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = Path(__file__).resolve().parent / "branch_experiment.py"


def variant_of(branch: str) -> str:
    b = branch.lower()
    if "ablat" in b:
        return "ablation"
    if "scal" in b:
        return "scaling"
    if "robust" in b:
        return "robustness"
    return "main"


CRITERIA = {
    "ablation": "contribution.mean > 0.05",
    "scaling": "score increases with codebook size",
    "robustness": "score.std < 0.05",
    "main": "score.mean > 0.5",
}
PRIMARY = {"ablation": "contribution", "scaling": "score", "robustness": "score", "main": "score"}


def make_spec(branch: str, variant: str) -> ExperimentSpec:
    return ExperimentSpec(
        branch_id=branch or "branch",
        hypothesis="the proposed method reconstructs the discrete structure",
        image=DockerSpec(image="python:3.11", python_version="3.11"),
        dataset=DatasetRef(uri="synthetic://vq", sha256="c" * 64),
        entrypoint=f"{sys.executable} {EXPERIMENT} {variant}",
        seeds=[1, 2, 3], max_steps=50,
        metrics=[MetricSpec(name=PRIMARY[variant], direction="maximize")],
        success_criteria="score.mean > 0.5",  # engine-level guard; branch verdict computed below
        plausibility_bounds={PRIMARY[variant]: (0.0, 1.0)},
        budget_usd=5.0, gpu="local",
        smoke=SmokeSpec(), baseline=None,
    )


def reduce_branch(variant: str, ms: dict) -> dict:
    """Turn the raw metric series into headline numbers, an optional series, and a pass."""
    def col(name):
        return [round(v, 4) for v in ms.get(name, ())]

    if variant == "ablation":
        full, abl, contr = col("full"), col("ablated"), col("contribution")
        fm = statistics.mean(full) if full else 0.0
        am = statistics.mean(abl) if abl else 0.0
        cm = statistics.mean(contr) if contr else 0.0
        return {
            "headline": [
                {"label": "full method", "value": round(fm, 4)},
                {"label": "component ablated", "value": round(am, 4)},
                {"label": "Δ contribution", "value": round(cm, 4)},
            ],
            "series": None,
            "pass": cm > 0.05,
        }
    if variant == "scaling":
        scores = col("score")
        sizes = [int(v) for v in ms.get("codebook_size", ())]
        pts = [{"x": f"K={s}", "y": y} for s, y in zip(sizes, scores)]
        up = len(scores) >= 2 and scores[-1] > scores[0]
        return {
            "headline": [
                {"label": f"K={sizes[0]}" if sizes else "min", "value": scores[0] if scores else None},
                {"label": f"K={sizes[-1]}" if sizes else "max", "value": scores[-1] if scores else None},
            ],
            "series": {"label": "codebook size → reconstruction score", "points": pts},
            "pass": up,
        }
    if variant == "robustness":
        scores = col("score")
        mean = round(statistics.mean(scores), 4) if scores else 0.0
        sd = round(statistics.pstdev(scores), 4) if len(scores) > 1 else 0.0
        return {
            "headline": [
                {"label": "mean score", "value": mean},
                {"label": "std (8 seeds)", "value": sd},
            ],
            "series": {"label": "per-seed score", "points": [{"x": f"s{i+1}", "y": y} for i, y in enumerate(scores)]},
            "pass": sd < 0.05,
        }
    scores = col("score")
    mean = round(statistics.mean(scores), 4) if scores else 0.0
    return {"headline": [{"label": "score.mean", "value": mean}], "series": None, "pass": mean > 0.5}


def main() -> None:
    branch = sys.argv[1] if len(sys.argv) > 1 else "branch"
    variant = variant_of(branch)
    spec = make_spec(branch, variant)
    runner = SubprocessRunner()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        smoke = runner.run(spec, ws, tier="smoke", budget_remaining_usd=5.0)
        full = runner.run(spec, ws, tier="full", budget_remaining_usd=5.0) if smoke.exit_code == 0 else None

        if full is None:
            resolved, red = "BLOCKED_AT_SMOKE", {"headline": [], "series": None, "pass": None}
        else:
            red = reduce_branch(variant, full.metric_series or {})
            resolved = "SUPPORTED" if red["pass"] else "REFUTED"

        print(json.dumps({
            "branch": branch, "variant": variant,
            "entrypoint": spec.entrypoint.replace(str(ROOT) + "/", ""),
            "success_criteria": CRITERIA[variant],
            "smoke_exit": smoke.exit_code,
            "full_exit": full.exit_code if full else None,
            "resolved": resolved,
            "headline": red["headline"],
            "series": red["series"],
        }))


if __name__ == "__main__":
    main()
