#!/usr/bin/env python3
"""Execute one plan branch through Atlas's real Stage 7-8 engine.

Each branch maps to a genuinely different experiment (see branch_experiment.py)
run through the real SubprocessRunner at smoke then full tier. Metrics are read
back from the run's JSONL and reduced into a branch-specific verdict. This is
the real machinery; only the experiment code behind a branch is swapped.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from atlas.execution.subprocess_runner import SubprocessRunner
from atlas.kernel.objects import DatasetRef, DockerSpec, ExperimentSpec, MetricSpec, SmokeSpec
from atlas.project import ProjectExperiment, ResearchMemoryItem, ResearchProject
from atlas.experiments.registry import ExperimentRegistry, ExperimentRow, MetricRow

from task_family import classify, meta
from llm_tools import LLMUnavailable, complete_code, safety_scan, save_generated

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = Path(__file__).resolve().parent / "branch_experiment.py"
PROJECT_ROOT = Path(tempfile.gettempdir()) / "atlas_console_projects"
GEN_DIR = PROJECT_ROOT / "generated"
BUDGET_CAP = 1.00
# modeled per-execution compute cost (local runs bill ~$0; these figures make the
# hard-cap ledger mechanism visible and scale with each branch's real work).
VARIANT_COST = {"ablation": 0.04, "scaling": 0.06, "robustness": 0.05, "main": 0.03,
                "generated": 0.08}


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
    "scaling": "score increases with capacity",
    "robustness": "score.std < 0.05",
    "main": "score.mean > 0.5",
    "generated": "score.mean > 0.5",
}
PRIMARY = {"ablation": "contribution", "scaling": "score", "robustness": "score",
           "main": "score", "generated": "score"}


def stable_id(prefix: str, text: str, *, width: int = 12) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:width]
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:28] or "branch"
    return f"{prefix}_{slug}_{digest}"


def git_commit() -> str | None:
    head = ROOT / ".git" / "HEAD"
    try:
        value = head.read_text(encoding="utf-8").strip()
        if value.startswith("ref:"):
            ref = ROOT / ".git" / value.split(" ", 1)[1]
            return ref.read_text(encoding="utf-8").strip()[:12]
        return value[:12]
    except OSError:
        return None


def load_budget_spent(registry: ExperimentRegistry) -> float:
    return round(sum(row.value for row in registry.metrics() if row.name == "cost.modeled_usd"), 6)


def project_for(branch: str, variant: str, status: str, experiment_id: str, metric_ids: tuple[str, ...]) -> ResearchProject:
    memory_kind = "successful_experiment" if status == "SUPPORTED" else "failed_experiment"
    if status.startswith("BLOCKED"):
        memory_kind = "decision"
    return ResearchProject(
        project_id=stable_id("console_project", branch),
        idea=f"Execute Atlas console branch: {branch}",
        stage="EVALUATION" if status in {"SUPPORTED", "REFUTED"} else "EXECUTION",
        experiments=(
            ProjectExperiment(
                experiment_id=experiment_id,
                title=f"{variant} branch execution",
                status=status,
                metric_ids=metric_ids,
                artifact_ids=("experiment_registry",),
            ),
        ),
        artifacts=("experiment_registry",),
        memory=(
            ResearchMemoryItem(
                item_id=stable_id("mem", branch + status, width=8),
                kind=memory_kind,
                text=f"{branch} resolved as {status} under the console budget ledger.",
                linked_ids=(experiment_id,),
            ),
        ),
    )


def log_registry(
    registry: ExperimentRegistry,
    *,
    experiment_id: str,
    branch: str,
    variant: str,
    spec: ExperimentSpec,
    status: str,
    full_metric_series: dict[str, tuple[float, ...]],
    modeled_cost: float,
    runner_cost: float,
    spent_before: float,
) -> tuple[str, ...]:
    registry.register_experiment(
        ExperimentRow(
            experiment_id=experiment_id,
            hypothesis_id=stable_id("hyp", branch),
            dataset_hash=spec.dataset.sha256,
            model_hash=hashlib.sha256(spec.entrypoint.encode("utf-8")).hexdigest()[:16],
            commit=git_commit(),
            config_hash=hashlib.sha256(json.dumps({
                "branch": branch,
                "variant": variant,
                "criteria": CRITERIA[variant],
                "seeds": spec.seeds,
                "max_steps": spec.max_steps,
            }, sort_keys=True).encode("utf-8")).hexdigest()[:16],
            hardware=spec.gpu,
            seed=None,
            status=status,
        )
    )

    metric_ids: list[str] = []
    for name, values in sorted(full_metric_series.items()):
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
        for step, value in enumerate(values):
            metric_name = f"{variant}.{safe}"
            registry.log_metric(MetricRow(experiment_id, metric_name, float(value), step=step, split="full"))
            metric_ids.append(metric_name)

    budget_rows = {
        "cost.modeled_usd": modeled_cost,
        "cost.runner_usd": runner_cost,
        "budget.spent_before_usd": spent_before,
        "budget.spent_after_usd": spent_before + modeled_cost,
        "budget.cap_usd": BUDGET_CAP,
    }
    for name, value in budget_rows.items():
        registry.log_metric(MetricRow(experiment_id, name, round(float(value), 6), split="ledger"))
        metric_ids.append(name)
    return tuple(dict.fromkeys(metric_ids))


def make_spec(branch: str, variant: str, family: str, entrypoint: str | None = None) -> ExperimentSpec:
    return ExperimentSpec(
        branch_id=branch or "branch",
        hypothesis=f"the {meta(family)['label'].lower()} method holds up under this branch",
        image=DockerSpec(image="python:3.11", python_version="3.11"),
        dataset=DatasetRef(uri=f"synthetic://{family}", sha256="c" * 64),
        entrypoint=entrypoint or f"{sys.executable} {EXPERIMENT} {variant} {family}",
        seeds=[1, 2, 3], max_steps=50,
        metrics=[MetricSpec(name=PRIMARY[variant], direction="maximize")],
        success_criteria="score.mean > 0.5",  # engine-level guard; branch verdict computed below
        plausibility_bounds={PRIMARY[variant]: (0.0, 1.0)},
        budget_usd=5.0, gpu="local",
        smoke=SmokeSpec(), baseline=None,
    )


def generated_code(branch: str, variant: str, family: str) -> str:
    """Return the deterministic experiment code Atlas is about to execute.

    This console does not ask an LLM to invent code at click time. It classifies
    the research statement into a task family, compiles the branch choice into
    the matching real computation below, then runs it through the same
    smoke/full execution gate used by Stage 7-8. Showing the code before
    execution keeps the boundary visible to the user.
    """

    source = EXPERIMENT.read_text(encoding="utf-8")
    return "\n".join(
        [
            "# Atlas experiment execution spec",
            f"# Task family: {family} — {meta(family)['label']}",
            f"# Branch selected: {branch}  (variant: {variant})",
            f"# Success criterion: {CRITERIA[variant]}",
            "#",
            "# The runner invokes this file as:",
            f"#   python web/branch_experiment.py {variant} {family}",
            "# It runs the score() function of the selected family; the branch",
            "# above decides which real manipulation of that computation runs.",
            "# Metrics are written to ATLAS_METRICS_PATH and then checked by Atlas.",
            "",
            source,
        ]
    )


def preview_payload(branch: str, idea: str) -> dict:
    variant = variant_of(branch)
    family = classify(idea)
    spec = make_spec(branch, variant, family)
    return {
        "branch": branch,
        "variant": variant,
        "family": family,
        "family_label": meta(family)["label"],
        "entrypoint": spec.entrypoint.replace(str(ROOT) + "/", ""),
        "success_criteria": CRITERIA[variant],
        "estimated_cost_usd": VARIANT_COST[variant],
        "budget_cap_usd": BUDGET_CAP,
        "code": generated_code(branch, variant, family),
        "notes": [
            f"Classified as the '{family}' family from your statement — this runs its real computation, not a fixed template.",
            "Execution runs smoke first, then full only if smoke exits cleanly.",
            "Metrics are read from JSONL and persisted to the SQLite experiment registry.",
        ],
    }


CODEGEN_SYSTEM = (
    "You write small, self-contained Python experiment scripts. "
    "Reply with ONLY one python code block, no prose."
)

CODEGEN_PROMPT = """Write a complete Python experiment script for this research branch.

PROPOSAL: {idea}
BRANCH TO RUN: {branch} — {action}
TASK FAMILY: {family_label}

Hard contract (the runner enforces it):
- Imports: ONLY the Python stdlib (json, os, sys, math) and numpy. Nothing else.
- Read config from env:
    steps = int(os.environ.get("ATLAS_MAX_STEPS", "50"))
    seeds = [int(s) for s in os.environ.get("ATLAS_SEEDS", "1,2,3").split(",") if s]
- Build SMALL synthetic data with numpy, seeded via np.random.default_rng(seed).
  No downloads, no file reads, no files written except the metrics file below.
  Total runtime must stay under 40 seconds.
- Implement the branch as a REAL computation, not a placeholder: actually run
  the method the branch describes (ablation = run with and without the
  component; scaling = sweep a capacity knob; robustness = sweep seeds).
- Metrics: append JSON lines to the file at os.environ["ATLAS_METRICS_PATH"],
  one line per step, shaped like:
    {{"step": 0, "metrics": {{"score": 0.87}}}}
  "score" is REQUIRED every line: a float in [0,1], higher = better.
  For an ablation also include "full", "ablated", "contribution".
  For a scaling sweep also include "size".
- Print one short progress line per step.
- Finish with: if __name__ == "__main__": main()

Reply with ONLY the code in a single ```python fence."""


def generate_payload(branch: str, idea: str, action: str) -> dict:
    """Ask the local model to write the experiment for this branch, gate it
    through the static safety scan, and stage it for execution. Falls back to
    the deterministic template — and says so — when the model is unavailable,
    unsafe, or syntactically broken."""
    variant = variant_of(branch)
    family = classify(idea)

    def fallback(reason: str) -> dict:
        out = preview_payload(branch, idea)
        out["generator"] = "template"
        out["generator_note"] = reason
        out["code_id"] = None
        return out

    try:
        code = complete_code(
            CODEGEN_PROMPT.format(idea=idea[:400], branch=branch[:60],
                                  action=(action or branch)[:220],
                                  family_label=meta(family)["label"]),
            system=CODEGEN_SYSTEM, timeout_s=300,
        )
    except LLMUnavailable as e:
        return fallback(f"local model unavailable ({e}); deterministic template staged instead")

    hits = safety_scan(code)
    if hits:
        return fallback(f"generated code rejected by the safety gate ({', '.join(hits[:4])}); deterministic template staged instead")
    try:
        compile(code, "<generated>", "exec")
    except SyntaxError as e:
        return fallback(f"generated code failed to parse ({e}); deterministic template staged instead")

    cid = save_generated(GEN_DIR, code)
    spec = make_spec(branch, "generated", family,
                     entrypoint=f"{sys.executable} {GEN_DIR / (cid + '.py')}")
    return {
        "branch": branch,
        "variant": "generated",
        "family": family,
        "family_label": meta(family)["label"],
        "generator": "llm",
        "code_id": cid,
        "entrypoint": spec.entrypoint.replace(str(ROOT) + "/", ""),
        "success_criteria": CRITERIA["generated"],
        "estimated_cost_usd": VARIANT_COST["generated"],
        "budget_cap_usd": BUDGET_CAP,
        "code": code,
        "notes": [
            "Synthesized by LLM codegen module from research proposal and branch spec.",
            "Static safety gate passed: stdlib+numpy only, no network/filesystem/process access.",
            "Nothing runs until you approve it; then smoke → full through the real engine.",
        ],
    }


def reduce_generated(ms: dict) -> dict:
    """Metric reduction for model-generated code: 'score' is the contract;
    ablation/scaling extras are surfaced when the code emitted them."""
    def col(name):
        return [round(float(v), 4) for v in ms.get(name, ())]

    scores = col("score")
    mean = round(statistics.mean(scores), 4) if scores else 0.0
    headline = [{"label": "score.mean", "value": mean if scores else None}]
    contr, sizes = col("contribution"), ms.get("size", ())
    if contr:
        headline.append({"label": "Δ contribution", "value": round(statistics.mean(contr), 4)})
    if len(scores) > 1:
        headline.append({"label": "score.std", "value": round(statistics.pstdev(scores), 4)})
    series = None
    if sizes and scores:
        series = {"label": "size → score",
                  "points": [{"x": str(int(s)), "y": y} for s, y in zip(sizes, scores)]}
    elif len(scores) > 1:
        series = {"label": "score per step",
                  "points": [{"x": str(i), "y": y} for i, y in enumerate(scores)]}
    return {"headline": headline, "series": series, "pass": bool(scores) and mean > 0.5}


def reduce_branch(variant: str, ms: dict, family: str) -> dict:
    """Turn the raw metric series into headline numbers, an optional series, and a pass."""
    if variant == "generated":
        return reduce_generated(ms)
    m = meta(family)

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
        sizes = [int(v) for v in ms.get("size", ())]
        pts = [{"x": str(s), "y": y} for s, y in zip(sizes, scores)]
        up = len(scores) >= 2 and scores[-1] > scores[0]
        return {
            "headline": [
                {"label": f"{m['size_label']}={sizes[0]}" if sizes else "min", "value": scores[0] if scores else None},
                {"label": f"{m['size_label']}={sizes[-1]}" if sizes else "max", "value": scores[-1] if scores else None},
            ],
            "series": {"label": f"{m['size_label']} → {m['score_name']}", "points": pts},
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
    if len(sys.argv) > 1 and sys.argv[1] == "--preview":
        branch = sys.argv[2] if len(sys.argv) > 2 else "branch"
        idea = sys.argv[3] if len(sys.argv) > 3 else ""
        print(json.dumps(preview_payload(branch, idea)))
        return

    if len(sys.argv) > 1 and sys.argv[1] == "--generate":
        branch = sys.argv[2] if len(sys.argv) > 2 else "branch"
        idea = sys.argv[3] if len(sys.argv) > 3 else ""
        action = " ".join(sys.argv[4:]) if len(sys.argv) > 4 else ""
        print(json.dumps(generate_payload(branch, idea, action)))
        return

    args = sys.argv[1:]
    code_id = None
    if "--code" in args:
        i = args.index("--code")
        code_id = args[i + 1] if i + 1 < len(args) else None
        args = args[:i] + args[i + 2:]
    branch = args[0] if args else "branch"
    idea = args[1] if len(args) > 1 else ""
    family = classify(idea)
    if code_id:
        gen_file = GEN_DIR / f"{code_id}.py"
        if not gen_file.exists():
            print(json.dumps({"error": f"generated code {code_id} not found — regenerate it"}))
            return
        variant = "generated"
        spec = make_spec(branch, variant, family,
                         entrypoint=f"{sys.executable} {gen_file}")
    else:
        variant = variant_of(branch)
        spec = make_spec(branch, variant, family)
    project_id = stable_id("console_project", branch)
    project_dir = PROJECT_ROOT / project_id
    registry = ExperimentRegistry(project_dir / "experiment_registry")
    spent_before = load_budget_spent(registry)
    modeled_cost = VARIANT_COST[variant]
    experiment_id = stable_id("exec", f"{branch}:{variant}:{time.time_ns()}", width=10)
    registry_uri = str((project_dir / "experiment_registry").resolve())

    if spent_before + modeled_cost > BUDGET_CAP:
        status = "BLOCKED_BY_BUDGET"
        project = project_for(branch, variant, status, experiment_id, ())
        print(json.dumps({
            "branch": branch, "variant": variant,
            "family": family, "family_label": meta(family)["label"],
            "entrypoint": spec.entrypoint.replace(str(ROOT) + "/", ""),
            "success_criteria": CRITERIA[variant],
            "smoke_exit": None,
            "full_exit": None,
            "resolved": status,
            "headline": [],
            "series": None,
            "experiment_id": experiment_id,
            "budget": {
                "cap_usd": BUDGET_CAP,
                "spent_before_usd": spent_before,
                "modeled_cost_usd": modeled_cost,
                "spent_after_usd": spent_before,
                "remaining_usd": round(BUDGET_CAP - spent_before, 6),
                "blocked": True,
            },
            "registry": {"uri": registry_uri, "experiments_sqlite": str((project_dir / "experiment_registry" / "experiments.sqlite").resolve())},
            "project": asdict(project),
        }))
        return

    runner = SubprocessRunner()
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        smoke = runner.run(spec, ws, tier="smoke", budget_remaining_usd=5.0)
        full = runner.run(spec, ws, tier="full", budget_remaining_usd=5.0) if smoke.exit_code == 0 else None

        if full is None:
            resolved, red = "BLOCKED_AT_SMOKE", {"headline": [], "series": None, "pass": None}
        else:
            red = reduce_branch(variant, full.metric_series or {}, family)
            resolved = "SUPPORTED" if red["pass"] else "REFUTED"

        full_metrics = full.metric_series if full else {}
        metric_ids = log_registry(
            registry,
            experiment_id=experiment_id,
            branch=branch,
            variant=variant,
            spec=spec,
            status=resolved,
            full_metric_series=full_metrics,
            modeled_cost=modeled_cost,
            runner_cost=(smoke.cost_usd + (full.cost_usd if full else 0.0)),
            spent_before=spent_before,
        )
        project = project_for(branch, variant, resolved, experiment_id, metric_ids)
        spent_after = round(spent_before + modeled_cost, 6)

        print(json.dumps({
            "branch": branch, "variant": variant,
            "family": family, "family_label": meta(family)["label"],
            "generator": "llm" if code_id else "template",
            "code_id": code_id,
            "entrypoint": spec.entrypoint.replace(str(ROOT) + "/", ""),
            "success_criteria": CRITERIA[variant],
            "smoke_exit": smoke.exit_code,
            "full_exit": full.exit_code if full else None,
            "resolved": resolved,
            "logs_tail": (smoke.logs or "")[-1200:] if resolved == "BLOCKED_AT_SMOKE" else None,
            "headline": red["headline"],
            "series": red["series"],
            "experiment_id": experiment_id,
            "budget": {
                "cap_usd": BUDGET_CAP,
                "spent_before_usd": spent_before,
                "modeled_cost_usd": modeled_cost,
                "runner_cost_usd": round(smoke.cost_usd + (full.cost_usd if full else 0.0), 6),
                "spent_after_usd": spent_after,
                "remaining_usd": round(BUDGET_CAP - spent_after, 6),
                "blocked": False,
            },
            "registry": {
                "uri": registry_uri,
                "experiments_sqlite": str((project_dir / "experiment_registry" / "experiments.sqlite").resolve()),
                "metrics_jsonl": str((project_dir / "experiment_registry" / "metrics.jsonl").resolve()),
            },
            "project": asdict(project),
        }))


if __name__ == "__main__":
    main()
