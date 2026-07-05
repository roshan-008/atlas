import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "web"))


def _run(branch: str, idea: str = "") -> dict:
    env = {**os.environ, "PYTHONPATH": "src:.", "PYTHONDONTWRITEBYTECODE": "1"}
    args = [sys.executable, "web/execute_runner.py", branch]
    if idea:
        args.append(idea)
    proc = subprocess.run(args, cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_console_execute_runner_records_project_registry_and_budget(tmp_path):
    branch = f"pytest main branch {tmp_path.name}"
    env = {
        **os.environ,
        "PYTHONPATH": "src:.",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "web/execute_runner.py", branch],
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)

    # Original UI contract remains intact.
    assert payload["branch"] == branch
    assert payload["variant"] == "main"
    assert payload["smoke_exit"] == 0
    assert payload["full_exit"] == 0
    assert payload["resolved"] in {"SUPPORTED", "REFUTED"}
    assert payload["headline"]

    # New research-OS contract: every console branch becomes a project-backed,
    # registry-tracked experiment with a visible hard-cap ledger.
    assert payload["experiment_id"].startswith("exec_")
    assert payload["budget"]["cap_usd"] == 1.0
    assert payload["budget"]["modeled_cost_usd"] > 0
    assert payload["budget"]["blocked"] is False
    assert payload["registry"]["experiments_sqlite"].endswith("experiments.sqlite")
    assert payload["project"]["stage"] == "EVALUATION"
    assert payload["project"]["experiments"][0]["experiment_id"] == payload["experiment_id"]


def test_statement_selects_a_task_family_and_real_computation():
    # A classification statement classifies into that family and its ablation
    # produces a real three-number contribution (full / ablated / delta).
    payload = _run("Standardization ablation", "a CNN for image classification on CIFAR-10")
    assert payload["family"] == "classification"
    assert payload["variant"] == "ablation"
    labels = [h["label"] for h in payload["headline"]]
    assert labels == ["full method", "component ablated", "Δ contribution"]


def test_generated_code_path_runs_exactly_the_staged_file(tmp_path):
    # Stage a tiny experiment the way --generate would, then execute it via
    # --code: the engine must run that file, reduce generically, and label the
    # run as LLM-generated.
    from llm_tools import save_generated

    code = (
        "import json, os\n"
        "steps = int(os.environ.get('ATLAS_MAX_STEPS', '5'))\n"
        "path = os.environ['ATLAS_METRICS_PATH']\n"
        "os.makedirs(os.path.dirname(path) or '.', exist_ok=True)\n"
        "with open(path, 'w') as fh:\n"
        "    for i in range(min(steps, 4)):\n"
        "        fh.write(json.dumps({'step': i, 'metrics': {'score': 0.6 + i * 0.05}}) + '\\n')\n"
        "        print('step', i)\n"
    )
    import execute_runner
    cid = save_generated(execute_runner.GEN_DIR, code)

    env = {**os.environ, "PYTHONPATH": "src:.", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [sys.executable, "web/execute_runner.py", f"pytest gen {tmp_path.name}", "any idea", "--code", cid],
        cwd=ROOT, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["generator"] == "llm"
    assert payload["code_id"] == cid
    assert payload["variant"] == "generated"
    assert payload["resolved"] == "SUPPORTED"  # scores 0.6..0.75 -> mean > 0.5
    assert payload["headline"][0]["label"] == "score.mean"


def test_missing_generated_code_is_a_clear_error(tmp_path):
    env = {**os.environ, "PYTHONPATH": "src:.", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [sys.executable, "web/execute_runner.py", "b", "i", "--code", "deadbeefdeadbeef"],
        cwd=ROOT, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    assert proc.returncode == 0
    assert "not found" in json.loads(proc.stdout)["error"]


def test_safety_scan_blocks_dangerous_generated_code():
    from llm_tools import safety_scan

    assert safety_scan("import numpy as np\nimport os, json, sys\n") == []
    for bad in ("import subprocess", "import socket", 'os.system("rm -rf /")',
                "from urllib import request", "shutil.rmtree('x')", "eval(x)"):
        assert safety_scan(bad), f"should have flagged: {bad}"


def test_plan_validator_rejects_junk_and_accepts_good_plans():
    from plan_runner import validate

    good = {"nodes": (
        [{"id": "formalize", "name": "Formalize hypothesis", "action": "write it down",
          "depends_on": [], "experiment": False}] +
        [{"id": f"s{i}", "name": f"Stage {i}", "action": "do the work",
          "depends_on": ["formalize"], "experiment": i < 3,
          "success_criteria": "metric improves" if i < 3 else None} for i in range(6)]
    )}
    nodes = validate(good)
    assert len(nodes) == 7
    assert sum(n["branch"] for n in nodes) == 3

    with pytest.raises(ValueError):
        validate({"nodes": []})  # empty
    with pytest.raises(ValueError):
        validate({"nodes": [{"id": "a", "name": "x", "action": "y", "depends_on": []}] * 6})  # dup ids
    no_exp = {"nodes": [{"id": f"n{i}", "name": "x", "action": "y",
                         "depends_on": [], "experiment": False} for i in range(6)]}
    with pytest.raises(ValueError):
        validate(no_exp)  # no executable experiments


@pytest.mark.parametrize(
    "idea,expected",
    [
        ("VQ-VAE for CelebA", "quantization"),
        ("a diffusion model for images", "generative"),
        ("a transformer language model", "sequence"),
        ("graph neural network for node classification", "graph"),
        ("contrastive embedding retrieval", "representation"),
    ],
)
def test_plans_differ_by_family(idea, expected):
    # The execution plan's shape/labels must depend on the statement, not be a
    # single fixed graph for every idea.
    from task_family import classify
    from find_runner import build_plan

    assert classify(idea) == expected
    plan = build_plan(idea, [], expected)
    other = build_plan(idea, [], "quantization")
    names = {n["name"] for n in plan["nodes"]}
    other_names = {n["name"] for n in other["nodes"]}
    if expected != "quantization":
        assert names != other_names, "plans should differ across families"
    # every branch name still resolves to a runnable variant substring
    for bid in plan["branches"]:
        node = next(n for n in plan["nodes"] if n["node_id"] == bid)
        assert any(tok in node["name"].lower() for tok in ("ablat", "scal", "robust"))
