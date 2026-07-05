import json

from typer.testing import CliRunner

from atlas.cli import app
from atlas.experiments.ablation import generate_ablation_plan
from atlas.experiments.compute import ComputeBudget, ExperimentCandidate, plan_compute
from atlas.experiments.dag import build_research_experiment_dag
from atlas.experiments.registry import ExperimentRegistry, ExperimentRow, MetricRow
from atlas.experiments.statistics import bootstrap_ci, summarize_paired
from atlas.project import ProjectEvent, ProjectStateError, ResearchProject
from atlas.reporting import render_project_report
from atlas.replication.extract import extract_replication_target
from atlas.replication.workflow import replicate_paper


runner = CliRunner()


PAPER_TEXT = """
Mini Transformer for Toy Translation.

Abstract. We train a compact Transformer on the WMT14 dataset. We use AdamW,
label smoothing and a cosine schedule. The main evaluation reports BLEU 28.4
and perplexity 4.2 on the validation split. Code is available at
https://github.com/example/mini-transformer. A limitation is that all reported
numbers use three random seeds.
"""


def test_research_project_applies_typed_events():
    project = ResearchProject("p1", "Improve translation")
    project = project.apply(ProjectEvent("p1", "advance", {"stage": "LITERATURE_REVIEW"}))
    project = project.apply(
        ProjectEvent(
            "p1",
            "add_hypothesis",
            {
                "hypothesis_id": "h1",
                "text": "label smoothing improves BLEU",
                "confidence": 0.6,
                "evidence_ids": ("paper1",),
            },
        )
    )
    project = project.apply(
        ProjectEvent(
            "p1",
            "remember",
            {
                "item_id": "m1",
                "kind": "open_question",
                "text": "does this hold across seeds?",
                "linked_ids": ("h1",),
            },
        )
    )

    assert project.stage == "LITERATURE_REVIEW"
    assert project.confidence_table()[0]["confidence"] == 0.6
    assert project.memory[0].kind == "open_question"


def test_research_project_rejects_invalid_lifecycle_jump():
    project = ResearchProject("p1", "Improve translation")

    try:
        project.advance("EXECUTION")
    except ProjectStateError as exc:
        assert "IDEA -> EXECUTION" in str(exc)
    else:
        raise AssertionError("invalid lifecycle jump was accepted")


def test_experiment_dag_has_routes_resources_and_topological_order():
    dag = build_research_experiment_dag(dag_id="dag1")

    assert dag.topological_order()[0] == "dataset"
    assert "ablation" in dag.route_after("analysis", "failure")
    assert "rerun" in dag.route_after("analysis", "inconclusive")
    assert dag.resource_totals()["gpu_hours"] >= 4.0
    assert "flowchart TD" in dag.render_mermaid()


def test_experiment_registry_is_table_shaped(tmp_path):
    registry = ExperimentRegistry(tmp_path / "registry")
    registry.register_experiment(
        ExperimentRow(
            experiment_id="e1",
            hypothesis_id="h1",
            dataset_hash="dataset-hash",
            model_hash="model-hash",
            commit="abc",
            config_hash="cfg",
            hardware="local",
            seed=1,
        )
    )
    registry.log_metric(MetricRow("e1", "accuracy", 0.8, step=1, split="val"))
    registry.log_metric(MetricRow("e1", "accuracy", 0.9, step=2, split="val"))

    assert registry.experiments()[0].experiment_id == "e1"
    assert registry.metric_table()[0]["value"] == 0.9
    assert registry.compare("accuracy")[0].value == 0.9
    assert (tmp_path / "registry" / "experiments.sqlite").exists()
    assert (tmp_path / "registry" / "metrics.jsonl").exists()

    project = ResearchProject("p-report", "Test a new optimizer").apply(
        ProjectEvent(
            "p-report",
            "add_experiment",
            {"experiment_id": "e1", "title": "optimizer test", "status": "OBSERVED"},
        )
    )
    rendered = render_project_report(project, registry=registry)
    assert "Results table" in rendered
    assert "accuracy" in rendered


def test_ablation_compute_and_statistics_layers():
    plan = generate_ablation_plan({"optimizer": "sgd", "latent_dim": 256}, max_ablations=3)
    schedule = plan_compute(
        (
            ExperimentCandidate("cheap_high", priority=1.0, expected_value=2.0, gpu_hours=1, cost_usd=1),
            ExperimentCandidate("expensive", priority=1.0, expected_value=5.0, gpu_hours=10, cost_usd=100),
        ),
        ComputeBudget(gpu_hours=2, max_cost_usd=5),
    )
    stats = summarize_paired((0.8, 0.9, 0.85), (0.7, 0.75, 0.8))

    assert len(plan.ablations) == 3
    assert schedule[0].experiment_id == "cheap_high"
    assert stats.delta > 0
    assert bootstrap_ci((1.0, 2.0, 3.0))[0] < 2.0


def test_replication_workflow_extracts_contract_compares_and_writes_registry(tmp_path):
    paper = tmp_path / "mini_transformer.md"
    paper.write_text(PAPER_TEXT, encoding="utf-8")
    observed = tmp_path / "observed.json"
    observed.write_text(
        json.dumps(
            {
                "metrics": [
                    {"name": "bleu", "value": 28.1, "std": 0.2, "n": 5},
                    {"name": "perplexity", "value": 4.25, "std": 0.1, "n": 5},
                ]
            }
        ),
        encoding="utf-8",
    )

    report = replicate_paper(paper, observed_path=observed, out_dir=tmp_path / "out")

    assert report.target.datasets[0].name == "WMT14"
    assert {metric.name for metric in report.target.metrics} >= {"bleu", "perplexity"}
    assert all(row.status == "REPRODUCED" for row in report.comparisons)
    assert (tmp_path / "out" / "replication_report.md").exists()
    assert (tmp_path / "out" / "research_project.json").exists()
    assert (tmp_path / "out" / "research_project_report.md").exists()
    assert (tmp_path / "out" / "experiment_registry" / "experiments.sqlite").exists()
    assert (tmp_path / "out" / "experiment_registry" / "metrics.jsonl").exists()


def test_replicate_cli_writes_artifacts(tmp_path):
    paper = tmp_path / "paper.md"
    paper.write_text(PAPER_TEXT, encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "replicate",
            str(paper),
            "--proxy-run",
            "--out-dir",
            str(tmp_path / "replication"),
        ],
    )

    assert result.exit_code == 0
    assert "Paper replication report" in result.stdout
    assert (tmp_path / "replication" / "replication_graph.mmd").exists()
