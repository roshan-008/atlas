"""Paper replication workflow orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from atlas.experiments.registry import (
    ExperimentArtifactRow,
    ExperimentRegistry,
    ExperimentRow,
    MetricRow,
)
from atlas.project import (
    HypothesisState,
    ProjectExperiment,
    ResearchMemoryItem,
    ResearchProject,
)
from atlas.replication.extract import extract_replication_target
from atlas.replication.plan import build_experiment_graph
from atlas.replication.report import render_markdown, render_svg
from atlas.replication.schema import (
    DeviationExplanation,
    FollowupHypothesis,
    MetricComparison,
    ObservedMetric,
    ReplicationReport,
    ReplicationTarget,
)
from atlas.replication.stats import compare_metrics
from atlas.reporting import render_project_report


def replicate_paper(
    paper: str | Path,
    *,
    observed_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    proxy_run: bool = False,
) -> ReplicationReport:
    path = Path(paper)
    text = path.read_text(encoding="utf-8")
    target = extract_replication_target(text, paper_id=path.stem)
    observed = load_observed_metrics(observed_path) if observed_path else ()
    run_kind = "observed"
    if not observed and proxy_run:
        observed = proxy_observed_metrics(target)
        run_kind = "proxy_smoke"
    elif not observed:
        run_kind = "plan_only"
    comparisons = compare_metrics(target.metrics, observed)
    report = ReplicationReport(
        target=target,
        graph=build_experiment_graph(target),
        comparisons=comparisons,
        deviations=explain_deviations(comparisons),
        followup_hypotheses=build_followup_hypotheses(target, comparisons),
        status="OBSERVED" if observed and run_kind == "observed" else ("PROXY_SMOKE" if observed else "PLANNED"),
        run_kind=run_kind,
    )
    if out_dir is not None:
        write_replication_artifacts(report, Path(out_dir))
    return report


def load_observed_metrics(path: str | Path) -> tuple[ObservedMetric, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("metrics", payload if isinstance(payload, list) else [])
    return tuple(
        ObservedMetric(
            name=str(row["name"]),
            value=float(row["value"]),
            std=float(row["std"]) if row.get("std") is not None else None,
            n=int(row["n"]) if row.get("n") is not None else None,
            source=str(row.get("source", "observed")),
        )
        for row in rows
    )


def proxy_observed_metrics(target: ReplicationTarget) -> tuple[ObservedMetric, ...]:
    """Deterministic smoke values for demos; not a scientific reproduction."""

    rows = []
    for index, metric in enumerate(target.metrics):
        direction = 1 if metric.higher_is_better else -1
        jitter = ((index % 3) - 1) * metric.tolerance * 0.35
        value = metric.value + direction * jitter
        rows.append(
            ObservedMetric(
                metric.name,
                round(value, 6),
                std=max(metric.tolerance / 2, abs(metric.value) * 0.005),
                n=5,
                source="deterministic_proxy_smoke",
            )
        )
    return tuple(rows)


def explain_deviations(comparisons: tuple[MetricComparison, ...]) -> tuple[DeviationExplanation, ...]:
    out = []
    for row in comparisons:
        if row.status == "REPRODUCED":
            out.append(
                DeviationExplanation(
                    row.metric,
                    "info",
                    "reported result reproduced within the configured tolerance/interval",
                    "stress-test across seeds, data subsets and implementation variants",
                )
            )
        elif row.status == "MISSING_OBSERVATION":
            out.append(
                DeviationExplanation(
                    row.metric,
                    "warning",
                    "reported metric exists but no observed run metric was available",
                    "wire this metric into the runner output and rerun the replication",
                )
            )
        elif row.status == "UNDERPOWERED":
            out.append(
                DeviationExplanation(
                    row.metric,
                    "warning",
                    "observed value differs but too few runs were supplied for a stable conclusion",
                    "increase seeds/runs before declaring a scientific deviation",
                )
            )
        else:
            out.append(
                DeviationExplanation(
                    row.metric,
                    "critical",
                    "observed value deviates beyond tolerance; likely causes include dataset preprocessing, metric definition, implementation drift or stochastic variance",
                    "run ablations that isolate dataset, metric and implementation choices",
                )
            )
    return tuple(out)


def build_followup_hypotheses(
    target: ReplicationTarget,
    comparisons: tuple[MetricComparison, ...],
) -> tuple[FollowupHypothesis, ...]:
    out = []
    deviated = [row for row in comparisons if row.status in {"DEVIATED", "UNDERPOWERED"}]
    reproduced = [row for row in comparisons if row.status == "REPRODUCED"]
    for index, row in enumerate(deviated, 1):
        out.append(
            FollowupHypothesis(
                f"h_dev_{index}",
                f"{row.metric} deviation is caused by an unreported implementation or preprocessing choice",
                "replication metric deviated from the reported value",
                "factorial ablation over dataset preprocessing, random seed, metric definition and implementation commit",
            )
        )
    if reproduced:
        out.append(
            FollowupHypothesis(
                "h_stress_1",
                "The reproduced result is robust across seeds and data slices",
                "core reported metrics reproduced in the current comparison",
                "run seed sweep and subgroup/error-slice analysis",
            )
        )
    if target.assumptions:
        out.append(
            FollowupHypothesis(
                "h_assumption_1",
                "One extracted assumption is a hidden moderator of the reported result",
                "paper contains explicit method/setup assumptions",
                "turn each assumption into a controlled ablation in the experiment graph",
            )
        )
    return tuple(out[:8])


def write_replication_artifacts(report: ReplicationReport, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "replication_report.json"
    md_path = out_dir / "replication_report.md"
    graph_path = out_dir / "replication_graph.mmd"
    svg_path = out_dir / "replication_metrics.svg"
    project_path = out_dir / "research_project.json"
    project_report_path = out_dir / "research_project_report.md"
    json_path.write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    md_path.write_text(
        render_markdown(report) + "\n",
        encoding="utf-8",
    )
    graph_path.write_text(
        render_mermaid(report) + "\n",
        encoding="utf-8",
    )
    svg_path.write_text(
        render_svg(report),
        encoding="utf-8",
    )
    _write_registry(report, out_dir, (json_path, md_path, graph_path, svg_path))
    project = build_research_project(report)
    project_path.write_text(
        json.dumps(asdict(project), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    registry = ExperimentRegistry(out_dir / "experiment_registry")
    project_report_path.write_text(
        render_project_report(project, registry=registry, title="Atlas Replication Research Project") + "\n",
        encoding="utf-8",
    )


def render_mermaid(report: ReplicationReport) -> str:
    lines = ["flowchart TD"]
    for node in report.graph.nodes:
        label = f"{node.node_id}\\n{node.name}"
        lines.append(f'  {node.node_id}["{label}"]')
        for dep in node.depends_on:
            lines.append(f"  {dep} --> {node.node_id}")
    return "\n".join(lines)


def build_research_project(report: ReplicationReport) -> ResearchProject:
    target = report.target
    hypotheses = tuple(
        HypothesisState(
            item.hypothesis_id,
            item.hypothesis,
            confidence=0.55 if "h_stress" in item.hypothesis_id else 0.45,
            evidence_ids=(target.paper_id,),
            open_questions=(item.suggested_experiment,),
        )
        for item in report.followup_hypotheses
    )
    experiment = ProjectExperiment(
        experiment_id=report.graph.graph_id,
        title=f"Replication: {target.title}",
        status=report.status,
        metric_ids=tuple(row.metric for row in report.comparisons),
        artifact_ids=(
            "replication_report.json",
            "replication_report.md",
            "replication_graph.mmd",
            "replication_metrics.svg",
        ),
    )
    memory = []
    for deviation in report.deviations:
        kind = "successful_experiment" if deviation.severity == "info" else "failed_experiment"
        memory.append(
            ResearchMemoryItem(
                item_id=f"mem_{deviation.metric}",
                kind=kind,
                text=f"{deviation.metric}: {deviation.explanation}",
                confidence_delta=0.05 if deviation.severity == "info" else -0.1,
                linked_ids=(report.graph.graph_id,),
            )
        )
    return ResearchProject(
        project_id=f"project_{target.paper_id}",
        idea=f"Replicate and validate: {target.title}",
        stage="REPLICATION",
        hypotheses=hypotheses,
        experiments=(experiment,),
        artifacts=experiment.artifact_ids,
        reports=("replication_report.md", "research_project_report.md"),
        memory=tuple(memory),
    )


def _write_registry(report: ReplicationReport, out_dir: Path, artifact_paths: tuple[Path, ...]) -> None:
    registry = ExperimentRegistry(out_dir / "experiment_registry")
    experiment_id = report.graph.graph_id
    registry.register_experiment(
        ExperimentRow(
            experiment_id=experiment_id,
            hypothesis_id=report.target.paper_id,
            dataset_hash=",".join(dataset.name for dataset in report.target.datasets) or None,
            model_hash=None,
            commit=None,
            config_hash=report.graph.graph_id,
            hardware=None,
            seed=None,
            status=report.status,
        )
    )
    for comparison in report.comparisons:
        registry.log_metric(
            MetricRow(
                experiment_id=experiment_id,
                name=f"reported.{comparison.metric}",
                value=comparison.reported,
                split="paper",
            )
        )
        if comparison.observed is not None:
            registry.log_metric(
                MetricRow(
                    experiment_id=experiment_id,
                    name=f"observed.{comparison.metric}",
                    value=comparison.observed,
                    split=report.run_kind,
                )
            )
        if comparison.delta is not None:
            registry.log_metric(
                MetricRow(
                    experiment_id=experiment_id,
                    name=f"delta.{comparison.metric}",
                    value=comparison.delta,
                    split="comparison",
                )
            )
    for path in artifact_paths:
        registry.log_artifact(
            ExperimentArtifactRow(
                experiment_id=experiment_id,
                artifact_id=path.name,
                kind=path.suffix.removeprefix(".") or "artifact",
                uri=str(path),
            )
        )
