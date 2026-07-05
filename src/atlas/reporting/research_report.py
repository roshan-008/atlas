"""Generate polished research reports from project state and registry tables."""

from __future__ import annotations

from atlas.experiments.registry import ExperimentRegistry
from atlas.project import ResearchProject


def render_project_report(
    project: ResearchProject,
    *,
    registry: ExperimentRegistry | None = None,
    title: str | None = None,
) -> str:
    metric_rows = registry.metric_table() if registry is not None else []
    lines = [
        f"# {title or 'Atlas Research Report'}",
        "",
        "## Problem",
        "",
        project.idea,
        "",
        "## Project state",
        "",
        f"- Project ID: `{project.project_id}`",
        f"- Stage: `{project.stage}`",
        f"- Literature items: `{len(project.literature)}`",
        f"- Hypotheses: `{len(project.hypotheses)}`",
        f"- Experiments: `{len(project.experiments)}`",
        f"- Memory items: `{len(project.memory)}`",
        "",
        "## Hypotheses",
        "",
    ]
    if project.hypotheses:
        lines.extend(["| Hypothesis | Confidence | Evidence | Open questions |", "|---|---:|---:|---:|"])
        for row in project.confidence_table():
            lines.append(
                f"| {row['hypothesis_id']} | {row['confidence']:.3f} | "
                f"{row['evidence_count']} | {row['open_questions']} |"
            )
    else:
        lines.append("No hypotheses registered yet.")
    lines.extend(["", "## Experiments", ""])
    if project.experiments:
        lines.extend(["| Experiment | Status | Metrics | Artifacts |", "|---|---|---:|---:|"])
        for experiment in project.experiments:
            lines.append(
                f"| {experiment.experiment_id} | {experiment.status} | "
                f"{len(experiment.metric_ids)} | {len(experiment.artifact_ids)} |"
            )
    else:
        lines.append("No experiments registered yet.")
    lines.extend(["", "## Results table", ""])
    if metric_rows:
        lines.extend(["| Experiment | Metric | Split | Value | Step |", "|---|---|---|---:|---:|"])
        for row in metric_rows:
            lines.append(
                f"| {row['experiment_id']} | {row['metric']} | {row['split'] or '—'} | "
                f"{row['value']:.6g} | {row['step'] if row['step'] is not None else '—'} |"
            )
    else:
        lines.append("No metric rows available.")
    lines.extend(["", "## Research memory", ""])
    if project.memory:
        for item in project.memory:
            lines.append(f"- **{item.kind}** `{item.item_id}`: {item.text}")
    else:
        lines.append("No structured memory yet.")
    lines.extend(
        [
            "",
            "## Future work",
            "",
            "- Promote open questions into explicit hypotheses.",
            "- Register ablations for assumptions that still carry uncertainty.",
            "- Run budget-aware compute planning before expensive sweeps.",
        ]
    )
    return "\n".join(lines)
