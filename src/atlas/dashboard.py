"""Weights & Biases-style local dashboard generation."""

from __future__ import annotations

import html
from pathlib import Path

from atlas.core.experiments import FileExperimentTracker


def render_runs_markdown(tracker: FileExperimentTracker, *, experiment_name: str | None = None) -> str:
    runs = tracker.list_runs(experiment_name=experiment_name)
    metric_names = sorted({name for run in runs for name in tracker.latest_metrics(run.run_id)})
    lines = [
        "# Atlas Runs",
        "",
        "| Run | Experiment | Status | Started | Ended | " + " | ".join(metric_names) + " |",
        "|---|---|---|---|---|" + "|".join("---:" for _ in metric_names) + "|",
    ]
    for run in runs:
        metrics = tracker.latest_metrics(run.run_id)
        metric_cells = [f"{metrics[name]:.4f}" if name in metrics else "—" for name in metric_names]
        lines.append(
            "| "
            + " | ".join(
                [
                    run.run_id,
                    run.experiment_name,
                    run.status.value,
                    run.started_at,
                    run.ended_at or "—",
                    *metric_cells,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def render_runs_html(tracker: FileExperimentTracker, *, experiment_name: str | None = None) -> str:
    markdown = render_runs_markdown(tracker, experiment_name=experiment_name)
    rows = html.escape(markdown)
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Atlas Runs</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 2rem; }}
    pre {{ background: #111827; color: #e5e7eb; padding: 1rem; border-radius: 0.75rem; overflow: auto; }}
  </style>
</head>
<body>
  <h1>Atlas Runs</h1>
  <p>Local run comparison dashboard generated from the experiment tracker.</p>
  <pre>{rows}</pre>
</body>
</html>
"""


def write_dashboard(
    tracker: FileExperimentTracker,
    output: str | Path,
    *,
    experiment_name: str | None = None,
    fmt: str = "html",
) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "html":
        path.write_text(render_runs_html(tracker, experiment_name=experiment_name), encoding="utf-8")
    elif fmt == "markdown":
        path.write_text(render_runs_markdown(tracker, experiment_name=experiment_name), encoding="utf-8")
    else:
        raise ValueError("fmt must be 'html' or 'markdown'")
    return path

