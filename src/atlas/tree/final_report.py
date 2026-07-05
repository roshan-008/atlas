"""Final report renderer: every number maps to a run and artifact span."""

from __future__ import annotations

from atlas.kernel.objects import Branch, RunResult


class FinalReportError(Exception):
    pass


def render_final_report(
    mission_id: str, branches: list[Branch], results: list[RunResult]
) -> str:
    by_branch: dict[str, list[RunResult]] = {}
    for result in results:
        if result.metric_values and not result.artifact_span_ids:
            raise FinalReportError(
                f"run {result.run_id} has numbers without verified artifact spans"
            )
        by_branch.setdefault(result.branch_id, []).append(result)
    lines = ["# Atlas Final Report", "", f"Mission: `{mission_id}`", ""]
    for branch in sorted(branches, key=lambda item: item.branch_id):
        lines.extend([f"## {branch.hypothesis}", ""])
        branch_results = by_branch.get(branch.branch_id, [])
        if not branch_results:
            lines.extend(["**Status:** AWAITING_EXECUTION", ""])
            continue
        for result in branch_results:
            lines.append(f"**Run `{result.run_id}`:** {result.status.value}")
            for metric, value in sorted(result.metric_values.items()):
                lines.append(f"- {metric} = {value:.8g} (run `{result.run_id}`)")
            lines.append(
                "- Evidence spans: " + ", ".join(f"`{sid}`" for sid in result.artifact_span_ids)
            )
            lines.append(f"- Cost: ${result.cost_usd:.4f} (run `{result.run_id}`)")
            lines.append("")
    return "\n".join(lines)
