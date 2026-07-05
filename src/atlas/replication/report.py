"""Markdown/SVG rendering for replication workflows."""

from __future__ import annotations

from atlas.replication.schema import ReplicationReport


def render_markdown(report: ReplicationReport) -> str:
    target = report.target
    lines = [
        "# Paper replication report",
        "",
        f"- Paper: `{target.title}`",
        f"- Paper ID: `{target.paper_id}`",
        f"- Status: `{report.status}`",
        f"- Run kind: `{report.run_kind}`",
        "",
        "## Extracted replication contract",
        "",
        f"- Assumptions: `{len(target.assumptions)}`",
        f"- Datasets: `{len(target.datasets)}`",
        f"- Reported metrics: `{len(target.metrics)}`",
        f"- Implementation hints: `{len(target.implementation_hints)}`",
        "",
        "### Datasets",
        "",
    ]
    lines.extend([f"- {dataset.name}" for dataset in target.datasets] or ["- None extracted."])
    lines.extend(["", "### Reported metrics", "", "| Metric | Reported | Tolerance | Evidence |", "|---|---:|---:|---|"])
    for metric in target.metrics:
        evidence = (metric.evidence or "").replace("|", "\\|")
        lines.append(f"| {metric.name} | {metric.value}{metric.unit} | {metric.tolerance}{metric.unit} | {evidence} |")
    if not target.metrics:
        lines.append("| — | — | — | — |")
    lines.extend(["", "## Experiment graph", "", "| Node | Action | Depends on | Success criteria |", "|---|---|---|---|"])
    for node in report.graph.nodes:
        lines.append(
            f"| {node.node_id} | {node.action} | {', '.join(node.depends_on) or '—'} | {node.success_criteria or '—'} |"
        )
    lines.extend(["", "## Metric comparison", "", "| Metric | Reported | Observed | Δ | 95% CI | Status |", "|---|---:|---:|---:|---|---|"])
    for row in report.comparisons:
        ci = f"[{row.confidence_interval[0]}, {row.confidence_interval[1]}]" if row.confidence_interval else "—"
        observed = "—" if row.observed is None else f"{row.observed}"
        delta = "—" if row.delta is None else f"{row.delta:+.4f}"
        lines.append(f"| {row.metric} | {row.reported} | {observed} | {delta} | {ci} | {row.status} |")
    if not report.comparisons:
        lines.append("| — | — | — | — | — | — |")
    lines.extend(["", "## Deviation analysis", ""])
    lines.extend(
        [
            f"- **{item.metric}** ({item.severity}): {item.explanation} Next check: {item.next_check}"
            for item in report.deviations
        ]
        or ["- No deviations were detected, or no observed metrics were supplied."]
    )
    lines.extend(["", "## Follow-up hypothesis tree", ""])
    lines.extend(
        [
            f"- `{item.hypothesis_id}`: {item.hypothesis} — {item.suggested_experiment}"
            for item in report.followup_hypotheses
        ]
        or ["- No follow-up hypotheses generated."]
    )
    return "\n".join(lines)


def render_svg(report: ReplicationReport) -> str:
    width, height = 940, 320
    left, bottom = 82, 260
    rows = report.comparisons[:8]
    max_value = max(
        [abs(row.reported) for row in rows] + [abs(row.observed or 0) for row in rows] + [1.0]
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<text x="72" y="34" font-family="Arial" font-size="20" font-weight="700">Replication metric comparison</text>',
        f'<text x="72" y="56" font-family="Arial" font-size="12" fill="#475569">{_escape(report.target.title[:100])}</text>',
        f'<line x1="{left}" y1="78" x2="{left}" y2="{bottom}" stroke="#111827"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{width-40}" y2="{bottom}" stroke="#111827"/>',
    ]
    x = left + 40
    for row in rows:
        reported_h = 170 * abs(row.reported) / max_value
        observed_h = 170 * abs(row.observed or 0) / max_value
        color = "#16a34a" if row.status == "REPRODUCED" else "#dc2626"
        parts.append(f'<rect x="{x}" y="{bottom-reported_h:.1f}" width="28" height="{reported_h:.1f}" fill="#2563eb"/>')
        parts.append(f'<rect x="{x+34}" y="{bottom-observed_h:.1f}" width="28" height="{observed_h:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{x-4}" y="{bottom+18}" font-family="Arial" font-size="10">{_escape(row.metric[:10])}</text>')
        x += 96
    parts.append('<rect x="720" y="78" width="14" height="14" fill="#2563eb"/><text x="740" y="90" font-family="Arial" font-size="12">reported</text>')
    parts.append('<rect x="720" y="102" width="14" height="14" fill="#16a34a"/><text x="740" y="114" font-family="Arial" font-size="12">observed reproduced</text>')
    parts.append('<rect x="720" y="126" width="14" height="14" fill="#dc2626"/><text x="740" y="138" font-family="Arial" font-size="12">observed deviated</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _escape(text: str) -> str:
    import html

    return html.escape(text)
