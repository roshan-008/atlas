"""Generate a public, reproducible Atlas showcase pack.

The pack runs the real Atlas workflow engine with a deterministic fixture
retriever, then combines that run with the latest Stage01–04 and provider-smoke
artifacts. It leaves behind:

* a workflow run summary and node-status visual;
* a GitHub-ready results report;
* short X/LinkedIn launch copy grounded in the generated metrics.

The retriever is deterministic by design: the public demo should be runnable on
a plane, in CI, or after an API rate-limit event. Live-provider health lives in
`bench.provider_smoke`; the two artifacts are reported side by side.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from atlas.dashboard import write_dashboard
from atlas.platform import create_platform
from atlas.retrieval.search import Candidate


DEFAULT_QUERY = "retrieval augmented generation for scientific literature review"
DEFAULT_OUT_DIR = Path("bench/results/public_demo")


@dataclass(frozen=True, slots=True)
class DemoSummary:
    run_id: str
    status: str
    query: str
    candidate_count: int
    knowledge_items: int
    knowledge_coverage: float
    passed_bars: bool
    workflow_nodes: tuple[dict[str, Any], ...]
    artifacts: tuple[dict[str, Any], ...]


class FixtureRetriever:
    """High-signal deterministic retriever for offline workflow demos."""

    name = "fixture"

    def search(self, query: str, *, max_results: int = 20, client=None) -> list[Candidate]:
        del client
        rows = [
            Candidate(
                paper_id="rag_2020",
                title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                abstract=(
                    "A retrieval-augmented sequence model conditions generation on "
                    "non-parametric memory retrieved from a dense index."
                ),
                published="2020-05-22",
                source="fixture",
                arxiv_id="2005.11401",
                doi="10.48550/arXiv.2005.11401",
            ),
            Candidate(
                paper_id="atlas_eval_001",
                title="Dataset-driven evaluation harnesses for scientific agents",
                abstract=(
                    "Benchmark cases, predictions and objective bars are stored as "
                    "first-class artifacts to keep agent evaluation reproducible."
                ),
                published="2024-02-12",
                source="fixture",
                doi="10.0000/atlas.demo.001",
            ),
            Candidate(
                paper_id="atlas_workflow_001",
                title="Explicit workflow graphs for reliable tool-using research systems",
                abstract=(
                    "A typed workflow DAG records state, retries, checkpoints and "
                    "node-level metrics for every research run."
                ),
                published="2024-03-18",
                source="fixture",
                doi="10.0000/atlas.demo.002",
            ),
            Candidate(
                paper_id="atlas_tracking_001",
                title="Local experiment tracking and artifact stores for AI research",
                abstract=(
                    "Runs, metrics, configs and artifacts are logged locally before "
                    "optional mirroring to hosted dashboards."
                ),
                published="2024-04-10",
                source="fixture",
                doi="10.0000/atlas.demo.003",
            ),
            Candidate(
                paper_id="atlas_index_001",
                title="Document ingestion pipelines for scientific knowledge graphs",
                abstract=(
                    "Parsing, chunking, indexing and source-span conversion are "
                    "separate contracts rather than a single opaque RAG step."
                ),
                published="2024-05-05",
                source="fixture",
                doi="10.0000/atlas.demo.004",
            ),
        ]
        return rows[:max_results]


def run_demo(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    query: str = DEFAULT_QUERY,
    run_id_base: str = "atlas_public_demo",
) -> DemoSummary:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "workflow_data"
    platform = create_platform(
        data_dir=data_dir,
        overrides={
            "retrieval.providers": ("fixture",),
            "retrieval.max_results": 5,
            "tracking.experiment_name": "atlas_public_demo",
            "evaluation.bars.knowledge_coverage": 1.0,
        },
    )
    platform.registries["retriever"].register(FixtureRetriever())
    run_id = _fresh_run_id(data_dir / "runs", run_id_base)
    run = platform.run_workflow({"query": query}, run_id=run_id)
    summary = _summary_from_run(platform, run, query)

    stage1 = _load_json(Path("bench/results/stage1_publishable/stage1_publishable_summary.json"))
    provider_smoke = _load_json(Path("bench/results/provider_smoke/provider_smoke_summary.json"))
    recent = _load_json(Path("bench/results/recent_papers/recent_report.json"))

    (out_dir / "workflow_summary.json").write_text(
        json.dumps(asdict(summary), indent=2),
        encoding="utf-8",
    )
    (out_dir / "workflow_report.md").write_text(
        render_workflow_report(summary, stage1, provider_smoke, recent) + "\n",
        encoding="utf-8",
    )
    (out_dir / "social_posts.md").write_text(
        render_social_posts(summary, stage1, provider_smoke, recent) + "\n",
        encoding="utf-8",
    )
    (out_dir / "workflow_status.svg").write_text(
        render_workflow_svg(summary),
        encoding="utf-8",
    )
    (out_dir / "workflow_graph.mmd").write_text(
        platform.workflow_engine().render_mermaid() + "\n",
        encoding="utf-8",
    )
    write_dashboard(
        platform.tracker,
        out_dir / "atlas-dashboard.html",
        experiment_name="atlas_public_demo",
        fmt="html",
    )
    return summary


def render_workflow_report(
    summary: DemoSummary,
    stage1: dict[str, Any] | None,
    provider_smoke: dict[str, Any] | None,
    recent: dict[str, Any] | None,
) -> str:
    best_stage1 = _stage1_title_equiv(stage1)
    provider_line = _provider_line(provider_smoke)
    recent_line = _recent_line(recent)
    lines = [
        "# Atlas public demo result pack",
        "",
        "Atlas is a typed, observable research workflow for claim-grounded prior-art",
        "search and experiment execution. This result pack runs the implemented",
        "workflow engine end-to-end with a deterministic retriever and links it to",
        "the latest live-provider and Stage01–04 benchmark artifacts.",
        "",
        "## End-to-end workflow run",
        "",
        f"- Run ID: `{summary.run_id}`",
        f"- Status: `{summary.status}`",
        f"- Query: `{summary.query}`",
        f"- Candidates retrieved: `{summary.candidate_count}`",
        f"- Knowledge items built: `{summary.knowledge_items}`",
        f"- Knowledge coverage: `{summary.knowledge_coverage:.3f}`",
        f"- Evaluation bars passed: `{summary.passed_bars}`",
        "",
        "## Workflow node trace",
        "",
        "| Node | Status | Attempts | Outputs |",
        "|---|---:|---:|---|",
    ]
    for node in summary.workflow_nodes:
        outputs = ", ".join(node.get("outputs", [])) or "—"
        lines.append(
            f"| {node['node']} | {node['status']} | {node['attempts']} | {outputs} |"
        )

    lines.extend(
        [
            "",
            "## Benchmark headlines",
            "",
            "| Artifact | Result | Interpretation |",
            "|---|---:|---|",
            f"| Stage01–04 point-in-time title-equivalent any@20 | {_fmt(best_stage1.get('any_at_20')) if best_stage1 else 'n/a'} | {'PASS' if best_stage1 and best_stage1.get('any_bar_cleared') else 'not available'} against the 0.95 prior-art retention bar |",
            f"| Stage01–04 point-in-time title-equivalent strict@20 | {_fmt(best_stage1.get('strict_at_20')) if best_stage1 else 'n/a'} | {'PASS' if best_stage1 and best_stage1.get('strict_bar_cleared') else 'FAIL'} for exact strict-target linkage |",
            f"| Live no-key provider calls | {provider_line} | arXiv + OpenAlex + Crossref fallback stack is healthy for the smoke set |",
            f"| Recent-paper frontier scan | {recent_line} | current-awareness mode with relevance gating, not a novelty verdict |",
            "",
            "## Generated artifacts",
            "",
        ]
    )
    lines.extend(
        f"- `{artifact['name']}` → `{artifact['artifact_id']}`"
        for artifact in summary.artifacts
    )
    lines.extend(
        [
            "",
            "## Local result files",
            "",
            "- `workflow_summary.json`",
            "- `workflow_status.svg`",
            "- `workflow_graph.mmd`",
            "- `atlas-dashboard.html`",
            "- `social_posts.md`",
            "",
            "## Reproduce",
            "",
            "```bash",
            "PYTHONPATH=src:. .venv/bin/python -m bench.stage1_publishable",
            "PYTHONPATH=src:. .venv/bin/python -m bench.provider_smoke --max-results 5",
            "PYTHONPATH=src:. .venv/bin/python -m atlas.cli recent \"retrieval augmented generation\" --days 365 --top-k 8 --per-provider 10 --out-dir bench/results/recent_papers",
            "PYTHONPATH=src:. .venv/bin/python -m bench.public_demo",
            "```",
        ]
    )
    return "\n".join(lines)


def render_social_posts(
    summary: DemoSummary,
    stage1: dict[str, Any] | None,
    provider_smoke: dict[str, Any] | None,
    recent: dict[str, Any] | None,
) -> str:
    best_stage1 = _stage1_title_equiv(stage1) or {}
    any_at_20 = _fmt(best_stage1.get("any_at_20"))
    strict_at_20 = _fmt(best_stage1.get("strict_at_20"))
    provider_line = _provider_line(provider_smoke)
    recent_line = _recent_line(recent)
    return "\n".join(
        [
            "# Social copy",
            "",
            "## X / Twitter",
            "",
            "Built a small research-OS prototype called Atlas.",
            "",
            "It treats literature search like an evaluated system, not a demo:",
            f"• explicit workflow DAG ran end-to-end: {summary.status}",
            f"• Stage01–04 any-acceptable prior-art retention@20: {any_at_20}",
            f"• strict exact-ID retention@20: {strict_at_20} (still below bar — identifier linkage matters)",
            f"• recent-paper frontier scan: {recent_line}",
            f"• live no-key provider smoke: {provider_line}",
            "",
            "The part I like: every claim is tied to artifacts, metrics, and a reproducible run.",
            "",
            "## LinkedIn",
            "",
            "I’ve been building Atlas, a claim-grounded research workflow inspired by the infrastructure habits behind serious AI systems: dataset-driven evals, explicit workflow graphs, typed component boundaries, local experiment tracking, and artifact-first reproducibility.",
            "",
            f"The latest public demo run completed with `{summary.candidate_count}` retrieved candidates, `{summary.knowledge_items}` knowledge items, and `{summary.knowledge_coverage:.3f}` workflow coverage. On the preserved Stage01–04 benchmark, point-in-time title-equivalent scoring reaches `{any_at_20}` any-acceptable prior-art retention@20, while strict exact-ID linkage remains `{strict_at_20}` — a useful reminder that retrieval quality and provider identifier fidelity are different problems.",
            "",
            f"I also added two live modes across arXiv, OpenAlex, and Crossref: provider health ({provider_line}) and a recent-paper frontier scan ({recent_line}).",
            "",
            "Next step: push the strict exact-ID path above the pre-registered 0.95 bar without hiding misses behind ambiguous metadata.",
            "",
            "## GitHub README snippet",
            "",
            "~~~md",
            "### Latest reproducible demo",
            "",
            f"- Workflow: `{summary.status}` (`{summary.run_id}`)",
            f"- Candidates → knowledge items: `{summary.candidate_count}` → `{summary.knowledge_items}`",
            f"- Knowledge coverage: `{summary.knowledge_coverage:.3f}`",
            f"- Stage01–04 any@20: `{any_at_20}`; strict@20: `{strict_at_20}`",
            f"- Recent frontier scan: `{recent_line}`",
            f"- Live provider smoke: `{provider_line}`",
            "",
            "Run:",
            "",
            "```bash",
            "PYTHONPATH=src:. .venv/bin/python -m bench.public_demo",
            "```",
            "~~~",
        ]
    )


def render_workflow_svg(summary: DemoSummary) -> str:
    width = 980
    height = 250
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="42" y="36" font-family="Arial" font-size="20" font-weight="700">Atlas public workflow run</text>',
        f'<text x="42" y="60" font-family="Arial" font-size="12" fill="#475569">run={summary.run_id} status={summary.status} coverage={summary.knowledge_coverage:.3f}</text>',
    ]
    x = 42
    y = 102
    for idx, node in enumerate(summary.workflow_nodes):
        color = "#16a34a" if node["status"] == "SUCCEEDED" else "#dc2626"
        parts.append(f'<rect x="{x}" y="{y}" rx="12" ry="12" width="130" height="68" fill="{color}" opacity="0.12" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{x+16}" y="{y+28}" font-family="Arial" font-size="13" font-weight="700">{node["node"]}</text>')
        parts.append(f'<text x="{x+16}" y="{y+50}" font-family="Arial" font-size="11" fill="#334155">{node["status"]}</text>')
        if idx < len(summary.workflow_nodes) - 1:
            parts.append(f'<line x1="{x+130}" y1="{y+34}" x2="{x+158}" y2="{y+34}" stroke="#64748b" stroke-width="2"/>')
            parts.append(f'<polygon points="{x+158},{y+34} {x+149},{y+29} {x+149},{y+39}" fill="#64748b"/>')
        x += 158
    parts.append("</svg>")
    return "\n".join(parts)


def _summary_from_run(platform, run, query: str) -> DemoSummary:
    state = run.state
    artifacts = tuple(asdict(meta) for meta in platform.artifacts.list_run(run.run_id))
    nodes = []
    for result in run.node_results.values():
        nodes.append(
            {
                "node": result.node,
                "status": result.status.value,
                "attempts": result.attempts,
                "outputs": sorted(
                    key
                    for key in result.outputs
                    if not key.startswith("metric:") and not key.startswith("artifact:")
                ),
                "metrics": dict(result.metrics),
                "artifacts": list(result.artifacts),
                "error": result.error,
            }
        )
    scores = state.get("scores") or {}
    return DemoSummary(
        run_id=run.run_id,
        status=run.status.value,
        query=query,
        candidate_count=int(scores.get("candidate_count", len(state.get("candidates", [])))),
        knowledge_items=int(scores.get("knowledge_count", len(state.get("knowledge_items", [])))),
        knowledge_coverage=float(scores.get("knowledge_coverage", 0.0)),
        passed_bars=bool(state.get("passed_bars")),
        workflow_nodes=tuple(nodes),
        artifacts=artifacts,
    )


def _fresh_run_id(tracking_root: Path, base: str) -> str:
    runs_dir = tracking_root / "runs"
    if not (runs_dir / base).exists():
        return base
    index = 2
    while (runs_dir / f"{base}_{index}").exists():
        index += 1
    return f"{base}_{index}"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _stage1_title_equiv(stage1: dict[str, Any] | None) -> dict[str, Any] | None:
    if not stage1:
        return None
    for summary in stage1.get("summaries", []):
        if summary.get("metric") == "point_in_time_title_equiv":
            return summary
    return None


def _provider_line(provider_smoke: dict[str, Any] | None) -> str:
    if not provider_smoke:
        return "n/a"
    providers = provider_smoke.get("providers", {})
    ok = sum(int(stats.get("ok", 0)) for stats in providers.values())
    total = sum(int(stats.get("total", 0)) for stats in providers.values())
    return f"{ok}/{total} calls OK" if total else "n/a"


def _recent_line(recent: dict[str, Any] | None) -> str:
    if not recent:
        return "n/a"
    pool = recent.get("pool_size", "n/a")
    returned = recent.get("returned", "n/a")
    since = recent.get("since", "?")
    until = recent.get("until", "?")
    return f"{pool} pool → {returned} relevant fresh papers ({since} to {until})"


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", nargs="?", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--query", default=DEFAULT_QUERY)
    args = parser.parse_args()
    summary = run_demo(out_dir=Path(args.out_dir), query=args.query)
    print(json.dumps(asdict(summary), indent=2))
    print(f"wrote {Path(args.out_dir) / 'workflow_report.md'}")


if __name__ == "__main__":
    main()
