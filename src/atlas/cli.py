"""Atlas CLI: proposal → tree → human approval → verified execution."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import typer
from rich.console import Console

from atlas.eval.run_eval import load_eval, render_table, score_eval
from atlas.eval.harness import BenchmarkSuite, Prediction
from atlas.execution.local_runner import DockerLocalRunner
from atlas.execution.spec import load_spec
from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import Branch, ExperimentSpec, Mission, MissionStatus, RunResult
from atlas.kernel.state_machine import current_status
from atlas.kernel.store import Store
from atlas.orchestrator import run_approve, run_execution, run_propose, run_tree
from atlas.platform import create_platform
from atlas.replication.report import render_markdown as render_replication_markdown
from atlas.replication.workflow import replicate_paper
from atlas.retrieval.find import find_prior_art
from atlas.retrieval.recent import discover_recent_papers, render_recent_report, write_recent_artifacts
from atlas.tree.final_report import render_final_report
from atlas.dashboard import write_dashboard

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()

_DEFAULT_DATA_DIR = Path.home() / ".atlas"


@contextmanager
def _kernel(data_dir: Path) -> Iterator[tuple[Store, EventStore, FactStore]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(data_dir / "atlas.db")
    events = EventStore(data_dir / "events.jsonl")
    try:
        yield store, events, FactStore(store, events)
    finally:
        store.close()


@app.callback()
def _main() -> None:
    """Atlas: proposal-to-verified-result research pipeline."""


@app.command()
def propose(
    proposal: Path = typer.Argument(..., exists=True, help="Proposal markdown/PDF"),
    data_dir: Path = typer.Option(_DEFAULT_DATA_DIR, help="Mission database directory"),
    date_cap: str | None = typer.Option(
        None, help="ISO date cap for retro-novelty evaluation"
    ),
) -> None:
    """Run Stages 1–4: proposal → scope-honest novelty report."""
    with _kernel(data_dir) as (store, events, fact_store):
        artifacts = run_propose(
            str(proposal), store, fact_store, events, date_cap=date_cap
        )
        markdown = artifacts.report.render_markdown()
        report_dir = data_dir / "reports"
        report_dir.mkdir(exist_ok=True)
        (report_dir / f"{artifacts.mission.mission_id}.novelty.md").write_text(
            markdown, encoding="utf-8"
        )
        console.print(markdown)
        console.print(f"\n[bold]Mission ID:[/bold] {artifacts.mission.mission_id}")


@app.command()
def tree(
    mission_id: str,
    data_dir: Path = typer.Option(_DEFAULT_DATA_DIR),
) -> None:
    """Stage 5: deterministically build or display the research tree."""
    with _kernel(data_dir) as (store, events, _):
        research_tree = run_tree(mission_id, store, events)
        console.print(research_tree.render_markdown())


@app.command()
def approve(
    mission_id: str,
    branch: list[str] | None = typer.Option(
        None, "--branch", help="Branch to approve; repeat option. Default: all."
    ),
    data_dir: Path = typer.Option(_DEFAULT_DATA_DIR),
) -> None:
    """Stage 6: explicit human approval gate. Never implicit."""
    with _kernel(data_dir) as (store, events, _):
        research_tree = run_approve(
            mission_id, store, events, set(branch) if branch else None
        )
        console.print(research_tree.render_markdown())


@app.command("register-spec")
def register_spec(
    spec_file: Path = typer.Argument(..., exists=True),
    data_dir: Path = typer.Option(_DEFAULT_DATA_DIR),
) -> None:
    """Register an immutable, pre-approved ExperimentSpec JSON contract."""
    spec = load_spec(spec_file)
    with _kernel(data_dir) as (store, _, _fact_store):
        branch = store.get(spec.branch_id)
        if not isinstance(branch, Branch):
            raise typer.BadParameter(f"unknown branch {spec.branch_id!r}")
        if branch.hypothesis != spec.hypothesis:
            raise typer.BadParameter("spec hypothesis differs from branch hypothesis")
        store.put(spec)
        console.print(f"Registered spec for [bold]{spec.branch_id}[/bold]")


@app.command("run")
def run_mission_cmd(
    mission_id: str,
    budget: float = typer.Option(..., min=0.01, help="Hard mission cap in USD"),
    workspace: Path = typer.Option(Path.cwd(), exists=True, file_okay=False),
    backend: str = typer.Option("docker", help="docker (Modal uses injected client API)"),
    data_dir: Path = typer.Option(_DEFAULT_DATA_DIR),
) -> None:
    """Stages 7–8: smoke, baseline, full execution and evidence write-back."""
    if backend != "docker":
        raise typer.BadParameter(
            "CLI currently accepts docker; ModalRunner is available as an injected SDK adapter"
        )
    with _kernel(data_dir) as (store, events, fact_store):
        results = run_execution(
            mission_id,
            store,
            fact_store,
            events,
            DockerLocalRunner(),
            workspace,
            mission_budget_usd=budget,
        )
        branches = [
            item
            for item in store.list(Branch)
            if isinstance(item, Branch) and item.mission_id == mission_id
        ]
        markdown = render_final_report(mission_id, branches, results)
        report_dir = data_dir / "reports"
        report_dir.mkdir(exist_ok=True)
        (report_dir / f"{mission_id}.final.md").write_text(markdown, encoding="utf-8")
        console.print(markdown)


@app.command("find")
def find_cmd(
    description: str,
    top_k: int = typer.Option(10, min=1, max=100),
    date_cap: str | None = typer.Option(None),
    data_dir: Path = typer.Option(_DEFAULT_DATA_DIR),
) -> None:
    """Find prior art with query, hop, graph and similarity receipts."""
    report = find_prior_art(
        description,
        data_dir / "http_cache",
        top_k=top_k,
        before=date_cap,
    )
    console.print(
        f"Pool: {report.pool_size}; drill failures: {report.drill_failures}; "
        f"queries: {len(report.queries)}; snowball added: {report.snowball_added}"
    )
    if report.mined_names:
        console.print(f"Mined names: {', '.join(report.mined_names)}")
    for ranked in report.results:
        candidate = ranked.candidate
        console.print(
            f"{ranked.rank:>2}. [bold]{candidate.title}[/bold]\n"
            f"    id={candidate.arxiv_key() or candidate.paper_id} "
            f"source={candidate.source} score={ranked.score:.3f} "
            f"in_degree={ranked.in_degree} sim={ranked.similarity:.3f} "
            f"cited_by={ranked.cited_by}"
        )


@app.command("recent")
def recent_cmd(
    query: str,
    days: int = typer.Option(30, min=1, max=365, help="Freshness window"),
    top_k: int = typer.Option(10, min=1, max=50),
    per_provider: int = typer.Option(20, min=1, max=100),
    out_dir: Path | None = typer.Option(
        None,
        help="Optional directory for JSON/Markdown/SVG recent-literature artifacts",
    ),
) -> None:
    """Find recent papers, not prior art: current frontier scan."""
    report = discover_recent_papers(
        query,
        days=days,
        top_k=top_k,
        per_provider=per_provider,
    )
    markdown = render_recent_report(report)
    console.print(markdown)
    if out_dir is not None:
        write_recent_artifacts(report, out_dir)
        console.print(f"\nWrote recent-literature artifacts: {out_dir}")


@app.command("replicate")
def replicate_cmd(
    paper: Path = typer.Argument(..., exists=True, help="Paper text/markdown to replicate"),
    observed: Path | None = typer.Option(
        None,
        exists=True,
        help="Optional observed metrics JSON: {metrics:[{name,value,std,n}]}",
    ),
    out_dir: Path | None = typer.Option(
        None,
        help="Optional output directory for replication artifacts",
    ),
    proxy_run: bool = typer.Option(
        False,
        help="Generate deterministic proxy-smoke observed metrics when no observed JSON is supplied",
    ),
) -> None:
    """Paper → assumptions/datasets/metrics → experiment DAG → replication report."""
    report = replicate_paper(
        paper,
        observed_path=observed,
        out_dir=out_dir,
        proxy_run=proxy_run,
    )
    console.print(render_replication_markdown(report))
    if out_dir is not None:
        console.print(f"\nWrote replication artifacts: {out_dir}")


@app.command("eval")
def eval_cmd(
    evaluation_file: Path = typer.Argument(..., exists=True),
) -> None:
    """Score a contamination-tagged three-condition RetroNovelty artifact."""
    cases, rows = load_eval(evaluation_file)
    scores = score_eval(cases, rows)
    console.print(render_table(scores))
    dataset = scores["dataset"]
    console.print(
        f"\nclean={dataset['clean_cases']}/{dataset['cases']} "
        f"controls={dataset['controls']} "
        f"protocol_valid={dataset['contamination_protocol_valid']}"
    )


@app.command("log")
def log_cmd(
    mission_id: str,
    data_dir: Path = typer.Option(_DEFAULT_DATA_DIR),
) -> None:
    """Print the mission audit trail. This is not LLM-reasoning replay."""
    events = EventStore(data_dir / "events.jsonl")
    for event in events.read_mission(mission_id):
        console.print_json(json.dumps(asdict(event)))


@app.command()
def status(data_dir: Path = typer.Option(_DEFAULT_DATA_DIR)) -> None:
    """Show mission lifecycle, observed costs, and gate scorecards."""
    with _kernel(data_dir) as (store, events, _):
        missions = [item for item in store.list(Mission) if isinstance(item, Mission)]
        results = [item for item in store.list(RunResult) if isinstance(item, RunResult)]
        for mission in missions:
            lifecycle = current_status(
                mission.mission_id,
                mission.mission_id,
                MissionStatus.INTAKE,
                events,
            )
            mission_branches = {
                branch.branch_id
                for branch in store.list(Branch)
                if isinstance(branch, Branch) and branch.mission_id == mission.mission_id
            }
            cost = sum(
                result.cost_usd
                for result in results
                if result.branch_id in mission_branches
            )
            console.print(
                f"{mission.mission_id}  {lifecycle.value:<12}  cost=${cost:.4f}"
            )
        scorecard: dict[str, int] = {}
        for event in events.read_all():
            if event.event_type == "GateRejected":
                agent = str(event.payload.get("agent", "unknown"))
                scorecard[agent] = scorecard.get(agent, 0) + 1
        if scorecard:
            console.print("\nGate rejections by agent:")
            for agent, count in sorted(scorecard.items()):
                console.print(f"- {agent}: {count}")


@app.command("architecture")
def architecture_cmd(
    config: Path | None = typer.Option(None, exists=True, help="Optional Atlas config"),
    data_dir: Path | None = typer.Option(None, help="Override data directory"),
) -> None:
    """Print the implemented platform architecture and workflow graph."""
    platform = create_platform(config, data_dir=data_dir)
    console.print(platform.describe_markdown())
    console.print("\n## Mermaid workflow\n")
    console.print("```mermaid")
    console.print(platform.workflow_engine().render_mermaid())
    console.print("```")


@app.command("workflow-run")
def workflow_run_cmd(
    query: str = typer.Argument(..., help="Research query/request"),
    config: Path | None = typer.Option(None, exists=True, help="Optional Atlas config"),
    data_dir: Path | None = typer.Option(None, help="Override data directory"),
    run_id: str | None = typer.Option(None, help="Optional deterministic run id"),
) -> None:
    """Run the explicit API/CLI/UI → workflow → engines pipeline."""
    platform = create_platform(config, data_dir=data_dir)
    run = platform.run_workflow({"query": query}, run_id=run_id)
    console.print_json(
        json.dumps(
            {
                "run_id": run.run_id,
                "status": run.status.value,
                "state_keys": sorted(run.state),
                "artifact": run.state.get("final_artifact_id"),
            }
        )
    )


@app.command("dashboard")
def dashboard_cmd(
    output: Path = typer.Option(Path("atlas-dashboard.html"), help="Dashboard output path"),
    data_dir: Path = typer.Option(_DEFAULT_DATA_DIR),
    fmt: str = typer.Option("html", help="html or markdown"),
    experiment_name: str | None = typer.Option(None),
) -> None:
    """Generate a local W&B-style run comparison dashboard."""
    platform = create_platform(data_dir=data_dir)
    path = write_dashboard(
        platform.tracker,
        output,
        experiment_name=experiment_name,
        fmt=fmt,
    )
    console.print(f"Wrote dashboard: {path}")


@app.command("eval-suite")
def eval_suite_cmd(
    suite_file: Path = typer.Argument(..., exists=True),
    predictions_file: Path = typer.Argument(..., exists=True),
) -> None:
    """Score an OpenAI-Evals/OpenCompass-style benchmark suite."""
    suite = BenchmarkSuite.load(suite_file)
    payload = json.loads(predictions_file.read_text(encoding="utf-8"))
    predictions = [
        Prediction(
            case_id=item["case_id"],
            output=item.get("output", {}),
            metadata=item.get("metadata", {}),
        )
        for item in payload.get("predictions", payload if isinstance(payload, list) else [])
    ]
    report = suite.score(predictions)
    console.print(report.render_markdown())


@app.command("index-build")
def index_build_cmd(
    snapshot: Path = typer.Argument(..., exists=True, help="arXiv metadata snapshot (JSONL)"),
    out_dir: Path = typer.Option(Path(".atlas/index"), help="Index output directory"),
    categories: str = typer.Option(
        "", help="Comma-separated arXiv category prefixes to keep (e.g. 'cs.LG,cs.CL')"
    ),
    limit: int | None = typer.Option(None, help="Max records to index"),
) -> None:
    """Build the local semantic index from an arXiv metadata snapshot."""
    from atlas.index import build_index, iter_arxiv_snapshot

    prefixes = tuple(c.strip() for c in categories.split(",") if c.strip())
    records = iter_arxiv_snapshot(snapshot, categories=prefixes, limit=limit)
    index = build_index(records, out_dir)
    console.print(f"Indexed {len(index.records)} papers -> {out_dir}")


@app.command("index-search")
def index_search_cmd(
    query: str,
    index_dir: Path = typer.Option(Path(".atlas/index"), exists=True),
    top_k: int = typer.Option(10, min=1, max=100),
    date_cap: str | None = typer.Option(None, help="Point-in-time cap (ISO date)"),
) -> None:
    """Semantic search against the local index (offline, reproducible)."""
    from atlas.index import LocalIndex

    index = LocalIndex.load(index_dir)
    for rank, (record, score) in enumerate(
        index.search(query, top_k=top_k, before=date_cap), 1
    ):
        console.print(
            f"{rank:>2}. [bold]{record.title}[/bold]\n"
            f"    id={record.paper_id} published={record.published} sim={score:.3f}"
        )


if __name__ == "__main__":
    app()
