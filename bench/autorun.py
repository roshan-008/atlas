"""Autonomous end-to-end Atlas run: proposal in, executed result out, no hand-holding.

Atlas normally has a deliberate *human* approval gate between planning (Stage 5)
and execution (Stage 7-8) — that gate is a feature, not an oversight. This
module is the autonomous counterpart: it runs the whole pipeline unattended and
**auto-approves** every branch, recording the auto-approval explicitly in the
event log so the audit trail stays honest (Law 4). Use it for demos, CI, and
"just run the thing"; use the staged CLI when a human should actually approve.

It also emits `graph.json` — the mission -> claim -> branch -> evidence ->
result graph — which the visual UI renders.

    PYTHONPATH=src:. .venv/bin/python -m bench.autorun PROPOSAL.md --data-dir DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from atlas.execution.engine import execute_mission
from atlas.execution.subprocess_runner import SubprocessRunner
from atlas.kernel.event_store import EventStore
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import (
    Branch,
    Claim,
    ClaimStatus,
    DatasetRef,
    DockerSpec,
    Evidence,
    ExperimentSpec,
    MetricSpec,
    Mission,
    RunResult,
    SmokeSpec,
)
from atlas.kernel.state_machine import current_status
from atlas.kernel.store import Store
from atlas.orchestrator import run_approve, run_propose, run_tree
from atlas.tree.final_report import render_final_report

EXAMPLE_EXPERIMENT = Path(__file__).resolve().parent / "example_experiment.py"


def _rule(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72, flush=True)


def _emit_graph(mission_id: str, store: Store, events: EventStore, results, out: Path) -> dict:
    claims = [o for o in store.list(Claim) if isinstance(o, Claim) and o.mission_id == mission_id]
    branches = [o for o in store.list(Branch) if isinstance(o, Branch) and o.mission_id == mission_id]
    evidence = [o for o in store.list(Evidence) if isinstance(o, Evidence)]
    result_by_branch = {r.branch_id: r for r in results}
    nodes, edges = [], []
    nodes.append({"id": mission_id, "type": "mission", "label": "proposal", "status": "REPORTED"})
    for c in claims:
        st = current_status(c.claim_id, mission_id, ClaimStatus.PROPOSED, events).value
        nodes.append({"id": c.claim_id, "type": "claim", "label": c.atom_text, "status": st})
        edges.append({"from": mission_id, "to": c.claim_id})
    for b in branches:
        st = current_status(b.branch_id, mission_id, b.status, events).value
        r: RunResult | None = result_by_branch.get(b.branch_id)
        nodes.append({
            "id": b.branch_id, "type": "branch", "label": b.hypothesis, "status": st,
            "result": (r.status.value if r else None),
            "cost_usd": (round(r.cost_usd, 4) if r else None),
            "evidence_spans": (len(r.artifact_span_ids) if r else 0),
        })
        # link a branch to the claim it was generated from (shared evidence basis)
        for c in claims:
            if any(sp in b.evidence_basis for e in evidence if e.claim_id == c.claim_id for sp in e.span_ids):
                edges.append({"from": c.claim_id, "to": b.branch_id})
    graph = {"mission_id": mission_id, "nodes": nodes, "edges": edges}
    out.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    return graph


def main() -> None:
    ap = argparse.ArgumentParser(description="Autonomous end-to-end Atlas run")
    ap.add_argument("proposal", type=Path)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--experiment", type=Path, default=EXAMPLE_EXPERIMENT)
    ap.add_argument("--date-cap", default=None)
    ap.add_argument("--budget", type=float, default=10.0)
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(args.data_dir / "atlas.db")
    events = EventStore(args.data_dir / "events.jsonl")
    fact = FactStore(store, events)

    _rule("STAGES 1-4 — decompose, ground, retrieve, review, report (LLM + live retrieval)")
    artifacts = run_propose(str(args.proposal), store, fact, events, date_cap=args.date_cap)
    mission_id = artifacts.mission.mission_id
    print(artifacts.report.render_markdown())
    print(f"\nMission: {mission_id}")

    _rule("STAGE 5 — build research tree (deterministic: one branch per grounded claim)")
    tree = run_tree(mission_id, store, events)
    print(tree.render_markdown())
    branches = [b for b in store.list(Branch) if isinstance(b, Branch) and b.mission_id == mission_id]
    if not branches:
        print("No grounded claims produced branches; nothing to execute.")
        _emit_graph(mission_id, store, events, [], args.data_dir / "graph.json")
        store.close()
        return

    _rule(f"STAGE 6 — AUTONOMOUS auto-approval of {len(branches)} branch(es) (logged as auto)")
    run_approve(mission_id, store, events, {b.branch_id for b in branches})
    for b in branches:
        print(f"  auto-approved {b.branch_id}: {b.hypothesis[:70]}")

    _rule("STAGE 7 — auto-register a pre-registered ExperimentSpec per branch (Law 7)")
    for b in branches:
        spec = ExperimentSpec(
            branch_id=b.branch_id, hypothesis=b.hypothesis,
            image=DockerSpec(image="python:3.11", python_version="3.11"),
            dataset=DatasetRef(uri="synthetic://clustered-16d", sha256="b" * 64),
            entrypoint=f"{sys.executable} {args.experiment.resolve()}",
            seeds=[1, 2, 3], max_steps=50,
            metrics=[MetricSpec(name="score", direction="maximize")],
            success_criteria="score.mean > 0.5",
            plausibility_bounds={"score": (0.0, 1.0)}, budget_usd=5.0, gpu="local",
            smoke=SmokeSpec(), baseline=None,
        )
        store.put(spec)
        print(f"  registered spec for {b.branch_id}: criteria={spec.success_criteria!r}")

    _rule("STAGE 8 — execute (smoke gate -> full run -> success check -> evidence write-back)")
    (args.data_dir / "ws").mkdir(exist_ok=True)
    results = execute_mission(
        mission_id, store, fact, events, SubprocessRunner(),
        args.data_dir / "ws", mission_budget_usd=args.budget,
    )
    for r in results:
        print(f"  {r.branch_id}: {r.status.value}  cost=${r.cost_usd:.4f}  "
              f"evidence_spans={len(r.artifact_span_ids)}")

    _rule("FINAL REPORT")
    print(render_final_report(mission_id, branches, results))
    graph = _emit_graph(mission_id, store, events, results, args.data_dir / "graph.json")
    print(f"\nGraph written: {args.data_dir / 'graph.json'} "
          f"({len(graph['nodes'])} nodes, {len(graph['edges'])} edges)")
    store.close()


if __name__ == "__main__":
    main()
