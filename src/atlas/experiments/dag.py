"""Experiment DAG semantics.

Atlas uses graphs only where edges are the natural object: workflows,
dependencies and conditional experiment branches. Experiment metrics remain
tables; paper text remains documents; embeddings remain vectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping


NodeKind = Literal["dataset", "model", "training", "evaluation", "analysis", "report", "decision"]


@dataclass(frozen=True, slots=True)
class ExperimentDAGNode:
    node_id: str
    kind: NodeKind
    name: str
    action: str
    depends_on: tuple[str, ...] = ()
    resources: Mapping[str, float] = field(default_factory=dict)
    expected_outputs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ConditionalEdge:
    source: str
    target: str
    outcome: Literal["success", "failure", "inconclusive", "always"] = "always"
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ExperimentDAG:
    dag_id: str
    nodes: tuple[ExperimentDAGNode, ...]
    conditional_edges: tuple[ConditionalEdge, ...] = ()

    def node_map(self) -> dict[str, ExperimentDAGNode]:
        return {node.node_id: node for node in self.nodes}

    def validate(self) -> None:
        mapping = self.node_map()
        if len(mapping) != len(self.nodes):
            raise ValueError("experiment DAG node IDs must be unique")
        for node in self.nodes:
            for dep in node.depends_on:
                if dep not in mapping:
                    raise ValueError(f"node {node.node_id!r} depends on unknown node {dep!r}")
        for edge in self.conditional_edges:
            if edge.source not in mapping:
                raise ValueError(f"conditional edge has unknown source {edge.source!r}")
            if edge.target not in mapping:
                raise ValueError(f"conditional edge has unknown target {edge.target!r}")
        self.topological_order()

    def topological_order(self) -> tuple[str, ...]:
        mapping = self.node_map()
        incoming = {node_id: set(node.depends_on) for node_id, node in mapping.items()}
        outgoing: dict[str, set[str]] = {node_id: set() for node_id in mapping}
        for node in self.nodes:
            for dep in node.depends_on:
                outgoing[dep].add(node.node_id)
        ready = sorted(node_id for node_id, deps in incoming.items() if not deps)
        order: list[str] = []
        while ready:
            node_id = ready.pop(0)
            order.append(node_id)
            for child in sorted(outgoing[node_id]):
                incoming[child].remove(node_id)
                if not incoming[child]:
                    ready.append(child)
            ready.sort()
        if len(order) != len(mapping):
            raise ValueError("experiment DAG contains a cycle")
        return tuple(order)

    def ready_nodes(self, completed: set[str]) -> tuple[str, ...]:
        mapping = self.node_map()
        return tuple(
            node_id
            for node_id in self.topological_order()
            if node_id not in completed
            and all(dep in completed for dep in mapping[node_id].depends_on)
        )

    def route_after(self, source: str, outcome: Literal["success", "failure", "inconclusive"]) -> tuple[str, ...]:
        return tuple(
            edge.target
            for edge in self.conditional_edges
            if edge.source == source and edge.outcome in ("always", outcome)
        )

    def resource_totals(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for node in self.nodes:
            for key, value in node.resources.items():
                totals[key] = totals.get(key, 0.0) + float(value)
        return totals

    def render_mermaid(self) -> str:
        lines = ["flowchart TD"]
        for node in self.nodes:
            label = f"{node.node_id}\\n{node.kind}: {node.name}"
            lines.append(f'  {node.node_id}["{label}"]')
            for dep in node.depends_on:
                lines.append(f"  {dep} --> {node.node_id}")
        for edge in self.conditional_edges:
            label = edge.outcome if edge.outcome != "always" else ""
            arrow = f" -- {label} --> " if label else " --> "
            lines.append(f"  {edge.source}{arrow}{edge.target}")
        return "\n".join(lines)


def build_research_experiment_dag(
    *,
    dag_id: str,
    include_ablation: bool = True,
    include_rerun_branch: bool = True,
) -> ExperimentDAG:
    nodes = [
        ExperimentDAGNode("dataset", "dataset", "Prepare dataset", "validate dataset hash/splits", resources={"cpu_hours": 0.5}),
        ExperimentDAGNode("model", "model", "Prepare model", "resolve implementation and config", resources={"cpu_hours": 0.5}),
        ExperimentDAGNode("baseline", "training", "Run baseline", "reproduce baseline metrics", depends_on=("dataset", "model"), resources={"gpu_hours": 1.0}, expected_outputs=("baseline_metrics",)),
        ExperimentDAGNode("target", "training", "Run target", "run target experiment", depends_on=("baseline",), resources={"gpu_hours": 2.0}, expected_outputs=("target_metrics",)),
        ExperimentDAGNode("analysis", "analysis", "Statistical analysis", "compute CIs/effect sizes/deviation report", depends_on=("target",), expected_outputs=("analysis_report",)),
    ]
    edges = [
        ConditionalEdge("analysis", "report", "success", "validated result can be reported"),
        ConditionalEdge("analysis", "rerun", "inconclusive", "underpowered result requires rerun"),
    ]
    if include_ablation:
        nodes.append(
            ExperimentDAGNode(
                "ablation",
                "training",
                "Run ablations",
                "isolate dataset/model/hyperparameter causes",
                depends_on=("analysis",),
                resources={"gpu_hours": 2.0},
                expected_outputs=("ablation_metrics",),
            )
        )
        edges.append(ConditionalEdge("analysis", "ablation", "failure", "deviation needs causal isolation"))
    if include_rerun_branch:
        nodes.append(
            ExperimentDAGNode(
                "rerun",
                "training",
                "Increase seeds",
                "rerun with more seeds/power",
                depends_on=("analysis",),
                resources={"gpu_hours": 1.5},
                expected_outputs=("rerun_metrics",),
            )
        )
    nodes.append(
        ExperimentDAGNode(
            "report",
            "report",
            "Write research report",
            "render reproducible report with artifacts",
            depends_on=("analysis",),
            expected_outputs=("final_report",),
        )
    )
    dag = ExperimentDAG(dag_id, tuple(nodes), tuple(edges))
    dag.validate()
    return dag
