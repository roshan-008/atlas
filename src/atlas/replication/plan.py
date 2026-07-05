"""Experiment graph generation for replication workflows."""

from __future__ import annotations

import hashlib

from atlas.replication.schema import ExperimentGraph, ExperimentNode, ReplicationTarget


def build_experiment_graph(target: ReplicationTarget) -> ExperimentGraph:
    graph_id = "replication_" + hashlib.sha256(target.paper_id.encode()).hexdigest()[:12]
    nodes: list[ExperimentNode] = [
        ExperimentNode(
            "extract",
            "Extract replication contract",
            "parse paper assumptions, datasets, metrics and code hints",
            outputs=("target",),
        ),
        ExperimentNode(
            "environment",
            "Prepare execution environment",
            "resolve implementation, dependencies and deterministic seeds",
            depends_on=("extract",),
            inputs={"implementation_hints": [hint.value for hint in target.implementation_hints]},
            outputs=("environment_receipt",),
            success_criteria="environment_receipt.resolved == true",
        ),
    ]
    dataset_nodes = []
    for index, dataset in enumerate(target.datasets or ()):
        node_id = f"dataset_{index + 1}"
        dataset_nodes.append(node_id)
        nodes.append(
            ExperimentNode(
                node_id,
                f"Prepare {dataset.name}",
                "download/validate dataset checksum and split contract",
                depends_on=("environment",),
                inputs={"dataset": dataset.name, "split": dataset.split},
                outputs=(f"{node_id}_receipt",),
                success_criteria=f"{node_id}_receipt.validated == true",
            )
        )
    deps = tuple(dataset_nodes or ("environment",))
    nodes.extend(
        [
            ExperimentNode(
                "baseline",
                "Baseline reproduction",
                "run author/baseline configuration before changing anything",
                depends_on=deps,
                outputs=("baseline_metrics",),
            ),
            ExperimentNode(
                "replication",
                "Replication run",
                "run target configuration across declared seeds",
                depends_on=("baseline",),
                inputs={"reported_metrics": [metric.name for metric in target.metrics]},
                outputs=("observed_metrics",),
            ),
            ExperimentNode(
                "statistics",
                "Statistical comparison",
                "compare reproduced metrics against paper values and tolerance",
                depends_on=("replication",),
                outputs=("metric_comparisons",),
            ),
            ExperimentNode(
                "deviation_analysis",
                "Deviation analysis",
                "explain gaps using dataset, implementation, metric and stochasticity checks",
                depends_on=("statistics",),
                outputs=("deviation_report",),
            ),
            ExperimentNode(
                "hypothesis_tree",
                "Follow-up hypothesis tree",
                "turn deviations and reproduced claims into next experiments",
                depends_on=("deviation_analysis",),
                outputs=("followup_hypotheses",),
            ),
        ]
    )
    return ExperimentGraph(graph_id, tuple(nodes))
