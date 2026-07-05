"""Experiment infrastructure for Atlas.

Natural representations:

* dependency/workflow relationships: DAGs;
* metrics and runs: table-like registry rows;
* compute scheduling: priority queue/list;
* statistical validation: arrays and scalar summaries.
"""

from atlas.experiments.ablation import AblationPlan, generate_ablation_plan
from atlas.experiments.compute import ComputeBudget, plan_compute
from atlas.experiments.registry import ExperimentRegistry

__all__ = [
    "AblationPlan",
    "ComputeBudget",
    "ExperimentRegistry",
    "generate_ablation_plan",
    "plan_compute",
]
