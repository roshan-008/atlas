"""PyTorch-Lightning-style separation of research logic from infrastructure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from atlas.core.experiments import FileExperimentTracker


class ResearchModule(Protocol):
    """Minimal training/evaluation lifecycle contract."""

    name: str

    def setup(self) -> None:
        """Prepare data/model state."""

    def train_step(self, batch: Any, step: int) -> Mapping[str, float]:
        """Run one training/research step and return metrics."""

    def validate(self) -> Mapping[str, float]:
        """Return validation metrics."""


@dataclass(slots=True)
class Trainer:
    """Infrastructure loop kept separate from user research code."""

    tracker: FileExperimentTracker
    max_steps: int
    run_id: str
    log_every: int = 1
    batches: tuple[Any, ...] = field(default_factory=tuple)

    def fit(self, module: ResearchModule) -> Mapping[str, float]:
        module.setup()
        metrics: dict[str, float] = {}
        batches = self.batches or tuple(range(self.max_steps))
        for step in range(self.max_steps):
            batch = batches[step % len(batches)]
            metrics.update(module.train_step(batch, step))
            if step % self.log_every == 0:
                self.tracker.log_metrics(self.run_id, metrics, step=step)
        validation = dict(module.validate())
        self.tracker.log_metrics(self.run_id, validation, step=self.max_steps)
        return validation

