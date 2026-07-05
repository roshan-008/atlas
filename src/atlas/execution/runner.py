"""Runner interface shared by Docker-local, Modal, and test backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from atlas.kernel.objects import ExperimentSpec


@dataclass(frozen=True, slots=True)
class RawRun:
    run_id: str
    metric_series: dict[str, tuple[float, ...]] = field(default_factory=dict)
    logs: str = ""
    artifacts: dict[str, str] = field(default_factory=dict)
    cost_usd: float = 0.0
    exit_code: int = 0
    infra_error: str | None = None


class Runner(Protocol):
    def run(
        self,
        spec: ExperimentSpec,
        workspace: Path,
        *,
        tier: Literal["smoke", "baseline", "full"],
        budget_remaining_usd: float,
    ) -> RawRun: ...
