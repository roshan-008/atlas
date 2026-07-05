"""Ray-style task orchestration interfaces.

Atlas can run locally today and scale out later without changing workflow
nodes. A Ray adapter can implement TaskBackend; LocalTaskBackend is the
deterministic default used in tests and development.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task_id: str
    name: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    resources: Mapping[str, float] = field(default_factory=dict)
    max_retries: int = 0


@dataclass(frozen=True, slots=True)
class TaskResult:
    task_id: str
    ok: bool
    output: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None
    attempts: int = 1


TaskHandler = Callable[[TaskSpec], Mapping[str, Any]]


class TaskBackend(Protocol):
    name: str

    def submit_many(self, specs: tuple[TaskSpec, ...], handler: TaskHandler) -> tuple[TaskResult, ...]:
        """Run tasks and return typed results."""


class LocalTaskBackend:
    name = "local"

    def submit_many(self, specs: tuple[TaskSpec, ...], handler: TaskHandler) -> tuple[TaskResult, ...]:
        results: list[TaskResult] = []
        for spec in specs:
            attempts = 0
            last_error: str | None = None
            while attempts <= spec.max_retries:
                attempts += 1
                try:
                    output = dict(handler(spec))
                    results.append(
                        TaskResult(
                            task_id=spec.task_id,
                            ok=True,
                            output=output,
                            attempts=attempts,
                        )
                    )
                    break
                except Exception as exc:
                    last_error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            else:
                results.append(
                    TaskResult(
                        task_id=spec.task_id,
                        ok=False,
                        error=last_error,
                        attempts=attempts,
                    )
                )
        return tuple(results)


class RayTaskBackend:
    """Optional adapter. It imports ray lazily and only when explicitly used."""

    name = "ray"

    def submit_many(self, specs: tuple[TaskSpec, ...], handler: TaskHandler) -> tuple[TaskResult, ...]:
        try:
            import ray  # type: ignore
        except ImportError as exc:
            raise RuntimeError("RayTaskBackend requires the optional 'ray' package") from exc

        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

        @ray.remote
        def run_one(spec: TaskSpec):
            return LocalTaskBackend().submit_many((spec,), handler)[0]

        refs = [run_one.remote(spec) for spec in specs]
        return tuple(ray.get(refs))

