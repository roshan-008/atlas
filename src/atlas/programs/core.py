"""Declarative AI programs inspired by DSPy.

Atlas should describe *what* a program consumes and produces separately from
which prompt/model implementation currently supplies it. That makes prompt
structure optimizable and benchmarkable without entangling it with workflow
or storage code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Protocol


@dataclass(frozen=True, slots=True)
class FieldSpec:
    name: str
    description: str
    required: bool = True


@dataclass(frozen=True, slots=True)
class Signature:
    name: str
    inputs: tuple[FieldSpec, ...]
    outputs: tuple[FieldSpec, ...]
    instructions: str = ""

    def validate_inputs(self, values: Mapping[str, Any]) -> None:
        missing = [field.name for field in self.inputs if field.required and field.name not in values]
        if missing:
            raise ValueError(f"{self.name} missing inputs: {', '.join(missing)}")

    def validate_outputs(self, values: Mapping[str, Any]) -> None:
        missing = [field.name for field in self.outputs if field.required and field.name not in values]
        if missing:
            raise ValueError(f"{self.name} missing outputs: {', '.join(missing)}")


@dataclass(frozen=True, slots=True)
class ProgramResult:
    output: Mapping[str, Any]
    trace: tuple[Mapping[str, Any], ...] = ()
    metrics: Mapping[str, float] = field(default_factory=dict)


class Module(Protocol):
    name: str
    signature: Signature

    def __call__(self, **kwargs: Any) -> ProgramResult:
        """Execute the module and return typed outputs plus a trace."""


@dataclass(frozen=True, slots=True)
class Program:
    name: str
    modules: tuple[Module, ...]

    def run(self, **inputs: Any) -> ProgramResult:
        state: dict[str, Any] = dict(inputs)
        trace: list[Mapping[str, Any]] = []
        metrics: dict[str, float] = {}
        for module in self.modules:
            module.signature.validate_inputs(state)
            result = module(**state)
            module.signature.validate_outputs(result.output)
            state.update(result.output)
            trace.append(
                {
                    "module": module.name,
                    "signature": module.signature.name,
                    "outputs": dict(result.output),
                }
            )
            trace.extend(result.trace)
            metrics.update(result.metrics)
        return ProgramResult(output=state, trace=tuple(trace), metrics=metrics)


@dataclass(frozen=True, slots=True)
class Example:
    inputs: Mapping[str, Any]
    expected: Mapping[str, Any]


def exact_match_metric(field: str) -> Any:
    def score(result: ProgramResult, example: Example) -> float:
        return float(result.output.get(field) == example.expected.get(field))

    return score


def optimize_program(
    program: Program,
    examples: tuple[Example, ...],
    *,
    metric: Any,
    candidates: tuple[Program, ...] = (),
) -> tuple[Program, float]:
    """Pick the best declarative program by objective metric.

    This deliberately simple optimizer is useful for tests and local sweeps.
    Heavier optimizers can be plugged in later while keeping the same
    Program/Signature/Example contract.
    """

    choices = (program, *candidates)
    scored: list[tuple[Program, float]] = []
    for choice in choices:
        values = [metric(choice.run(**example.inputs), example) for example in examples]
        score = sum(values) / len(values) if values else 0.0
        scored.append((choice, score))
    return max(scored, key=lambda item: item[1])


@dataclass(frozen=True, slots=True)
class ConstantModule:
    """Small deterministic module for config/test pipelines."""

    name: str
    signature: Signature
    output: Mapping[str, Any]

    def __call__(self, **kwargs: Any) -> ProgramResult:
        self.signature.validate_inputs(kwargs)
        return ProgramResult(output=dict(self.output))

