"""OpenAI-Evals/OpenCompass-style benchmark harness."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    input: Mapping[str, Any]
    expected: Mapping[str, Any]
    tags: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Prediction:
    case_id: str
    output: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MetricResult:
    name: str
    value: float
    passed: bool
    bar: float | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    suite: str
    n_cases: int
    metrics: tuple[MetricResult, ...]
    failures: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return all(metric.passed for metric in self.metrics) and not self.failures

    def to_json(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "n_cases": self.n_cases,
            "passed": self.passed,
            "metrics": [asdict(metric) for metric in self.metrics],
            "failures": list(self.failures),
        }

    def render_markdown(self) -> str:
        lines = [
            f"# Benchmark: {self.suite}",
            "",
            f"Cases: {self.n_cases}",
            f"Passed: {self.passed}",
            "",
            "| Metric | Value | Bar | Passed |",
            "|---|---:|---:|---|",
        ]
        for metric in self.metrics:
            bar = "—" if metric.bar is None else f"{metric.bar:.4f}"
            lines.append(f"| {metric.name} | {metric.value:.4f} | {bar} | {metric.passed} |")
        if self.failures:
            lines.extend(["", "## Failures", ""])
            lines.extend(f"- {failure}" for failure in self.failures)
        return "\n".join(lines)


class BenchmarkSuite:
    """Dataset-driven benchmark with objective metrics and bars."""

    def __init__(
        self,
        *,
        name: str,
        cases: tuple[BenchmarkCase, ...],
        metrics: Mapping[str, str],
        bars: Mapping[str, float] | None = None,
    ):
        self.name = name
        self.cases = cases
        self.metrics = dict(metrics)
        self.bars = dict(bars or {})

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkSuite":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=payload["name"],
            cases=tuple(
                BenchmarkCase(
                    case_id=item["case_id"],
                    input=item.get("input", {}),
                    expected=item.get("expected", {}),
                    tags=tuple(item.get("tags", ())),
                    metadata=item.get("metadata", {}),
                )
                for item in payload.get("cases", [])
            ),
            metrics=payload.get("metrics", {"exact_match": "exact_match"}),
            bars=payload.get("bars", {}),
        )

    def score(self, predictions: list[Prediction]) -> BenchmarkReport:
        by_case = {case.case_id: case for case in self.cases}
        by_pred = {prediction.case_id: prediction for prediction in predictions}
        failures = [
            f"missing prediction for {case.case_id}"
            for case in self.cases
            if case.case_id not in by_pred
        ]
        unknown = sorted(set(by_pred) - set(by_case))
        failures.extend(f"unknown prediction case {case_id}" for case_id in unknown)

        results: list[MetricResult] = []
        for metric_name, metric_kind in self.metrics.items():
            value = self._score_metric(metric_kind, by_case, by_pred)
            bar = self.bars.get(metric_name)
            passed = True if bar is None else value >= bar
            results.append(MetricResult(metric_name, value, passed, bar))
        return BenchmarkReport(
            suite=self.name,
            n_cases=len(self.cases),
            metrics=tuple(results),
            failures=tuple(failures),
        )

    @staticmethod
    def _score_metric(
        metric_kind: str,
        cases: Mapping[str, BenchmarkCase],
        predictions: Mapping[str, Prediction],
    ) -> float:
        scored = [
            (case, predictions[case_id])
            for case_id, case in cases.items()
            if case_id in predictions
        ]
        if not scored:
            return 0.0
        if metric_kind == "exact_match":
            return sum(
                prediction.output.get("label") == case.expected.get("label")
                for case, prediction in scored
            ) / len(scored)
        if metric_kind == "recall_at_k":
            hits = 0
            for case, prediction in scored:
                acceptable = set(case.expected.get("acceptable_ids", ()))
                returned = set(prediction.output.get("ids", ()))
                hits += bool(acceptable & returned)
            return hits / len(scored)
        raise ValueError(f"unknown metric kind: {metric_kind}")

