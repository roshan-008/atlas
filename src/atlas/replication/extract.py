"""Heuristic extraction of replication targets from paper text.

This deliberately does not claim semantic perfection. It produces typed,
inspectable starting artifacts: assumptions, datasets, reported metrics and
implementation hints. An LLM extractor can later implement the same schema.
"""

from __future__ import annotations

import hashlib
import re

from atlas.replication.schema import (
    Assumption,
    DatasetRef,
    ImplementationHint,
    ReportedMetric,
    ReplicationTarget,
)


_KNOWN_DATASETS = (
    "ImageNet",
    "CIFAR-10",
    "CIFAR-100",
    "MNIST",
    "COCO",
    "SQuAD",
    "GLUE",
    "SuperGLUE",
    "MMLU",
    "HumanEval",
    "GSM8K",
    "WMT14",
    "WikiText-103",
    "Enwik8",
    "LibriSpeech",
    "KITTI",
)

_METRIC_ALIASES = {
    "accuracy": True,
    "acc": True,
    "f1": True,
    "bleu": True,
    "rouge": True,
    "auc": True,
    "map": True,
    "exact match": True,
    "success rate": True,
    "perplexity": False,
    "ppl": False,
    "error rate": False,
    "loss": False,
}

_ASSUMPTION_MARKERS = (
    "assume",
    "assumption",
    "we use",
    "we train",
    "we evaluate",
    "we fine-tune",
    "we set",
    "we follow",
    "limitation",
)


def extract_replication_target(text: str, *, paper_id: str | None = None) -> ReplicationTarget:
    clean = _clean(text)
    title = _title(clean)
    paper_id = paper_id or _paper_id(title, clean)
    return ReplicationTarget(
        paper_id=paper_id,
        title=title,
        assumptions=tuple(_extract_assumptions(clean)),
        datasets=tuple(_extract_datasets(clean)),
        metrics=tuple(_extract_metrics(clean)),
        implementation_hints=tuple(_extract_implementation_hints(clean)),
    )


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _title(text: str) -> str:
    for raw in re.split(r"[\n\r]+|(?<=\.)\s+", text[:800]):
        line = raw.strip(" #")
        if 8 <= len(line) <= 160 and not line.lower().startswith(("abstract", "introduction")):
            return line
    return "Untitled paper"


def _paper_id(title: str, text: str) -> str:
    digest = hashlib.sha256(f"{title}\n{text[:2048]}".encode()).hexdigest()[:12]
    return f"paper_{digest}"


def _sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if len(sentence.strip()) > 12
    ]


def _extract_assumptions(text: str) -> list[Assumption]:
    out: list[Assumption] = []
    seen: set[str] = set()
    for sentence in _sentences(text):
        lowered = sentence.lower()
        if not any(marker in lowered for marker in _ASSUMPTION_MARKERS):
            continue
        compact = sentence[:260]
        key = compact.lower()
        if key in seen:
            continue
        seen.add(key)
        kind = "limitation" if "limitation" in lowered else "method"
        out.append(Assumption(compact, kind=kind))
        if len(out) >= 8:
            break
    return out


def _extract_datasets(text: str) -> list[DatasetRef]:
    out: list[DatasetRef] = []
    seen: set[str] = set()
    for dataset in _KNOWN_DATASETS:
        if re.search(rf"\b{re.escape(dataset)}\b", text, flags=re.I):
            key = dataset.lower()
            if key not in seen:
                seen.add(key)
                out.append(DatasetRef(dataset, evidence=_nearby(text, dataset)))
    for match in re.finditer(r"\b([A-Z][A-Za-z0-9_-]{2,})\s+(?:dataset|benchmark|corpus)\b", text):
        name = match.group(1)
        key = name.lower()
        if key not in seen:
            seen.add(key)
            out.append(DatasetRef(name, evidence=_nearby(text, name)))
    return out[:8]


def _extract_metrics(text: str) -> list[ReportedMetric]:
    out: list[ReportedMetric] = []
    seen: set[str] = set()
    metric_pattern = "|".join(re.escape(name) for name in sorted(_METRIC_ALIASES, key=len, reverse=True))
    patterns = (
        rf"\b({metric_pattern})\b(?:\s*(?:of|=|:|is|reaches|achieves))?\s*([0-9]+(?:\.[0-9]+)?)\s*(%)?",
        rf"([0-9]+(?:\.[0-9]+)?)\s*(%)?\s*\b({metric_pattern})\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.I):
            if match.group(1).replace(".", "", 1).isdigit():
                raw_value, percent, raw_name = match.group(1), match.group(2), match.group(3)
            else:
                raw_name, raw_value, percent = match.group(1), match.group(2), match.group(3)
            name = _metric_name(raw_name)
            value = float(raw_value)
            unit = "%" if percent else ""
            key = f"{name}:{value}:{unit}"
            if key in seen:
                continue
            seen.add(key)
            tolerance = _default_tolerance(value, unit)
            out.append(
                ReportedMetric(
                    name=name,
                    value=value,
                    unit=unit,
                    higher_is_better=_METRIC_ALIASES.get(name, True),
                    tolerance=tolerance,
                    evidence=_nearby(text, match.group(0)),
                )
            )
            if len(out) >= 12:
                return out
    return out


def _extract_implementation_hints(text: str) -> list[ImplementationHint]:
    hints = []
    for url in re.findall(r"https://(?:github\.com|gitlab\.com)/[^\s),;]+", text, flags=re.I):
        hints.append(ImplementationHint("repository", url.rstrip(".")))
    for url in re.findall(r"https://[^\s),;]+", text, flags=re.I):
        if all(hint.value != url.rstrip(".") for hint in hints):
            hints.append(ImplementationHint("url", url.rstrip(".")))
    if re.search(r"\bcode is available\b|\bsource code\b|\bimplementation\b", text, re.I):
        hints.append(ImplementationHint("text", "paper mentions implementation/code availability"))
    return hints[:8]


def _metric_name(value: str) -> str:
    return " ".join(value.lower().split())


def _default_tolerance(value: float, unit: str) -> float:
    if unit == "%":
        return max(0.5, min(2.0, value * 0.02))
    return max(0.01, abs(value) * 0.03)


def _nearby(text: str, needle: str, width: int = 220) -> str:
    index = text.lower().find(needle.lower())
    if index < 0:
        return needle
    start = max(0, index - width // 2)
    end = min(len(text), index + len(needle) + width // 2)
    return text[start:end].strip()
