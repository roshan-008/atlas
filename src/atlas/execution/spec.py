"""ExperimentSpec helpers and a non-eval success-criteria interpreter."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
from pathlib import Path
from typing import Any

from atlas.kernel.objects import ExperimentSpec


class CriteriaError(ValueError):
    pass


def spec_hash(spec: ExperimentSpec) -> str:
    canonical = json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_spec(path: str | Path) -> ExperimentSpec:
    return ExperimentSpec.model_validate_json(Path(path).read_text(encoding="utf-8"))


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_CMPOPS = {
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _reference(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _reference(node.value)
        return f"{prefix}.{node.attr}" if prefix else None
    return None


def evaluate_criteria(expression: str, values: dict[str, float]) -> bool:
    """Evaluate arithmetic/comparisons/and/or without Python ``eval``.

    Metric references may be dotted (``top1.mean`` or ``baseline.top1``).
    Calls, indexing, comprehensions, containers and attribute access on real
    Python objects are impossible: an Attribute node is only a dictionary key.
    """

    try:
        root = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CriteriaError(f"invalid success criteria: {exc.msg}") from exc

    def visit(node: ast.AST) -> float | bool:
        reference = _reference(node)
        if reference is not None:
            if reference not in values:
                raise CriteriaError(f"unknown metric reference {reference!r}")
            value = values[reference]
            if not math.isfinite(value):
                raise CriteriaError(f"metric {reference!r} is not finite")
            return value
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            value = visit(node.operand)
            if isinstance(node.op, ast.Not):
                return not bool(value)
            return -float(value) if isinstance(node.op, ast.USub) else float(value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](float(visit(node.left)), float(visit(node.right)))
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            results = [bool(visit(value)) for value in node.values]
            return all(results) if isinstance(node.op, ast.And) else any(results)
        if isinstance(node, ast.Compare):
            left = visit(node.left)
            for operation, comparator in zip(node.ops, node.comparators, strict=True):
                fn = _CMPOPS.get(type(operation))
                if fn is None:
                    raise CriteriaError(f"comparison {type(operation).__name__} is not allowed")
                right = visit(comparator)
                if not fn(left, right):
                    return False
                left = right
            return True
        raise CriteriaError(f"syntax {type(node).__name__} is not allowed")

    result = visit(root)
    if not isinstance(result, bool):
        raise CriteriaError("success criteria must evaluate to a boolean")
    return result
