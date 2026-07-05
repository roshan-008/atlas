#!/usr/bin/env python3
"""LLM research planning for the Atlas console.

Reads {"idea": ..., "papers": [...], "family": ...} on stdin and asks the local
model (through the Law-5 LiteLLM boundary) to produce a research execution plan
grounded in the idea and the retrieved prior art. The plan is validated
structurally (DAG shape, dependency references, at least two executable
experiment nodes) — an invalid or unavailable model falls back to the
deterministic family plan, and the output always says which planner produced it
("planner": "llm" | "deterministic").
"""
from __future__ import annotations

import json
import re
import sys

from task_family import classify, meta
from find_runner import build_plan
from llm_tools import LLMUnavailable, complete_json

MAX_NODES = 9

SYSTEM = (
    "You are a research planner. You output ONLY valid JSON. "
    "You design small, executable research plans as dependency graphs."
)

PROMPT = """Design a research execution plan for this proposal.

PROPOSAL: {idea}

CLOSEST PRIOR ART (use as baselines where sensible):
{papers}

Reply with ONLY this JSON shape:
{{"nodes": [
  {{"id": "snake_id", "name": "3-5 word stage name",
    "action": "one terse sentence: what to do and how",
    "depends_on": ["earlier ids"],
    "success_criteria": "one measurable sentence (experiments only) or null",
    "experiment": false }}
]}}

Rules:
- 7 to {max_nodes} nodes forming a DAG: formalize hypothesis -> data/metrics ->
  baselines from the prior art above -> implement -> run -> experiments -> write-up.
- Exactly 3 nodes have "experiment": true — concrete runnable experiments (an
  ablation of the method's components, a scaling/capacity sweep, a robustness
  check), each with measurable success_criteria.
- depends_on may only reference ids defined earlier in the list.
- Be terse. No markdown, no extra keys."""


def validate(raw: dict) -> list[dict]:
    """Structural gate: returns normalized nodes or raises ValueError."""
    nodes = raw.get("nodes")
    if not isinstance(nodes, list) or not (5 <= len(nodes) <= MAX_NODES + 2):
        raise ValueError(f"expected 5..{MAX_NODES + 2} nodes")
    seen: set[str] = set()
    out: list[dict] = []
    for n in nodes:
        nid = re.sub(r"[^a-z0-9_]", "_", str(n.get("id", "")).lower())[:24]
        if not nid or nid in seen:
            raise ValueError(f"bad or duplicate node id: {n.get('id')!r}")
        deps = [d for d in (n.get("depends_on") or []) if d in seen]
        name = str(n.get("name", "")).strip()[:48]
        action = str(n.get("action", "")).strip()[:220]
        if not name or not action:
            raise ValueError(f"node {nid}: missing name/action")
        sc = n.get("success_criteria")
        out.append({
            "node_id": nid, "name": name, "action": action,
            "depends_on": deps, "inputs": {},
            "outputs": [str(o)[:32] for o in (n.get("outputs") or [])][:3],
            "success_criteria": (str(sc).strip()[:180] if sc else None),
            "branch": bool(n.get("experiment")),
        })
        seen.add(nid)
    branches = [n["node_id"] for n in out if n["branch"]]
    if len(branches) < 2:
        raise ValueError("fewer than 2 executable experiment nodes")
    # roots must exist and later nodes must connect to the graph
    if all(n["depends_on"] for n in out):
        raise ValueError("no root node")
    return out


def main() -> None:
    req = json.loads(sys.stdin.read() or "{}")
    idea = str(req.get("idea", "")).strip()
    papers = req.get("papers") or []
    family = req.get("family") or classify(idea)
    if not idea:
        print(json.dumps({"error": "idea required"}))
        return

    titles = "\n".join(
        f"- {p.get('title', '')[:90]}" for p in papers[:5] if p.get("title")
    ) or "- (no close prior art found)"

    try:
        raw = complete_json(
            PROMPT.format(idea=idea[:400], papers=titles, max_nodes=MAX_NODES),
            system=SYSTEM, timeout_s=280, max_tokens=1000,
        )
        nodes = validate(raw)
        print(json.dumps({
            "planner": "llm",
            "family": family, "family_label": meta(family)["label"],
            "plan": {"nodes": nodes,
                     "branches": [n["node_id"] for n in nodes if n["branch"]]},
        }))
    except (LLMUnavailable, ValueError) as e:
        plan = build_plan(idea, papers, family)
        print(json.dumps({
            "planner": "deterministic",
            "planner_note": f"local model unavailable or invalid plan ({e}); deterministic plan used",
            "family": family, "family_label": meta(family)["label"],
            "plan": plan,
        }))


if __name__ == "__main__":
    main()
