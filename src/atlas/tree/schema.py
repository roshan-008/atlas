"""Deterministic research-tree views for Stages 5–6.

Branches themselves are immutable kernel objects.  ResearchTree is a read-only
projection over those objects; status is always folded from the event stream.
"""

from __future__ import annotations

from dataclasses import dataclass

from atlas.kernel.event_store import EventStore
from atlas.kernel.objects import Branch, BranchStatus
from atlas.kernel.state_machine import current_status


@dataclass(frozen=True, slots=True)
class BranchView:
    branch: Branch
    status: BranchStatus


@dataclass(frozen=True, slots=True)
class ResearchTree:
    mission_id: str
    branches: tuple[BranchView, ...]

    def render_markdown(self) -> str:
        lines = ["# Research Tree", "", f"Mission: `{self.mission_id}`", ""]
        if not self.branches:
            lines.append("No executable hypotheses were generated.")
            return "\n".join(lines)
        for view in self.branches:
            branch = view.branch
            lines.extend(
                [
                    f"## {branch.branch_id}",
                    f"- Status: **{view.status.value}**",
                    f"- Hypothesis: {branch.hypothesis}",
                    f"- Evidence basis: {', '.join(branch.evidence_basis) or '(none)'}",
                    f"- Estimated cost: "
                    + (
                        f"${branch.cost_estimate_usd:.2f}"
                        if branch.cost_estimate_usd is not None
                        else "not estimated"
                    ),
                    "",
                ]
            )
        return "\n".join(lines)


def load_tree(mission_id: str, branches: list[Branch], events: EventStore) -> ResearchTree:
    views = tuple(
        BranchView(
            branch=branch,
            status=current_status(
                branch.branch_id, mission_id, BranchStatus.DRAFT, events
            ),
        )
        for branch in sorted(branches, key=lambda item: item.branch_id)
        if branch.mission_id == mission_id
    )
    return ResearchTree(mission_id=mission_id, branches=views)
