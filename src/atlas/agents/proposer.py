"""Stage 1: proposal -> atomic claims (§1, §4.1)."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field

from atlas.agents.llm import DEFAULT_MODEL, complete_structured
from atlas.kernel.objects import Claim, ClaimStatus
from atlas.kernel.provenance import make_provenance

_SYSTEM_PROMPT = (
    "You decompose a research proposal into atomic, independently-checkable "
    "claims. Each atom is a single testable idea, stripped of hedging and "
    "rhetorical framing. Do not invent claims not present in the proposal "
    "text — decomposition, not elaboration."
)


class ProposalAtom(BaseModel):
    text: str = Field(description="a single atomic, independently-checkable claim")


class DecompositionResult(BaseModel):
    atoms: list[ProposalAtom]


def decompose(
    proposal_text: str,
    mission_id: str,
    *,
    model: str = DEFAULT_MODEL,
) -> list[Claim]:
    """Stage 1: turn proposal text into PROPOSED Claim objects."""
    prompt = (
        "Decompose the following research proposal into atomic claims. "
        'Respond with JSON: {"atoms": [{"text": "..."}, ...]}.\n\n'
        f"PROPOSAL:\n{proposal_text}"
    )
    result = complete_structured(prompt, DecompositionResult, model=model, system=_SYSTEM_PROMPT)
    return [
        Claim(
            claim_id=f"claim_{uuid.uuid4().hex[:12]}",
            mission_id=mission_id,
            atom_text=atom.text,
            status=ClaimStatus.PROPOSED,
            provenance=make_provenance(model, prompt=prompt, inputs=proposal_text),
        )
        for atom in result.atoms
    ]
