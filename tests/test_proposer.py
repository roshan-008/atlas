from unittest.mock import patch

from atlas.agents.proposer import DecompositionResult, ProposalAtom, decompose
from atlas.kernel.objects import ClaimStatus


def test_decompose_returns_proposed_claims():
    fake_result = DecompositionResult(
        atoms=[
            ProposalAtom(text="flow matching improves sample efficiency"),
            ProposalAtom(text="latent rollouts reduce compute cost"),
        ]
    )
    with patch("atlas.agents.proposer.complete_structured", return_value=fake_result) as mock_call:
        claims = decompose("We propose flow matching for latent rollouts.", mission_id="m1")

    assert len(claims) == 2
    assert claims[0].atom_text == "flow matching improves sample efficiency"
    assert all(c.status is ClaimStatus.PROPOSED for c in claims)
    assert all(c.mission_id == "m1" for c in claims)
    mock_call.assert_called_once()


def test_decompose_claim_ids_are_unique():
    fake_result = DecompositionResult(
        atoms=[ProposalAtom(text="atom one"), ProposalAtom(text="atom two")]
    )
    with patch("atlas.agents.proposer.complete_structured", return_value=fake_result):
        claims = decompose("some proposal", mission_id="m1")
    assert len({c.claim_id for c in claims}) == 2


def test_decompose_records_provenance_with_prompt_and_input_hash():
    fake_result = DecompositionResult(atoms=[ProposalAtom(text="atom")])
    with patch("atlas.agents.proposer.complete_structured", return_value=fake_result):
        claims = decompose("the raw proposal text", mission_id="m1")
    prov = claims[0].provenance
    assert prov.prompt_hash is not None
    assert prov.inputs_hash is not None
    assert prov.created_by  # model id recorded


def test_decompose_empty_atoms_returns_empty_list():
    with patch(
        "atlas.agents.proposer.complete_structured", return_value=DecompositionResult(atoms=[])
    ):
        assert decompose("proposal", mission_id="m1") == []
