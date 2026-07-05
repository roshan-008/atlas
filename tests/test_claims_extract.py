from unittest.mock import patch

from atlas.claims.extract import (
    GroundedClaim,
    ground_claim,
    extract_and_ground,
    extract_claims,
)
from atlas.ingest.spanner import spanify


def test_ground_claim_matches_the_right_sentence():
    text = (
        "We route each token to a subset of expert subnetworks. "
        "This keeps per-token compute fixed while total parameters grow. "
        "We evaluate on WikiText-103 and C4."
    )
    spans = spanify(text, "doc1", doc_type="proposal")
    m = ground_claim("tokens are routed to a subset of expert subnetworks", spans)
    assert m.span_id is not None
    assert "s0" in m.span_id  # the first sentence
    assert m.score > 0.3
    assert m.quote == "We route each token to a subset of expert subnetworks."
    assert m.char_start == 0
    assert m.char_end == len(m.quote)


def test_ground_claim_ungrounded_below_threshold():
    text = "The model uses attention. It is trained on ImageNet."
    spans = spanify(text, "doc1", doc_type="proposal")
    m = ground_claim("completely unrelated statement about ocean currents", spans)
    assert m.span_id is None
    assert m.score == 0.0 or m.score < 0.3


def test_ground_claim_empty_text_is_ungrounded():
    spans = spanify("Some text here.", "doc1", doc_type="proposal")
    m = ground_claim("   ", spans)
    assert m.span_id is None


def test_extract_claims_calls_llm_and_returns_strings():
    class FakeResult:
        claims = [type("C", (), {"text": "Claim A"})(), type("C", (), {"text": "Claim B"})()]

    with patch("atlas.claims.extract.complete_structured", return_value=FakeResult()) as mock_call:
        claims = extract_claims("some proposal text")
    assert claims == ["Claim A", "Claim B"]
    mock_call.assert_called_once()


def test_extract_claims_drops_blank_entries():
    class FakeResult:
        claims = [type("C", (), {"text": "Real claim"})(), type("C", (), {"text": "  "})()]

    with patch("atlas.claims.extract.complete_structured", return_value=FakeResult()):
        claims = extract_claims("x")
    assert claims == ["Real claim"]


def test_extract_and_ground_composes_extraction_and_grounding():
    text = "We route tokens to expert subnetworks. We train on C4."

    with patch(
        "atlas.claims.extract.extract_claims",
        return_value=["tokens are routed to expert subnetworks"],
    ):
        out = extract_and_ground(text, "doc1")
    assert len(out) == 1
    assert isinstance(out[0], GroundedClaim)
    assert out[0].span_id is not None and "s0" in out[0].span_id
    assert out[0].quote == "We route tokens to expert subnetworks."
