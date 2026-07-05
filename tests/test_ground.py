from unittest.mock import patch

from atlas.retrieval.ground import (
    GroundedLadder,
    grounded_ladder,
    mine_names,
    relevant_titles,
)
from atlas.retrieval.ladder import ConceptLadder

_ATOM = (
    "We replace attention with an input-dependent linear recurrent layer whose "
    "state-transition parameters are selected per token, giving linear-time "
    "sequence modeling with content-based reasoning."
)

_GOOD_TITLES = [
    "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
    "Efficiently Modeling Long Sequences with Structured State Spaces",
    "Linear-Time Sequence Modeling via Selective State Space Layers",
]

_JUNK_TITLES = [
    "Direct Numerical Simulation of the Moist Stably Stratified Surface Layer",
    "Predicting concentration levels of air pollutants by transfer learning",
    "Subcode Ensemble Decoding of Linear Block Codes",
]


def test_relevant_titles_filters_offdomain_noise():
    kept = relevant_titles(_GOOD_TITLES + _JUNK_TITLES, _ATOM)
    assert _GOOD_TITLES[0] in kept
    for junk in _JUNK_TITLES:
        assert junk not in kept


def test_mine_names_recovers_coined_name_from_colon_prefix():
    mined = mine_names(_GOOD_TITLES, _ATOM)
    assert any(name == "mamba" for name in mined)


def test_mine_names_recovers_recurring_ngram():
    mined = mine_names(_GOOD_TITLES, _ATOM)
    joined = " | ".join(mined)
    assert "state space" in joined or "selective state" in joined


def test_mine_names_generic_ngrams_blocked():
    titles = [
        "A Deep Learning Model for Deep Learning Models",
        "Deep Learning Model Study of Deep Learning",
    ]
    atom = "deep learning model for learning deep models"
    assert mine_names(titles, atom) == []


def test_mine_names_empty_when_nothing_relevant():
    assert mine_names(_JUNK_TITLES, _ATOM) == []


def _cold_ladder() -> ConceptLadder:
    return ConceptLadder(
        canonical_names=["Input-Dependent Linear Recurrent Layer"],
        parent_concepts=["sequence modeling"],
    )


def test_grounded_ladder_injects_mined_names_even_if_model_ignores_hints():
    # Model invents the same wrong name on both passes; mined names must still
    # land in the ladder because injection is deterministic.
    def fake_search(query: str) -> list[str]:
        return list(_GOOD_TITLES)

    with patch(
        "atlas.retrieval.ground.build_ladder", return_value=_cold_ladder()
    ) as mock_build:
        result = grounded_ladder(_ATOM, fake_search, ground=False)
    assert isinstance(result, GroundedLadder)
    assert "mamba" in result.mined_names
    all_terms = (
        result.ladder.canonical_names + result.ladder.child_concepts
    )
    assert any("mamba" in t.lower() for t in all_terms)
    assert mock_build.call_count == 2  # cold pass + hinted pass
    # hinted call actually received the mined candidates
    hint_kwargs = mock_build.call_args_list[1].kwargs
    assert any("mamba" in h.lower() for h in hint_kwargs["hints"])


def test_grounded_ladder_taxonomy_known_names_become_canonical():
    titles = [
        "Selective State Space Models Are What You Need",
        "State Space Model Layers for Long Sequences",
        "On State Space Model Recurrences in Linear Time",
    ]

    with patch("atlas.retrieval.ground.build_ladder", return_value=_cold_ladder()):
        result = grounded_ladder(_ATOM, lambda q: titles, ground=False)
    assert any("state space model" in n.lower() for n in result.ladder.canonical_names)


def test_grounded_ladder_falls_back_to_cold_ladder_on_junk():
    with patch(
        "atlas.retrieval.ground.build_ladder", return_value=_cold_ladder()
    ) as mock_build:
        result = grounded_ladder(_ATOM, lambda q: list(_JUNK_TITLES), ground=False)
    assert mock_build.call_count == 1  # no second pass without usable cues
    assert result.mined_names == []
    assert result.ladder.canonical_names == ["Input-Dependent Linear Recurrent Layer"]


def test_grounded_ladder_survives_search_failure():
    def boom(query: str) -> list[str]:
        raise RuntimeError("network down")

    with patch("atlas.retrieval.ground.build_ladder", return_value=_cold_ladder()):
        result = grounded_ladder(_ATOM, boom, ground=False)
    assert result.ladder.canonical_names == ["Input-Dependent Linear Recurrent Layer"]
