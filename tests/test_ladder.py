from unittest.mock import patch

from atlas.retrieval.ladder import (
    ConceptLadder,
    all_queries,
    build_ladder,
    build_ladder_hyde,
    build_ladder_multipass,
    ground_ladder,
    merge_ladders,
)


def _fake_ladder() -> ConceptLadder:
    return ConceptLadder(
        canonical_names=["flow matching latent rollout", "FM world model dynamics"],
        aliases=["stochastic interpolants", "flow matching latent rollout"],  # dup on purpose
        historical_names=[],
        parent_concepts=["generative world models"],
        child_concepts=[],
        adjacent_concepts=[],
        competing_terminology=["flow-based generative dynamics"],
    )


def test_build_ladder_returns_structured_result():
    with patch("atlas.retrieval.ladder.complete_structured", return_value=_fake_ladder()) as mock_call:
        ladder = build_ladder("flow matching for latent world-model rollouts")
    assert ladder.canonical_names == ["flow matching latent rollout", "FM world model dynamics"]
    mock_call.assert_called_once()


def test_all_queries_orders_canonical_first_and_dedups():
    queries = all_queries(_fake_ladder())
    # canonical_names -> aliases -> ... -> competing -> child -> parent -> adjacent
    assert queries == [
        "flow matching latent rollout",       # canonical
        "FM world model dynamics",            # canonical
        "stochastic interpolants",            # alias (dup canonical dropped)
        "flow-based generative dynamics",     # competing_terminology
        "generative world models",            # parent
    ]


def test_all_queries_drops_blank_entries():
    ladder = ConceptLadder(canonical_names=["", "  ", "real query"])
    assert all_queries(ladder) == ["real query"]


def test_ladder_coerces_malformed_small_model_shapes():
    """Small local models return concept lists as dicts / dict-of-concepts /
    bare strings instead of list[str]. Rejecting these silently degrades Stage 2
    to a raw-proposal query (irrelevant junk), so the model must normalize them."""
    ladder = ConceptLadder(
        canonical_names="single string not a list",                 # bare string
        aliases=[{"term": "Sparse MoE"}, {"name": "Gated FFN"}],     # dicts w/ name field
        parent_concepts={"Efficient Transformers": "an umbrella term"},  # {concept: desc}
        child_concepts=[{"Switch Transformer": "a variant"}, "GShard"],  # {concept: desc} + str
    )
    assert ladder.canonical_names == ["single string not a list"]
    assert ladder.aliases == ["Sparse MoE", "Gated FFN"]
    assert ladder.parent_concepts == ["Efficient Transformers"]
    assert ladder.child_concepts == ["Switch Transformer", "GShard"]
    # everything downstream is guaranteed to be a plain query string
    assert all(isinstance(q, str) for q in all_queries(ladder))


def test_ladder_facets_default_empty():
    """A model that emits only canonical_names still yields a usable ladder."""
    ladder = ConceptLadder(canonical_names=["mixture of experts"])
    assert ladder.aliases == []
    assert all_queries(ladder) == ["mixture of experts"]


def test_merge_ladders_unions_and_dedups():
    a = ConceptLadder(canonical_names=["MoE"], aliases=["sparse experts"])
    b = ConceptLadder(canonical_names=["MoE", "mixture of experts"], parent_concepts=["transformer"])
    m = merge_ladders(a, b)
    assert m.canonical_names == ["MoE", "mixture of experts"]
    assert m.aliases == ["sparse experts"]
    assert m.parent_concepts == ["transformer"]


def test_ground_ladder_snaps_to_taxonomy():
    ladder = ConceptLadder(canonical_names=["MoE", "Input-Dependent Linear Recurrent Layer"])
    grounded = ground_ladder(ladder)
    # a real variant snaps to the canonical name; a fully invented one is kept as-is.
    assert "mixture of experts" in grounded.canonical_names
    assert "Input-Dependent Linear Recurrent Layer" in grounded.canonical_names


def test_multipass_recovers_name_from_retrieval_feedback():
    """The bimodal-recognition fix: the model invents a name cold, but a returned
    title contains the real one, so pass 2 (with hints) recovers it."""
    calls = {"n": 0}

    def fake_build(atom, *, model=None, hints=None):
        calls["n"] += 1
        return ConceptLadder(canonical_names=["mamba"] if hints else ["IDLRL"])

    with patch("atlas.retrieval.ladder.build_ladder", side_effect=fake_build):
        out = build_ladder_multipass("x", lambda q: ["A Mamba paper"], per_query=1)
    assert calls["n"] == 2  # cold pass + feedback pass
    assert "mamba" in out.canonical_names


def test_multipass_falls_back_to_first_pass_when_no_cues():
    def fake_build(atom, *, model=None, hints=None):
        return ConceptLadder(canonical_names=["only pass"])

    with patch("atlas.retrieval.ladder.build_ladder", side_effect=fake_build):
        out = build_ladder_multipass("x", lambda q: [], per_query=2)
    assert out.canonical_names == ["only pass"]


def test_hyde_canonicalizes_from_the_generated_abstract():
    """HyDE feeds atom+abstract into build_ladder; the abstract's descriptive
    vocabulary is what lets a model that can't recall the coined name still
    canonicalize (here the abstract mentions 'state space' and the ladder
    surfaces 'mamba')."""
    seen = {}

    def fake_build(source, *, model=None, hints=None):
        seen["source"] = source
        return ConceptLadder(canonical_names=["mamba"])

    with (
        patch("atlas.retrieval.ladder.hypothetical_abstract",
              return_value="A selective state space model for linear-time sequences."),
        patch("atlas.retrieval.ladder.build_ladder", side_effect=fake_build),
    ):
        out = build_ladder_hyde("linear-time recurrent sequence model", ground=False)
    assert "state space" in seen["source"]        # canonicalized from the abstract
    assert out.canonical_names == ["mamba"]


def test_hyde_degrades_to_cold_ladder_when_abstract_fails():
    def boom(atom, *, model=None):
        raise RuntimeError("llm down")

    def fake_build(source, *, model=None, hints=None):
        return ConceptLadder(canonical_names=["cold"])

    with (
        patch("atlas.retrieval.ladder.hypothetical_abstract", side_effect=boom),
        patch("atlas.retrieval.ladder.build_ladder", side_effect=fake_build),
    ):
        out = build_ladder_hyde("x", ground=False)
    assert out.canonical_names == ["cold"]
