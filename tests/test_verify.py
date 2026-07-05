"""Query-validation gate tests. The embedding is mocked so these run offline and
deterministically — what's under test is the accept/discard/fallback LOGIC, not
SPECTER itself."""

import numpy as np

from atlas.retrieval.verify import (
    coherence_score,
    validate_queries,
    verified_plan,
)


def _fake_embed(vectors: dict[str, list[float]]):
    """Return an embed(texts)->matrix that looks each text up in `vectors` and
    L2-normalizes, so dot products behave like cosines."""
    def embed(texts):
        rows = []
        for t in texts:
            v = np.array(vectors[t], dtype=float)
            n = np.linalg.norm(v)
            rows.append(v / n if n else v)
        return np.vstack(rows)
    return embed


def test_coherence_is_max_not_mean():
    # one strongly-matching abstract should corroborate even amid noise.
    embed = _fake_embed({
        "idea": [1, 0],
        "match": [1, 0],       # cosine 1.0 with idea
        "noise1": [0, 1],      # cosine 0.0
        "noise2": [0, 1],
    })
    score = coherence_score("idea", ["match", "noise1", "noise2"], embed=embed)
    assert score > 0.99  # max, so the single match wins (mean would be ~0.33)


def test_coherence_empty_pool_is_zero():
    assert coherence_score("idea", [], embed=_fake_embed({"idea": [1, 0]})) == 0.0
    assert coherence_score("idea", ["  "], embed=_fake_embed({"idea": [1, 0]})) == 0.0


def test_poisoned_pool_scores_low():
    # the Mamba case: pool is tangential (recurrence papers), none near the idea.
    embed = _fake_embed({
        "linear-time selective sequence model": [1, 0],
        "Intra-Layer Recurrence in Transformers": [0.2, 1],
        "Stable Recurrent Models": [0.1, 1],
    })
    score = coherence_score(
        "linear-time selective sequence model",
        ["Intra-Layer Recurrence in Transformers", "Stable Recurrent Models"],
        embed=embed,
    )
    assert score < 0.55  # below default threshold -> would be discarded


def test_validate_queries_accepts_and_discards():
    embed = _fake_embed({
        "idea": [1, 0],
        "good-abs": [1, 0],
        "bad-abs": [0, 1],
    })
    pools = {"good-q": ["good-abs"], "bad-q": ["bad-abs"]}
    decisions = validate_queries(
        "idea", ["good-q", "bad-q"], lambda q: pools[q], threshold=0.5, embed=embed,
    )
    assert [d.accepted for d in decisions] == [True, False]


def test_verified_plan_keeps_good_query_and_always_appends_broader():
    embed = _fake_embed({"idea": [1, 0], "good-abs": [1, 0]})
    plan = verified_plan(
        "idea", ["good-q"], ["broad-field"],
        lambda q: ["good-abs"], threshold=0.5, embed=embed,
    )
    assert plan.queries == ["good-q", "broad-field"]  # broader net always fired
    assert plan.fallback_fired is False
    assert plan.n_discarded == 0


def test_verified_plan_falls_back_when_all_discarded():
    # the anti-poisoning path: every specific query retrieves an incoherent pool,
    # so all are discarded and only the broader query survives (never fed as hint).
    embed = _fake_embed({"idea": [1, 0], "junk": [0, 1]})
    plan = verified_plan(
        "idea", ["invented-q1", "invented-q2"], ["broad-field"],
        lambda q: ["junk"], threshold=0.5, embed=embed,
    )
    assert plan.queries == ["broad-field"]
    assert plan.fallback_fired is True
    assert plan.n_discarded == 2


def test_verified_plan_search_failure_is_non_corroborating():
    embed = _fake_embed({"idea": [1, 0]})

    def boom(q):
        raise RuntimeError("s2 down")

    plan = verified_plan(
        "idea", ["q1"], ["broad"], boom, threshold=0.5, embed=embed,
    )
    assert plan.fallback_fired is True  # failed lookup -> discarded, not accepted
