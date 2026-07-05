"""Query validation gate (Phase 1): decide whether a canonicalization query is
plausible BEFORE trusting its retrieval, and route to a broader-field fallback
when it isn't.

Why this exists: multi-pass canonicalization with retrieval hints AMPLIFIES
hallucination. An invented query ("Input-Dependent Linear Recurrent Layer")
returns tangential-but-nonempty papers (recurrence/RNN papers), which the next
pass reads as confirmation of the wrong frame — confirmation bias in the loop.
The n=15 trace showed exactly this: Mamba stayed invented and the model grew
*more* confident. The fix is an EXTERNAL check that cannot share the generator's
blind spot.

Two design commitments from the failure analysis:
  1. Judge the pool against the ORIGINAL PROPOSAL, not against the query term
     that produced it. The Mamba pool is "on-topic for the invented query" yet
     off-topic for the idea; only comparing to the proposal catches that.
  2. Use a NON-GENERATIVE signal (SPECTER embedding similarity) so the verifier
     does not inherit the LLM's ignorance of concepts it never learned. The bar
     is asymmetric and strict — "does the pool contain something that plausibly
     IS the prior art" (max similarity), not "does the pool look vaguely
     relevant" (mean).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from atlas.retrieval.embed import embed_texts

# SPECTER-v1 cosine. Calibrated on the n=40 sweep; a query whose best pool match
# embeds below this against the proposal is treated as non-corroborated.
DEFAULT_THRESHOLD = 0.55


def coherence_score(
    proposal_text: str,
    pool_abstracts: Sequence[str],
    *,
    embed: Callable[[list[str]], object] = embed_texts,
) -> float:
    """Max cosine similarity between the proposal and any abstract in the pool.

    MAX, not mean: one paper that plausibly *is* the prior art is enough to
    corroborate the query, whereas a pool of many tangentially-related papers
    (the poisoning case) has a low ceiling. Embeddings are L2-normalized, so the
    dot product is the cosine. Returns 0.0 for an empty pool (nothing to
    corroborate)."""
    abstracts = [a for a in pool_abstracts if a and a.strip()]
    if not abstracts:
        return 0.0
    vecs = embed([proposal_text] + abstracts)
    if getattr(vecs, "shape", (0,))[0] < 2:
        return 0.0
    proposal_vec = vecs[0]
    pool = vecs[1:]
    sims = pool @ proposal_vec
    return float(sims.max())


@dataclass(frozen=True, slots=True)
class QueryDecision:
    query: str
    coherence: float
    accepted: bool


def validate_queries(
    proposal_text: str,
    queries: Sequence[str],
    search_abstracts: Callable[[str], list[str]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    embed: Callable[[list[str]], object] = embed_texts,
) -> list[QueryDecision]:
    """Score each query by the coherence of the pool it retrieves against the
    proposal, and accept iff it clears `threshold`. `search_abstracts(query)`
    returns the abstracts (or titles) of the papers that query pooled."""
    decisions: list[QueryDecision] = []
    for q in queries:
        try:
            pool = search_abstracts(q)
        except Exception:  # noqa: BLE001 — a failed lookup is non-corroborating, not fatal
            pool = []
        score = coherence_score(proposal_text, pool, embed=embed)
        decisions.append(QueryDecision(q, score, score >= threshold))
    return decisions


@dataclass(frozen=True, slots=True)
class VerifiedPlan:
    """The outcome of validate-and-fallback for one proposal."""

    queries: list[str]                 # queries to actually fire (accepted ⊕ fallback)
    decisions: list[QueryDecision]     # per specific-query accept/discard + score
    fallback_fired: bool               # every specific query was discarded
    n_discarded: int


def verified_plan(
    proposal_text: str,
    specific_queries: Sequence[str],
    broader_queries: Sequence[str],
    search_abstracts: Callable[[str], list[str]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    embed: Callable[[list[str]], object] = embed_texts,
) -> VerifiedPlan:
    """Validate the specific (canonical/alias) queries; keep the corroborated
    ones. The broader-field query (#4 safety net) is ALWAYS appended so even a
    total canonicalization failure still fires something relevant — and when
    *every* specific query is discarded, the broader query is all that's left
    (fallback_fired), which is the anti-poisoning path: an invented term that
    retrieves an incoherent pool is dropped, not fed forward as a hint."""
    decisions = validate_queries(
        proposal_text, specific_queries, search_abstracts,
        threshold=threshold, embed=embed,
    )
    accepted = [d.query for d in decisions if d.accepted]
    n_discarded = len(decisions) - len(accepted)
    broader = [b for b in broader_queries if b and b.strip()]
    # dedup while preserving order: accepted specifics first, then broader net
    plan: list[str] = []
    for q in [*accepted, *broader]:
        if q not in plan:
            plan.append(q)
    return VerifiedPlan(
        queries=plan,
        decisions=decisions,
        fallback_fired=not accepted,
        n_discarded=n_discarded,
    )
