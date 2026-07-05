"""Stage 2: Researcher driver — support-view retrieval (§1, §4).

Runs the concept ladder + contract-expand-drill loop for a claim's atom,
spans the resulting candidate abstracts, and traces every span into the
mission (closing the citation-laundering door via FactStore). Hands raw
(atom, span_id, span_text) pairs onward — the Researcher's own stance (why
it thinks a span supports the atom) is NOT attached, because the Reviewer
must stay stance-blind (§5).
"""

from __future__ import annotations

from dataclasses import dataclass

from atlas.ingest.spanner import spanify
from atlas.kernel.fact_store import FactStore
from atlas.kernel.objects import Claim
from atlas.kernel.store import Store
from atlas.retrieval.drill import drill as default_drill
from atlas.retrieval.ladder import all_queries, build_ladder
from atlas.retrieval.loop import LoopConfig, LoopResult, run_loop
from atlas.retrieval.providers import default_registry
from atlas.retrieval.search import Candidate

AtomSpanPair = tuple[str, str, str]  # (atom_text, span_id, span_text)


@dataclass(frozen=True, slots=True)
class ResearchResult:
    claim: Claim
    loop_result: LoopResult
    atom_span_pairs: tuple[AtomSpanPair, ...]
    queries: tuple[str, ...]


def default_search(query: str) -> list[Candidate]:
    # A throttled/absent provider (e.g. S2 429 without a key) is logged and
    # skipped, not fatal — one flaky API must not crash the mission.
    def _skip(name: str, exc: Exception) -> None:
        import sys

        print(f"    [retrieval] provider {name} skipped: {type(exc).__name__}", file=sys.stderr)

    return default_registry().search_all(query, on_error=_skip)


def research_claim(
    claim: Claim,
    store: Store,
    fact_store: FactStore,
    *,
    search_fn=default_search,
    drill_fn=default_drill,
    loop_config: LoopConfig | None = None,
) -> ResearchResult:
    """Stage 2: build the concept ladder, run the retrieval loop, span the
    resulting candidates, and trace them into the mission."""
    ladder = build_ladder(claim.atom_text)
    queries = all_queries(ladder)

    loop_result = run_loop(claim.atom_text, queries, search_fn, drill_fn, loop_config)

    pairs: list[AtomSpanPair] = []
    for candidate in loop_result.candidates:
        text = candidate.abstract or candidate.title
        if not text:
            continue
        for span in spanify(text, doc_id=candidate.paper_id, doc_type="paper"):
            store.put(span)
            fact_store.record_span_traced(claim.mission_id, span.span_id, source="retrieval")
            pairs.append((claim.atom_text, span.span_id, span.text))

    return ResearchResult(
        claim=claim,
        loop_result=loop_result,
        atom_span_pairs=tuple(pairs),
        queries=tuple(queries),
    )
