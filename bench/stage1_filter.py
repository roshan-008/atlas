"""Stage 1 — high-recall relevance filter, retention sweep. Not a recall
experiment (Exp A/B/compose already own that question) — this asks the
*precision-side* question those left open: Exp B's drill pools average 357
candidates (`bench/results/expb/`), far too many for an LLM reviewer to reason
over per claim. Given a pool that already contains the known-relevant paper(s),
how far can a cheap, no-LLM cut (SPECTER cosine similarity to the proposal)
shrink the pool before it loses them?

This is deliberately scoped as a **retention** question, not a recall question:
Stage 1's job (per the frozen v2 architecture) is "don't throw away anything
that might matter," so the metric that matters is how much of the *already-
present* relevant signal survives a depth cut — not whether the cut can find
new relevant papers the retrieval arm didn't already surface.

=======================  PRE-REGISTRATION (Law 7)  =======================
Written BEFORE running.

Pool construction: oracle-query naive + drill, reusing `bench.expb`'s
`_naive`/`_drill_pool` — the same construction that gave Exp B its best
recall (30/37 strict-seminal). Denominator for retention is NOT n=37: it is
the subset of concepts whose pool already contains the target (per Exp B,
30/37 strict-seminal, ~35/37 any-acceptable) — a filter cannot retain what
retrieval never found, and reporting against the full 37 would conflate a
Stage 1 failure with an Exp B/upstream-retrieval failure that isn't Stage 1's
to fix.

Ranking signal: SPECTER cosine similarity of each pool candidate's
"title. abstract" against the proposal atom_text (no LLM, reuses
`retrieval.embed.embed_texts`, same model as the Query Validation gate),
fused with graph/lineage features from the drill pool. Floor-qualified
in-pool citation nodes (`drill.DrillResult.in_degree >= IN_DEGREE_FLOOR`)
still jump above non-floor candidates, but the non-floor remainder is now a
deduplicated interleave of semantic similarity, in-pool degree and older
citation-neighborhood candidates. The first correction's simple floor rescued
LoRA/RAG but a live diagnostic showed GCN/Dropout can sit at in_degree=1 with
5 seeds, so "floor only" is not a sufficient ranker.

Endpoints (evaluated only over the has-target subset, both strict-seminal and
any-acceptable reported separately):
  1. RETENTION@N for N in {5, 10, 15, 20, 30, 50, 100, full} — fraction of the
     has-target subset whose target is still within the top-N after re-ranking
     by similarity.
  2. Chosen cut = smallest N with retention >= 0.95 (directional bar, matching
     this project's other n<40 thresholds). If no N below "full" clears 0.95,
     that is itself the finding — report the shortfall rather than silently
     picking the least-bad N.
  3. Compression ratio at the chosen cut = chosen_N / mean_pool_size — the
     number that matters for reviewer cost, reported alongside retention so a
     cut is never presented as free.
=========================================================================

Usage:  PYTHONPATH=src:. python -m bench.stage1_filter [out_dir] [--seeds 5]
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from atlas.retrieval.embed import embed_texts
from atlas.retrieval.rank import rank_candidates
from atlas.retrieval.search import Candidate

from bench.expb import _drill_pool, _naive
from bench.stage2 import GROUND_TRUTH, Concept
from bench.sweep import CachingClient, checkpointed_sweep

CUTOFFS = [5, 10, 15, 20, 30, 50, 100]
RETENTION_BAR = 0.95
IN_DEGREE_FLOOR = 2  # >=2 drill-seed hops -> strong graph-lineage signal


def _point_in_time_pool(concept: Concept, pool: list[Candidate]) -> list[Candidate]:
    """Drop papers published after the method's introduction year.

    Retro-novelty/retention is point-in-time by construction. Keeping future
    papers in the candidate pool can push the true prior-art paper below the
    reviewer cut and creates an artificial failure. Undated records are kept
    conservatively.
    """

    if not concept.pub_year:
        return pool
    cutoff = f"{concept.pub_year + 1:04d}-01-01"
    return [
        candidate
        for candidate in pool
        if candidate.published is None or candidate.published < cutoff
    ]


def _rank_by_similarity(
    proposal: str, pool: list[Candidate], in_degree: dict[str, int],
    *, embed=embed_texts, floor: int = IN_DEGREE_FLOOR,
) -> list[Candidate]:
    return [
        ranked.candidate
        for ranked in rank_candidates(
            proposal, pool, in_degree, embed=embed, floor=floor
        )
    ]


@dataclass
class PoolResult:
    idea_id: str
    pool_size: int
    has_strict_target: bool
    has_any_target: bool
    strict_rank: int | None  # 1-indexed position after re-ranking, None if absent
    any_rank: int | None


def evaluate(
    concept: Concept, *, seeds: int, client: httpx.Client
) -> tuple[PoolResult, list[dict]]:
    naive = _naive(concept, k=20, client=client)
    pool, _n_failed, _n_ok, in_degree = _drill_pool(naive, seeds=seeds, client=client)
    pool = _point_in_time_pool(concept, pool)
    ranked = _rank_by_similarity(concept.atom_text, pool, in_degree)

    def _find_rank(ids: tuple[str, ...]) -> int | None:
        idset = set(ids)
        for i, c in enumerate(ranked, 1):
            if (c.arxiv_key() or "") in idset:
                return i
        return None

    strict_rank = _find_rank(concept.key_arxiv_ids)
    any_rank = _find_rank(concept.prior_art_ids)
    result = PoolResult(
        idea_id=concept.idea_id, pool_size=len(pool),
        has_strict_target=strict_rank is not None, strict_rank=strict_rank,
        has_any_target=any_rank is not None, any_rank=any_rank,
    )
    # Persist raw pool + in_degree so future ranker changes (e.g. rebalancing
    # the floor, or a fuller blend) are a rescore against this file, not
    # another live sweep — the gap that made the in-degree fix require a
    # rerun instead of an offline rescore in the first place.
    pool_rows = [
        {
            "key": c.arxiv_key() or c.paper_id,
            "title": c.title,
            "published": c.published,
            "source": c.source,
            "in_degree": in_degree.get(c.arxiv_key() or c.paper_id, 0),
        }
        for c in ranked
    ]
    return result, pool_rows


def summarize(results: list[PoolResult]) -> dict:
    strict_subset = [r for r in results if r.has_strict_target]
    any_subset = [r for r in results if r.has_any_target]
    mean_pool = sum(r.pool_size for r in results) / len(results)

    def retention_curve(subset: list[PoolResult], rank_attr: str) -> dict[int, float]:
        n = len(subset)
        return {
            N: round(sum(getattr(r, rank_attr) <= N for r in subset) / n, 3) if n else None
            for N in CUTOFFS
        }

    strict_curve = retention_curve(strict_subset, "strict_rank")
    any_curve = retention_curve(any_subset, "any_rank")

    def chosen_cut(curve: dict[int, float]) -> int | None:
        for N in CUTOFFS:
            if curve[N] is not None and curve[N] >= RETENTION_BAR:
                return N
        return None

    strict_cut = chosen_cut(strict_curve)
    return {
        "n_total": len(results), "mean_pool_size": round(mean_pool, 1),
        "n_has_strict_target": len(strict_subset), "n_has_any_target": len(any_subset),
        "retention_strict": strict_curve, "retention_any": any_curve,
        "chosen_cut_strict": strict_cut,
        "compression_ratio_at_cut": round(strict_cut / mean_pool, 3) if strict_cut else None,
    }


def _print(s: dict) -> None:
    print(f"\n=== Stage 1 retention sweep (n={s['n_total']}, mean pool={s['mean_pool_size']}) ===")
    print(f"has strict target: {s['n_has_strict_target']}/{s['n_total']}  "
          f"has any target: {s['n_has_any_target']}/{s['n_total']}")
    print(f"\n{'cutoff':>8}" + "".join(f"{N:>8}" for N in CUTOFFS))
    print(f"{'strict':>8}" + "".join(f"{v:>8.2f}" if v is not None else f"{'--':>8}"
                                       for v in s["retention_strict"].values()))
    print(f"{'any':>8}" + "".join(f"{v:>8.2f}" if v is not None else f"{'--':>8}"
                                    for v in s["retention_any"].values()))
    if s["chosen_cut_strict"]:
        print(f"\nCHOSEN CUT (strict, >= {RETENTION_BAR} retention): N={s['chosen_cut_strict']} "
              f"(compression {s['compression_ratio_at_cut']:.2f}x mean pool)")
    else:
        print(f"\nNo cutoff <= {CUTOFFS[-1]} clears the {RETENTION_BAR} retention bar for strict-seminal.")


def main() -> None:
    args = sys.argv[1:]
    out_dir = Path(args[0]) if args and not args[0].startswith("-") else Path("stage1_out")
    seeds = int(args[args.index("--seeds") + 1]) if "--seeds" in args else 5
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "seeds": seeds,
        "in_degree_floor": IN_DEGREE_FLOOR,
        "ranker": "specter_graph_age_interleave_v2",
        "point_in_time": True,
    }

    with httpx.Client(timeout=90.0) as raw_client:
        client = CachingClient(raw_client, out_dir / "http_cache")

        def _eval_row(concept: Concept) -> dict:
            r, pool_rows = evaluate(concept, seeds=seeds, client=client)
            print(f"{concept.idea_id:24} pool={r.pool_size:3} "
                  f"strict_rank={r.strict_rank} any_rank={r.any_rank}", flush=True)
            return {**asdict(r), "pool": pool_rows}

        rows = checkpointed_sweep(
            list(GROUND_TRUTH), lambda c: c.idea_id, _eval_row,
            out_dir / "stage1_rows.jsonl", config,
        )

    results = [
        PoolResult(**{k: v for k, v in row.items() if k not in ("pool", "_key")})
        for row in rows
    ]
    summ = summarize(results)
    (out_dir / "stage1_rows.json").write_text(json.dumps(rows, indent=2))
    (out_dir / "stage1_summary.json").write_text(json.dumps(summ, indent=2))
    _print(summ)
    print(f"\nwrote {out_dir/'stage1_summary.json'}")


if __name__ == "__main__":
    main()
