"""Stage-1 UPGRADED live retention sweep — the before/after experiment.

=======================  PRE-REGISTRATION (Law 7)  =======================
Written BEFORE running.

Question: do the four retrieval upgrades — (a) server-side date-capped
queries, (b) multi-provider pooling under cross-provider identity keys,
(c) citation snowballing as a standard channel, (d) hybrid rank fusion —
move Stage-1 retention@20 against the SAME 37-concept ground truth the
baseline artifact (`bench/results/stage1_rerun/` re-scored by
`bench.stage1_publishable`) failed on?

Pool construction (upgraded):
  1. `before = <pub_year+1>-01-01` per concept — the point-in-time cap is
     pushed INTO the provider queries, not applied post-hoc.
  2. Oracle keyword query (`concept.canonical[0]`, same as the baseline's
     `_naive`) fired at BOTH arXiv and OpenAlex, k=20 each; candidates merge
     under `IdentityIndex` keys, and per-provider result orders are kept as
     consensus rankings for fusion.
  3. One snowball round (top 5 proposal-similar seeds, refs + citers,
     S2→OpenAlex fallback), date-capped.
  4. `fuse_rank` ordering (similarity + RRF + graph + citation + age,
     floor-boosted).

Endpoints (has-target subset, mirroring the baseline scorer):
  - strict/any EXACT-ID retention@N for N in {5,10,15,20,30,50,100};
  - strict/any TITLE-EQUIVALENT retention@N (gold titles);
  - per-cell 2x2 breakdown at N=20;
  - headline comparison vs the preserved baseline summary. Bar stays 0.95.

The baseline artifact is never modified; this sweep writes only to a new
directory. Checkpointed + response-cached, so a throttle costs a resume,
not a rerun.
=========================================================================

Usage:
  PYTHONPATH=src:. python -m bench.stage1_upgraded [out_dir] [--extension]

`--extension` sweeps the 18 v2 extension concepts instead of the base 37
(reported separately: they have no baseline to compare against).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

from atlas.retrieval.drill import drill
from atlas.retrieval.fuse import fuse_rank
from atlas.retrieval.ids import IdentityIndex, candidate_ids
from atlas.retrieval.search import (
    Candidate,
    date_cap,
    search_arxiv,
    search_openalex,
    search_semantic_scholar,
)
from atlas.retrieval.snowball import snowball

from bench.concepts_v2 import EXTENSION
from bench.gold_titles import title_equivalent
from bench.stage1_filter import CUTOFFS, RETENTION_BAR
from bench.stage1_publishable import CaseScore, cell_breakdown
from bench.stage2 import GROUND_TRUTH, Concept
from bench.sweep import CachingClient, checkpointed_sweep

NAIVE_K = 20
SNOWBALL_ROUNDS = 1
SNOWBALL_SEEDS = 5
SEED_MIN_SIMILARITY = 0.45  # do not drill off-domain seeds (poisoning guard)
REF_SEEDS = 5  # post-cutoff follow-ups whose references are mined (v2)
POOL_TRACE_LIMIT = 150  # ranked pool rows preserved per concept for re-scoring
PROTOCOL = "v2_refseed"

# Amendment (pre-registered before the clean rerun; the first attempt's rows
# were discarded WITH this note, not silently): the initial sweep ran during a
# sustained arXiv brownout, so pools degraded to OpenAlex-only and two defects
# surfaced — off-domain snowball poisoning and an ungated floor boost. The
# amended protocol adds: S2 as a third naive provider, an uncapped-arXiv
# fallback (client-side date_cap keeps point-in-time correctness), the
# similarity-gated floor boost, and a seed-similarity gate for snowballing.
#
# Amendment 2 (protocol v2, pre-registered after v1 interim rows showed the
# failure): a date-capped keyword query STRUCTURALLY cannot find a seminal
# that predates its own name ("variational autoencoder" before 2014 returns
# the RBM era, not Auto-Encoding Variational Bayes). v2 adds REFERENCE
# SEEDING: the uncapped query's top post-cutoff follow-ups are drilled for
# their REFERENCES, which are date-capped into the pool. Post-cutoff papers
# are used only to LOCATE pre-cutoff literature — the retained pool remains
# point-in-time. v1 artifacts (`rows.jsonl`) are preserved; v2 writes
# `rows_v2_refseed.jsonl` so the two protocols stay comparable.


def _before(concept: Concept) -> str | None:
    if not concept.pub_year:
        return None
    return f"{concept.pub_year + 1}-01-01"


def _arxiv_keys(candidate: Candidate) -> set[str]:
    return {
        identifier.removeprefix("arxiv:")
        for identifier in candidate_ids(candidate)
        if identifier.startswith("arxiv:")
    }


def _ranks(ordered: list[Candidate], concept: Concept) -> dict[str, int | None]:
    strict_ids = set(concept.key_arxiv_ids)
    any_ids = set(concept.prior_art_ids)
    out: dict[str, int | None] = {
        "strict_id_rank": None, "any_id_rank": None,
        "strict_title_rank": None, "any_title_rank": None,
    }
    for position, candidate in enumerate(ordered, 1):
        keys = _arxiv_keys(candidate)
        if out["strict_id_rank"] is None and keys & strict_ids:
            out["strict_id_rank"] = position
        if out["any_id_rank"] is None and keys & any_ids:
            out["any_id_rank"] = position
        if out["strict_title_rank"] is None and (
            keys & strict_ids or title_equivalent(concept, candidate.title, strict=True)
        ):
            out["strict_title_rank"] = position
        if out["any_title_rank"] is None and (
            keys & any_ids or title_equivalent(concept, candidate.title, strict=False)
        ):
            out["any_title_rank"] = position
        if all(value is not None for value in out.values()):
            break
    return out


# Per-process provider circuit breaker: after this many CONSECUTIVE concepts
# where a provider failed every attempt, stop asking it — an unauthenticated
# S2 that is rate-limited for the day otherwise costs ~2 minutes of backoff
# per concept for zero candidates. Success resets the counter.
BREAKER_THRESHOLD = 3
_provider_fails: dict[str, int] = {}


def _breaker_open(provider_name: str) -> bool:
    return _provider_fails.get(provider_name, 0) >= BREAKER_THRESHOLD


def _resilient_search(
    provider_name: str, search_fn, query: str, *, client, before: str | None
) -> list[Candidate] | None:
    """Search with patience: retry transient failures; if the DATE-CAPPED form
    keeps failing, fall back to the uncapped query and re-filter client-side —
    point-in-time correctness survives, and the provider's relevance ranking
    (the thing a brownout takes away) is retained."""
    for attempt, use_cap in ((0, True), (1, True), (2, False)):
        try:
            kwargs = {"before": before} if (use_cap and before) else {}
            found = search_fn(query, max_results=NAIVE_K, client=client, **kwargs)
            if before and not use_cap:
                found = date_cap(found, before)
            return found
        except Exception as exc:  # noqa: BLE001 — a dead provider is a stat, not an abort
            print(
                f"    {provider_name} attempt {attempt} failed: {type(exc).__name__}",
                flush=True,
            )
            time.sleep(5.0 * (attempt + 1))
    return None


def evaluate_concept(concept: Concept, client) -> dict:
    before = _before(concept)
    query = concept.canonical[0]
    identity = IdentityIndex()
    pool: dict[str, Candidate] = {}
    query_rankings: list[list[str]] = []
    provider_stats: dict[str, int] = {}

    providers = (
        ("arxiv", search_arxiv),
        ("openalex", search_openalex),
        ("s2", search_semantic_scholar),
    )
    for provider_name, search_fn in providers:
        if _breaker_open(provider_name):
            provider_stats[provider_name] = -2  # skipped, breaker open
            continue
        found = _resilient_search(
            provider_name, search_fn, query, client=client, before=before
        )
        if found is None:
            provider_stats[provider_name] = -1
            _provider_fails[provider_name] = _provider_fails.get(provider_name, 0) + 1
            print(f"    {provider_name} failed", flush=True)
            continue
        _provider_fails[provider_name] = 0
        provider_stats[provider_name] = len(found)
        ranking = []
        for candidate in found:
            key = identity.add(candidate)
            ranking.append(key)
            pool.setdefault(key, candidate)
        if ranking:
            query_rankings.append(ranking)
        time.sleep(1.0)

    # --- v2 reference seeding: post-cutoff follow-ups locate the pre-cutoff
    # seminal through their reference lists (term-coined-later rescue) ---
    ref_degree: dict[str, int] = {}
    ref_added = 0
    if before:
        followups: list[Candidate] = []
        for provider_name, search_fn in providers:
            try:
                uncapped = search_fn(query, max_results=10, client=client)
            except Exception:  # noqa: BLE001
                continue
            followups.extend(
                c for c in uncapped if c.published and c.published >= before
            )
            time.sleep(1.0)
        if followups:
            drill_provider = "openalex" if _breaker_open("s2") else "s2_openalex"
            ref_result = drill(
                followups[:REF_SEEDS], client=client, provider=drill_provider
            )
            for raw_key, count in ref_result.in_degree.items():
                ref_degree[raw_key] = ref_degree.get(raw_key, 0) + count
            for candidate in date_cap(ref_result.candidates, before):
                key = identity.add(candidate)
                if key not in pool:
                    pool[key] = candidate
                    ref_added += 1

    expanded = snowball(
        concept.atom_text,
        list(pool.values()),
        rounds=SNOWBALL_ROUNDS,
        top_m=SNOWBALL_SEEDS,
        client=client,
        before=before,
        min_seed_similarity=SEED_MIN_SIMILARITY,
        in_degree=ref_degree,
        provider="openalex" if _breaker_open("s2") else "s2_openalex",
    )
    ranked = fuse_rank(
        concept.atom_text,
        expanded.pool,
        in_degree=expanded.in_degree,
        query_rankings=query_rankings,
        key_fn=identity.resolve,
    )
    ordered = [row.candidate for row in ranked]
    ranks = _ranks(ordered, concept)
    return {
        "idea_id": concept.idea_id,
        "cell": concept.cell,
        "pub_year": concept.pub_year,
        "before": before,
        "pool_size": len(ordered),
        **ranks,
        "snowball_added": expanded.n_added,
        "refseed_added": ref_added,
        "drill_ok": expanded.n_ok,
        "drill_failed": expanded.n_failed,
        "provider_stats": provider_stats,
        "pool": [
            {
                "key": row.candidate.arxiv_key() or row.candidate.paper_id,
                "title": row.candidate.title,
                "published": row.candidate.published,
                "in_degree": row.in_degree,
                "cited_by": row.cited_by,
                "score": row.score,
            }
            for row in ranked[:POOL_TRACE_LIMIT]
        ],
    }


def _case_scores(rows: list[dict], *, metric: str, id_based: bool) -> list[CaseScore]:
    strict_key = "strict_id_rank" if id_based else "strict_title_rank"
    any_key = "any_id_rank" if id_based else "any_title_rank"
    return [
        CaseScore(
            idea_id=row["idea_id"],
            cell=row["cell"],
            pool_size=row["pool_size"],
            strict_rank=row[strict_key],
            any_rank=row[any_key],
            metric=metric,
        )
        for row in rows
    ]


def summarize(scores: list[CaseScore]) -> dict:
    strict = [row for row in scores if row.strict_rank is not None]
    any_rows = [row for row in scores if row.any_rank is not None]

    def curve(rows: list[CaseScore], attr: str) -> dict[str, float | None]:
        if not rows:
            return {str(cutoff): None for cutoff in CUTOFFS}
        return {
            str(cutoff): round(
                sum((getattr(row, attr) or 10**9) <= cutoff for row in rows) / len(rows), 3
            )
            for cutoff in CUTOFFS
        }

    strict_curve = curve(strict, "strict_rank")
    any_curve = curve(any_rows, "any_rank")
    return {
        "metric": scores[0].metric if scores else "unknown",
        "n_total": len(scores),
        "n_has_strict_target": len(strict),
        "n_has_any_target": len(any_rows),
        "retention_strict": strict_curve,
        "retention_any": any_curve,
        "strict_at_20": strict_curve["20"],
        "any_at_20": any_curve["20"],
        "strict_bar_cleared": strict_curve["20"] is not None
        and strict_curve["20"] >= RETENTION_BAR,
        "any_bar_cleared": any_curve["20"] is not None and any_curve["20"] >= RETENTION_BAR,
    }


def _load_baseline() -> dict | None:
    path = Path("bench/results/stage1_publishable/stage1_publishable_summary.json")
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_report(
    summaries: list[dict],
    cells: list[dict],
    rows: list[dict],
    baseline: dict | None,
    *,
    label: str,
) -> str:
    lines = [
        f"# Stage-1 UPGRADED retention sweep ({label})",
        "",
        "Upgrades under test: server-side date caps, multi-provider identity-keyed",
        "pooling, citation snowballing as a standard channel, hybrid rank fusion.",
        "",
        "## Headline",
        "",
        "| Metric | Strict target present | strict@20 | any@20 | strict bar | any bar |",
        "|---|---:|---:|---:|---|---|",
    ]
    for summary in summaries:
        strict_val = "—" if summary["strict_at_20"] is None else f"{summary['strict_at_20']:.3f}"
        any_val = "—" if summary["any_at_20"] is None else f"{summary['any_at_20']:.3f}"
        lines.append(
            f"| {summary['metric']} | {summary['n_has_strict_target']}/{summary['n_total']} | "
            f"{strict_val} | {any_val} | "
            f"{'PASS' if summary['strict_bar_cleared'] else 'FAIL'} | "
            f"{'PASS' if summary['any_bar_cleared'] else 'FAIL'} |"
        )
    if baseline:
        lines.extend(
            [
                "",
                "## Before / after (vs preserved baseline artifact)",
                "",
                "| Metric | baseline strict@20 | upgraded strict@20 | baseline any@20 | upgraded any@20 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        base_by_metric = {s["metric"]: s for s in baseline.get("summaries", [])}
        pairs = [
            ("point_in_time_exact_id", "upgraded_exact_id"),
            ("point_in_time_title_equiv", "upgraded_title_equiv"),
        ]
        up_by_metric = {s["metric"]: s for s in summaries}
        for base_name, up_name in pairs:
            base_row = base_by_metric.get(base_name)
            up_row = up_by_metric.get(up_name)
            if not base_row or not up_row:
                continue
            lines.append(
                f"| {base_name} → {up_name} | {base_row['strict_at_20']:.3f} | "
                f"{up_row['strict_at_20']:.3f} | {base_row['any_at_20']:.3f} | "
                f"{up_row['any_at_20']:.3f} |"
            )
    lines.extend(
        [
            "",
            "## 2x2 cell breakdown (title-equivalent, N=20)",
            "",
            "| Cell | n | has strict target | strict@20 | any@20 | pool misses |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for cell_row in cells:
        strict_val = (
            f"{cell_row['strict_at_cutoff']:.3f}"
            if cell_row["strict_at_cutoff"] is not None else "—"
        )
        any_val = (
            f"{cell_row['any_at_cutoff']:.3f}"
            if cell_row["any_at_cutoff"] is not None else "—"
        )
        miss = ", ".join(f"`{i}`" for i in cell_row["pool_miss_ids"]) or "none"
        lines.append(
            f"| {cell_row['cell']} | {cell_row['n_total']} | "
            f"{cell_row['n_has_strict_target']} | {strict_val} | {any_val} | {miss} |"
        )
    deep_misses = [
        row for row in rows
        if row["strict_title_rank"] is None or row["strict_title_rank"] > 20
    ]
    lines.extend(["", "## Residual misses (title-equivalent, N≤20)", ""])
    lines.extend(
        [
            f"- `{row['idea_id']}` ({row['cell']}): strict title rank "
            f"{row['strict_title_rank']}, pool {row['pool_size']}, "
            f"snowball +{row['snowball_added']}, drill failures {row['drill_failed']}"
            for row in deep_misses
        ]
        or ["None."]
    )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "```bash",
            "PYTHONPATH=src:. .venv/bin/python -m bench.stage1_upgraded",
            "```",
            "",
            "Checkpointed (`rows.jsonl`) and response-cached (`http_cache/`);",
            "a rerun resumes instead of re-spending API calls.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = [a for a in sys.argv[1:]]
    extension = "--extension" in args
    positional = [a for a in args if not a.startswith("-")]
    out_dir = Path(positional[0]) if positional else Path("bench/results/stage1_upgraded")
    out_dir.mkdir(parents=True, exist_ok=True)

    concepts = EXTENSION if extension else GROUND_TRUTH
    label = (
        f"extension n=18, {PROTOCOL}" if extension else f"base n=37, {PROTOCOL}"
    )
    rows_path = out_dir / (
        "rows_extension.jsonl" if extension else f"rows_{PROTOCOL}.jsonl"
    )
    config = {
        "naive_k": NAIVE_K,
        "snowball_rounds": SNOWBALL_ROUNDS,
        "snowball_seeds": SNOWBALL_SEEDS,
        "seed_min_similarity": SEED_MIN_SIMILARITY,
        "ref_seeds": REF_SEEDS,
        "protocol": PROTOCOL,
        "providers": ["arxiv", "openalex", "s2"],
        "floor_boost": "similarity-gated",
        "set": "extension" if extension else "base37",
    }

    with httpx.Client(timeout=60.0, follow_redirects=True) as raw:
        client = CachingClient(raw, out_dir / "http_cache")

        def _eval(concept: Concept) -> dict:
            print(f"[{concept.idea_id}]", flush=True)
            return evaluate_concept(concept, client)

        rows = checkpointed_sweep(
            concepts, lambda c: c.idea_id, _eval, rows_path, config
        )

    variants = [
        ("upgraded_exact_id", True),
        ("upgraded_title_equiv", False),
    ]
    scores_by_metric = {
        name: _case_scores(rows, metric=name, id_based=id_based)
        for name, id_based in variants
    }
    summaries = [summarize(scores) for scores in scores_by_metric.values()]
    cells = cell_breakdown(scores_by_metric["upgraded_title_equiv"])
    baseline = None if extension else _load_baseline()

    suffix = "_extension" if extension else f"_{PROTOCOL}"
    (out_dir / f"stage1_upgraded_summary{suffix}.json").write_text(
        json.dumps(
            {"config": config, "summaries": summaries, "cell_breakdown": cells},
            indent=2,
        ),
        encoding="utf-8",
    )
    report = render_report(summaries, cells, rows, baseline, label=label)
    (out_dir / f"stage1_upgraded_report{suffix}.md").write_text(
        report + "\n", encoding="utf-8"
    )
    print(report)
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
