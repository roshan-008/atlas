"""Composed end-to-end pipeline — the decisive unknown after Exp A + Exp B.

Exp A measured canonicalization in isolation (0.65 recognized; recent×coined
broken). Exp B measured retrieval+drill on ORACLE queries (0.81 strict-seminal).
Neither measured the COMPOSED system: real canonicalization feeding its own
(often wrong) queries into retrieval and drill. The end-to-end number is unknown
and is NOT 0.81 — a wrong name pools tangential papers, and it is an open
question whether those tangential papers' citation graphs still reach the
seminal work.

Pipeline (frozen-v1 = single cold canonicalization; verify layered optionally):
    build_ladder(atom) -> top-k model queries -> search_arxiv (naive pool)
      -> drill top-5 naive seeds via citation graph -> combined pool -> score.

=======================  PRE-REGISTRATION (Law 7)  =======================
Written BEFORE running. The seed pool that drill expands comes from the MODEL's
canonical query (query #1), so a mis-canonicalized concept drills from tangential
seeds — the poisoning risk.

Independence prediction:
    composed strict-recall ≈ P(recognized) × P(drill | oracle)
                           ≈ 0.65 × 0.81 ≈ 0.53
  i.e. a wrong canonicalization wastes the retrieval (≈0 contribution) and a
  right one performs like the oracle (0.81). Deviations are the finding:
    - BELOW ~0.53  -> bad queries POISON drill's seed pool: tangential pools do
      not cite the seminal paper, so even the recognized fraction underperforms
      oracle or the not-recognized fraction contributes ~0. Bottleneck-A residual
      matters end-to-end; arm 5 (search-grounding) is a recall fix.
    - ABOVE ~0.53  -> drill RESCUES weak queries: tangential-but-ML pools still
      cite foundational work, so not-recognized concepts still reach the seminal.
      Bottleneck-A's practical cost shrinks; arm 5 becomes precision/rank, not recall.

Decomposition reported (this is the mechanism, not just the headline):
    drill-strict | recognized      (expected ≈ oracle 0.81)
    drill-strict | NOT-recognized  (the rescue number — the whole question)
Endpoints: strict-seminal + any-acceptable recall over (a) naive model-query
pool and (b) drill pool. Verify gate OFF for the headline (keeps the number
interpretable as canonicalization→retrieve→drill); `--verify` layers it.
=========================================================================

Seed-quality variant:
    --seed-mode canonical keeps the full naive pool from all model queries but
    drills only from hits returned by canonical-name queries. This tests the
    measured alias-seed penalty (correct_canonical 0.65 vs correct_alias 0.29)
    without changing the canonicalizer itself.

Usage:  PYTHONPATH=src:. python -m bench.compose [out_dir] [--max-queries 8]
        [--per-query 10] [--seeds 5] [--seed-mode all|canonical]
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import httpx

from atlas.retrieval.drill import drill
from atlas.retrieval.ladder import all_queries, build_ladder
from atlas.retrieval.search import Candidate, search_arxiv

from bench.expb import _any_hit, _strict_hit
from bench.stage2 import GROUND_TRUTH, Concept, classify_canonicalization
from bench.sweep import CachingClient, checkpointed_sweep

INDEPENDENCE_PREDICTION = 0.53  # 0.65 recognized × 0.81 oracle-drill
SeedMode = Literal["all", "canonical"]


@dataclass
class ComposeRow:
    idea_id: str
    cell: str
    outcome: str            # canonicalization outcome (frozen-v1)
    recognized: bool        # correct_canonical or correct_alias
    generated_q1: str       # the seed query (model's top canonical)
    naive_strict: bool
    naive_any: bool
    drill_strict: bool
    drill_any: bool
    naive_pool: int
    drill_pool: int
    n_drill_failed: int
    n_drill_ok: int
    seed_mode: str = "all"
    seed_pool: int = 0


def _naive_pool(queries: list[str], *, per_query: int, client: httpx.Client) -> list[Candidate]:
    seen: set[str] = set()
    pool: list[Candidate] = []
    for q in queries:
        try:
            hits = search_arxiv(q, max_results=per_query, client=client)
        except Exception:  # noqa: BLE001 — a dead query contributes nothing
            continue
        for c in hits:
            key = c.arxiv_key() or c.paper_id
            if key and key not in seen:
                seen.add(key)
                pool.append(c)
    return pool


def _drill_pool(
    naive: list[Candidate],
    seed_pool: list[Candidate],
    *,
    seeds: int,
    client: httpx.Client,
):
    res = drill(seed_pool[:seeds], client=client)
    seen: set[str] = set()
    pool: list[Candidate] = []
    for c in [*naive, *res.candidates]:
        key = c.arxiv_key() or c.paper_id
        if key not in seen:
            seen.add(key)
            pool.append(c)
    return pool, res.n_failed, res.n_ok


def evaluate(concept: Concept, *, max_queries: int, per_query: int, seeds: int,
             client: httpx.Client, seed_mode: SeedMode = "all") -> ComposeRow:
    ladder = build_ladder(concept.atom_text)
    outcome = classify_canonicalization(concept, ladder.canonical_names)
    queries = all_queries(ladder)[:max_queries]
    q1 = queries[0] if queries else ""

    naive = _naive_pool(queries, per_query=per_query, client=client)
    if seed_mode == "canonical":
        canonical_queries = list(dict.fromkeys(q for q in ladder.canonical_names if q.strip()))
        seed_pool = _naive_pool(canonical_queries, per_query=per_query, client=client)
    else:
        seed_pool = naive
    pool, n_failed, n_ok = _drill_pool(naive, seed_pool, seeds=seeds, client=client)

    return ComposeRow(
        idea_id=concept.idea_id, cell=concept.cell, outcome=outcome,
        recognized=outcome.startswith("correct"), generated_q1=q1,
        naive_strict=_strict_hit(naive, concept), naive_any=_any_hit(naive, concept),
        drill_strict=_strict_hit(pool, concept), drill_any=_any_hit(pool, concept),
        naive_pool=len(naive), drill_pool=len(pool),
        n_drill_failed=n_failed, n_drill_ok=n_ok,
        seed_mode=seed_mode, seed_pool=len(seed_pool),
    )


def summarize(rows: list[ComposeRow]) -> dict:
    n = len(rows)
    rec = [r for r in rows if r.recognized]
    notrec = [r for r in rows if not r.recognized]
    comp = sum(r.drill_strict for r in rows)
    s = {
        "n": n,
        "independence_prediction": INDEPENDENCE_PREDICTION,
        "composed_drill_strict": comp,
        "composed_drill_strict_rate": round(comp / n, 3),
        "composed_naive_strict": sum(r.naive_strict for r in rows),
        "composed_drill_any": sum(r.drill_any for r in rows),
        "recognized_n": len(rec),
        "drill_strict_given_recognized": sum(r.drill_strict for r in rec),
        "drill_strict_given_recognized_rate": round(
            sum(r.drill_strict for r in rec) / len(rec), 3) if rec else None,
        "drill_strict_given_NOT_recognized": sum(r.drill_strict for r in notrec),
        "drill_strict_given_NOT_recognized_rate": round(
            sum(r.drill_strict for r in notrec) / len(notrec), 3) if notrec else None,
        "drill_edges_failed": sum(r.n_drill_failed for r in rows),
        "drill_edges_ok": sum(r.n_drill_ok for r in rows),
        "seed_mode": rows[0].seed_mode if rows else "unknown",
        "mean_seed_pool": round(sum(r.seed_pool for r in rows) / n, 1) if rows else 0.0,
    }
    s["delta_vs_independence"] = round(s["composed_drill_strict_rate"] - INDEPENDENCE_PREDICTION, 3)
    s["verdict"] = (
        "drill RESCUES weak queries (above independence)" if s["delta_vs_independence"] > 0.07
        else "bad queries POISON seed pool (below independence)" if s["delta_vs_independence"] < -0.07
        else "≈ independent (stages neither help nor poison each other)"
    )
    return s


def _print(s: dict) -> None:
    n = s["n"]
    print(f"\n=== Composed pipeline (n={n}, frozen-v1 canonicalization) ===")
    print(f"seed mode             : {s.get('seed_mode', 'unknown')} "
          f"(mean seed pool {s.get('mean_seed_pool', 0.0)})")
    print(f"composed naive-strict : {s['composed_naive_strict']}/{n} = {s['composed_naive_strict']/n:.2f}")
    print(f"composed DRILL-strict : {s['composed_drill_strict']}/{n} = {s['composed_drill_strict_rate']:.2f}"
          f"   [independence pred {s['independence_prediction']}]")
    print(f"  Δ vs independence   : {s['delta_vs_independence']:+.2f}  -> {s['verdict']}")
    print(f"\n  drill-strict | recognized     : {s['drill_strict_given_recognized']}/{s['recognized_n']}"
          f" = {s['drill_strict_given_recognized_rate']}   (expected ≈ oracle 0.81)")
    nr = n - s["recognized_n"]
    print(f"  drill-strict | NOT recognized : {s['drill_strict_given_NOT_recognized']}/{nr}"
          f" = {s['drill_strict_given_NOT_recognized_rate']}   (THE RESCUE NUMBER)")
    tot = s["drill_edges_ok"] + s["drill_edges_failed"]
    print(f"\ndrill edges: ok={s['drill_edges_ok']} failed={s['drill_edges_failed']} "
          f"({s['drill_edges_failed']/tot:.0%} failed)")


def main() -> None:
    args = sys.argv[1:]
    out_dir = Path(args[0]) if args and not args[0].startswith("-") else Path("compose_out")
    def _opt(name, default):
        return int(args[args.index(name) + 1]) if name in args else default
    max_q, per_q, seeds = _opt("--max-queries", 8), _opt("--per-query", 10), _opt("--seeds", 5)
    seed_mode: SeedMode = "all"
    if "--seed-mode" in args:
        raw_seed_mode = args[args.index("--seed-mode") + 1]
        if raw_seed_mode not in ("all", "canonical"):
            raise SystemExit("--seed-mode must be 'all' or 'canonical'")
        seed_mode = raw_seed_mode  # type: ignore[assignment]
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {"max_queries": max_q, "per_query": per_q, "seeds": seeds, "seed_mode": seed_mode}
    with httpx.Client(timeout=90.0, follow_redirects=True) as raw_client:
        client = CachingClient(raw_client, out_dir / "http_cache")
        counter = {concept.idea_id: index for index, concept in enumerate(GROUND_TRUTH, 1)}

        def _eval_row(concept: Concept) -> dict:
            t0 = time.time()
            row = evaluate(
                concept,
                max_queries=max_q,
                per_query=per_q,
                seeds=seeds,
                client=client,
                seed_mode=seed_mode,
            )
            print(f"[{counter[concept.idea_id]:2}/{len(GROUND_TRUTH)}] {concept.idea_id:24} "
                  f"{'REC' if row.recognized else '---'} naive={row.naive_strict!s:5} "
                  f"drill={row.drill_strict!s:5} |pool|={row.drill_pool:3} "
                  f"seed|={row.seed_pool:3} dfail={row.n_drill_failed} "
                  f"q1='{row.generated_q1[:32]}' ({time.time()-t0:.0f}s)",
                  flush=True)
            return asdict(row)

        raw_rows = checkpointed_sweep(
            list(GROUND_TRUTH), lambda concept: concept.idea_id, _eval_row,
            out_dir / "compose_rows.jsonl", config,
        )

    rows = [ComposeRow(**{k: v for k, v in row.items() if k != "_key"}) for row in raw_rows]

    summ = summarize(rows)
    (out_dir / "compose_rows.json").write_text(json.dumps([asdict(r) for r in rows], indent=2))
    (out_dir / "compose_summary.json").write_text(json.dumps(summ, indent=2))
    _print(summ)
    print(f"\nwrote {out_dir/'compose_summary.json'}")


if __name__ == "__main__":
    main()
