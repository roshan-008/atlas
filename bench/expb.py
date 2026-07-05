"""Exp B — oracle-query retrieval harness. Isolates **bottleneck B**.

Exp A (bench/stage2.py) measured *canonicalization* (bottleneck A): can the
model recover the accepted name? It found strict-seminal recall ~0 even for the
24/37 concepts canonicalized correctly — which says the failure is downstream of
naming. Exp B tests that directly by holding canonicalization **perfect**: we
query with the ground-truth canonical name (the "oracle") and ask whether
retrieval surfaces the seminal paper. Any remaining recall gap is pure
retrieval-ranking, not naming.

=======================  PRE-REGISTRATION (Law 7)  =======================
Written BEFORE running. Decision rules fixed in advance.

Arms (oracle query = concept.canonical[0], perfect canonicalization):
  1. naive-keyword  — search_arxiv(oracle), arXiv `all:` + default relevance
                      sort, k=20. THE BASELINE.
  2. +drill         — naive hits' top-5 as seeds, expand via S2 citation graph
                      (references ∪ citations), pool = naive ∪ expansion.
  3. scoped-keyword — arXiv `ti:"oracle"` title-scoped, k=20 (exploratory).

Primary endpoint:  Δ strict-seminal recall (+drill − naive). Does citation-graph
  expansion reach seminal papers that keyword search cannot, given a perfect query?
Secondary:  any-acceptable recall per arm; n_drill_failed (S2 throttle/404 count,
  so a low drill result isn't silently a plumbing failure).
Exploratory:  scoped-keyword recall vs naive.

Decision rules:
  - "drill helps" == strict-seminal recall(+drill) − recall(naive) ≥ +0.15 (≥ ~6/37)
    AND n_drill_failed / n_drill_attempted < 0.5 (result is not throttle-dominated).
  - "drill neutral" == Δ in [0, 0.15): citation graph reaches some but is not the
    fix; keep as a component, do not headline.
  - "bottleneck B is not retrieval-reachability" == naive recall itself is already
    high (≥ 0.6): then the Exp A ~0 was a *query* artifact, not ranking — revisit.
  - scoped is reported for direction only; not used to make a keep/drop call.
Recall is "seminal id present anywhere in the arm's retrieved set" (sets differ in
size across arms by design; |set| and n_drill_failed are logged so the comparison
is honest). arXiv-id match is version-stripped; drill (S2) candidates matched via
externalIds.ArXiv (Candidate.arxiv_key()).
=========================================================================

Usage:  PYTHONPATH=src:. python -m bench.expb [out_dir] [--seeds 5] [--k 20]
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from atlas.retrieval.drill import drill
from atlas.retrieval.search import Candidate, search_arxiv

from bench.stage2 import GROUND_TRUTH, Concept
from bench.sweep import CachingClient, checkpointed_sweep


def _strict_hit(cands: list[Candidate], concept: Concept) -> bool:
    keys = {c.arxiv_key() for c in cands if c.arxiv_key()}
    return bool(keys & set(concept.key_arxiv_ids))


def _any_hit(cands: list[Candidate], concept: Concept) -> bool:
    keys = {c.arxiv_key() for c in cands if c.arxiv_key()}
    return bool(keys & set(concept.prior_art_ids))


@dataclass
class ArmResult:
    idea_id: str
    arm: str
    n_retrieved: int
    strict: bool
    any_acceptable: bool
    n_drill_failed: int = 0
    n_drill_ok: int = 0


def _naive(concept: Concept, *, k: int, client: httpx.Client) -> list[Candidate]:
    return search_arxiv(concept.canonical[0], max_results=k, client=client)


def _scoped(concept: Concept, *, k: int, client: httpx.Client) -> list[Candidate]:
    # title-scoped exact-ish phrase; arXiv wants the phrase quoted for ti:
    return search_arxiv(f'"{concept.canonical[0]}"', max_results=k, client=client, field="ti")


def _drill_pool(
    naive: list[Candidate], *, seeds: int, client: httpx.Client
) -> tuple[list[Candidate], int, int, dict[str, int]]:
    seed_papers = [c for c in naive[:seeds]]
    res = drill(seed_papers, client=client)
    # pool = naive hits first (their rank), then citation-graph expansion
    seen = set()
    pool: list[Candidate] = []
    for c in [*naive, *res.candidates]:
        key = c.arxiv_key() or c.paper_id
        if key not in seen:
            seen.add(key)
            pool.append(c)
    return pool, res.n_failed, res.n_ok, res.in_degree


def evaluate(concept: Concept, *, k: int, seeds: int, client: httpx.Client) -> list[ArmResult]:
    out: list[ArmResult] = []

    naive = _naive(concept, k=k, client=client)
    out.append(ArmResult(concept.idea_id, "naive", len(naive),
                          _strict_hit(naive, concept), _any_hit(naive, concept)))

    pool, n_failed, n_ok, _in_degree = _drill_pool(naive, seeds=seeds, client=client)
    out.append(ArmResult(concept.idea_id, "drill", len(pool),
                          _strict_hit(pool, concept), _any_hit(pool, concept),
                          n_drill_failed=n_failed, n_drill_ok=n_ok))

    try:
        scoped = _scoped(concept, k=k, client=client)
    except Exception:  # noqa: BLE001 — scoped is exploratory; a failure counts as empty
        scoped = []
    out.append(ArmResult(concept.idea_id, "scoped", len(scoped),
                         _strict_hit(scoped, concept), _any_hit(scoped, concept)))
    return out


def summarize(rows: list[ArmResult]) -> dict:
    arms = ("naive", "drill", "scoped")
    n = len({r.idea_id for r in rows})
    summ: dict = {"n": n, "arms": {}}
    for a in arms:
        ar = [r for r in rows if r.arm == a]
        summ["arms"][a] = {
            "strict": sum(r.strict for r in ar),
            "any": sum(r.any_acceptable for r in ar),
            "mean_retrieved": round(sum(r.n_retrieved for r in ar) / max(len(ar), 1), 1),
        }
    dr = [r for r in rows if r.arm == "drill"]
    summ["drill_edges_failed"] = sum(r.n_drill_failed for r in dr)
    summ["drill_edges_ok"] = sum(r.n_drill_ok for r in dr)
    summ["delta_strict_drill_minus_naive"] = (
        summ["arms"]["drill"]["strict"] - summ["arms"]["naive"]["strict"]
    )
    return summ


def _print(summ: dict) -> None:
    n = summ["n"]
    print(f"=== Exp B — oracle-query retrieval (n={n}) ===")
    print(f"{'arm':14}{'strict':>10}{'any':>10}{'mean|set|':>12}")
    for a in ("naive", "drill", "scoped"):
        d = summ["arms"][a]
        print(f"{a:14}{d['strict']:>4}/{n}{'':2}{d['any']:>4}/{n}{'':2}{d['mean_retrieved']:>12}")
    tot = summ["drill_edges_ok"] + summ["drill_edges_failed"]
    frac = summ["drill_edges_failed"] / tot if tot else 0.0
    print(f"\ndrill citation edges: ok={summ['drill_edges_ok']} "
          f"failed={summ['drill_edges_failed']} ({frac:.0%} failed)")
    d = summ["delta_strict_drill_minus_naive"]
    print(f"PRIMARY  Δ strict (drill − naive) = {d:+d}/{n} = {d/n:+.2f}  "
          f"[pre-reg: 'helps' if ≥ +0.15 and <50% edges failed]")


def main() -> None:
    args = sys.argv[1:]
    out_dir = Path(args[0]) if args and not args[0].startswith("-") else Path("expb_out")
    seeds = int(args[args.index("--seeds") + 1]) if "--seeds" in args else 5
    k = int(args[args.index("--k") + 1]) if "--k" in args else 20
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {"k": k, "seeds": seeds}
    with httpx.Client(timeout=90.0, follow_redirects=True) as raw_client:
        client = CachingClient(raw_client, out_dir / "http_cache")
        counter = {concept.idea_id: index for index, concept in enumerate(GROUND_TRUTH, 1)}

        def _eval_row(concept: Concept) -> dict:
            t0 = time.time()
            res = evaluate(concept, k=k, seeds=seeds, client=client)
            drill_r = next(r for r in res if r.arm == "drill")
            naive_r = next(r for r in res if r.arm == "naive")
            print(f"[{counter[concept.idea_id]:2}/{len(GROUND_TRUTH)}] {concept.idea_id:24} "
                  f"naive_strict={naive_r.strict!s:5} drill_strict={drill_r.strict!s:5} "
                  f"|pool|={drill_r.n_retrieved:3} dfail={drill_r.n_drill_failed} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            return {"arms": [asdict(item) for item in res]}

        grouped = checkpointed_sweep(
            list(GROUND_TRUTH), lambda concept: concept.idea_id, _eval_row,
            out_dir / "expb_rows.jsonl", config,
        )

    rows = [
        ArmResult(**arm)
        for group in grouped
        for arm in group["arms"]
    ]

    summ = summarize(rows)
    (out_dir / "expb_rows.json").write_text(
        json.dumps([r.__dict__ for r in rows], indent=2)
    )
    (out_dir / "expb_summary.json").write_text(json.dumps(summ, indent=2))
    print()
    _print(summ)
    print(f"\nwrote {out_dir/'expb_summary.json'}")


if __name__ == "__main__":
    main()
