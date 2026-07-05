# Atlas plan of record — numbers before new features

Atlas is being optimized as a miniature AI research platform, not an agent demo.
That means typed interfaces, event logs, reproducible artifacts, and measured
module quality matter more than adding another capability.

## Current measured baseline

| Component | Current result | Status |
|---|---:|---|
| Composed retrieval baseline | 18/37 strict = 0.486 | number to beat |
| Stage-1 cosine-only filter | strict bar only at N=100/356 | failed |
| Stage-1 rerun artifact | strict@20 = 0.867, any@20 = 0.900 | floor-only still failed |
| Stage-1 v2 offline rescore (SPECTER, title-only) | strict@20 = 0.867, any@20 = 0.900 | ranker-v2 reproduces rerun; BAR NOT CLEARED |
| Stage-1 v2 offline rescore (lexical, title-only) | strict@20 = 0.833, any@20 = 0.867 | conservative floor; BAR NOT CLEARED |
| Exp B oracle drill | 30/37 strict | retrieval can work with good seeds |

Offline rescore verdict (`bench.stage1_rescore`, no network): ranker-v2 on the
preserved title-only pool does **not** clear the strict ≥0.95 bar. The remaining
two numbers — canonical-only seed delta and the composed re-run vs 0.486 — are
gated on a live `S2_API_KEY` (there is no compose HTTP cache to replay), so they
cannot be produced offline. That key is the one missing input.

Do not claim a new headline number until the relevant artifact exists.

## Immediate sequence

1. **Inspect `bench/results/stage1_rerun/`.**
   - Done if `stage1_summary.json` exists.
   - Decision: if strict retention is already ≥0.95 at N≤20 and
     any-acceptable does not regress, report the number. Otherwise rescore or
     rerun.

2. **Offline rescore Stage-1 rerun with current ranker.**
   - Command:
     ```bash
     PYTHONPATH=src:. python -m bench.stage1_rescore \
       bench/results/stage1_rerun/stage1_rows.json \
       bench/results/stage1_rerun_v2_rescore
     ```
   - This uses preserved titles + in-degree only. It is conservative because
     the old artifact does not preserve abstracts or publication dates.

3. **Set an S2 API key before live sweeps.**
   - Required environment check:
     ```bash
     test -n "$S2_API_KEY" || echo "Missing S2_API_KEY"
     ```
   - Atlas already passes the key through `search.py`.
   - Without the key, live sweeps remain possible but slow/throttle-prone.

4. **Run the true Stage-1 ranker-v2 live sweep if offline rescore misses.**
   - Pre-registered bar: strict-seminal retention ≥0.95 at N≤20.
   - Guardrail: report any-acceptable retention alongside strict; if strict
     improves by over-prioritizing old famous papers while any-acceptable
     regresses, the ranker is not shippable.
   - Command:
     ```bash
     PYTHONPATH=src:. python -m bench.stage1_filter bench/results/stage1_v2 --seeds 5
     ```

5. **Run canonical-only seeding.**
   - Keep the full model-query naive pool.
   - Seed citation drilling only from canonical-name query hits.
   - This targets the measured alias-seed penalty: correct-canonical drill
     11/17 = 0.65 vs correct-alias drill 2/7 = 0.29.
   - Command:
     ```bash
     PYTHONPATH=src:. python -m bench.compose \
       bench/results/compose_canonical_seed \
       --max-queries 8 --per-query 10 --seeds 5 --seed-mode canonical
     ```

6. **Composed rerun against the 0.486 baseline.**
   - Compare `compose_canonical_seed/compose_summary.json` against
     `bench/results/compose/compose_summary.json`.
   - Promote the fix only if composed strict improves without a throttle-dominated
     drill failure rate.

## Freeze line

No arm 5, dense index, UI, multi-agent debate, or extra architecture until the
three numbers above are known:

1. Stage-1 ranker-v2 strict/any retention.
2. Canonical-only composed strict/any recall.
3. Delta against 18/37 = 0.486.

The project has enough capability. It needs the measurements.
