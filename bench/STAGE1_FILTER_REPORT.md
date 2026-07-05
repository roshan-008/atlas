# Stage 1 — High-Recall Relevance Filter, Retention Sweep (n=37)

**Scope:** the precision-side question Exp A/B/compose left open. Those
established that Exp B's drill pools already contain the relevant paper(s) for
most concepts (30/37 strict-seminal, ~35/37 any-acceptable) but average 357
candidates per pool — far too many for an LLM reviewer to reason over per
claim. Stage 1's job (per the frozen v2 architecture) is "don't throw away
anything that might matter": given a pool that already contains the target,
how far can a cheap, no-LLM cut (SPECTER cosine similarity to the proposal)
shrink the pool before it loses it? Module: `bench/stage1_filter.py`. Tests:
`tests/test_stage1_filter.py` (offline, mocked embed).

Pre-registered before running (Law 7, full text in `stage1_filter.py`
docstring): denominator is the has-target subset (not all 37 — a filter can't
retain what retrieval never found); ranking signal is SPECTER cosine, no LLM;
endpoints are RETENTION@N for N in {5,10,15,20,30,50,100}, chosen cut =
smallest N ≥0.95 retention, and compression ratio at that cut.

## Result

| N | 5 | 10 | 15 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| retention, strict-seminal | 0.59 | 0.72 | 0.79 | 0.83 | 0.90 | 0.90 | **1.00** |
| retention, any-acceptable | 0.60 | 0.70 | 0.77 | 0.83 | 0.90 | 0.90 | **1.00** |

Denominator: 29/37 concepts have a strict-seminal target in-pool, 30/37 have
an any-acceptable target in-pool (matches Exp B's numbers). Mean pool size
355.8.

**Chosen cut (bar ≥0.95): N=100.** Compression ratio at that cut = **0.28×**
mean pool size — i.e. the filter only earns back ~72% pool reduction, and only
by cutting almost as deep as the full pool. **No cutoff below 100 clears the
bar.** The curve plateaus at 0.897 from N=30 through N=50 — three concepts sit
stubbornly deep in the ranking and don't get picked up until N=100.

## Mechanism check: why the plateau

The three targets holding retention below 0.95 from N=30–50:

| concept | pool size | strict rank |
|---|---|---|
| `lora` | 365 | **90** |
| `gnn` | 461 | **77** |
| `dropout` | 417 | **54** |

All three are old, foundational, differently-worded papers relative to how a
modern proposal states the concept — the same lexical-drift mechanism already
identified as Bottleneck B in `STAGE1-4_REPORT.md` (§ old-seminal papers rank
low under embedding similarity even when correctly retrieved). SPECTER cosine
re-ranking doesn't fix this; it's ranking on the same signal that already
struggles with these cases. This is not a new failure mode — it's Bottleneck B
resurfacing inside the filter, not just the retrieval arm.

## Verdict: this filter, as built, does not clear its own bar usefully

Unlike the claims module (usable-as-is despite missing precision), this is a
genuine miss, not a benchmark artifact. Two honest framings:

1. **Strict framing:** the 0.95 retention bar is only met at N=100, which is
   barely a filter (0.28× compression on a 356-candidate mean pool). As a
   cost-reduction mechanism for an LLM reviewer, this doesn't earn its keep.
2. **Pragmatic framing:** if the bar were relaxed to accept losing the 3
   stubborn concepts, N=20 retains 0.83 at 20/356 ≈ **0.056× compression** —
   a much more useful cut, at the cost of dropping `lora`, `gnn`, `dropout`
   (and whichever any-acceptable-only targets sit in the same range) from
   the reviewer's evidence set entirely.

Neither framing is "the filter works." The single-signal (SPECTER cosine)
design inherits Bottleneck B's blind spot rather than solving Stage 1's
actual job. This is useful evidence, not a wasted run: it tells us a cheap
cosine cut alone is not a safe Stage 1 filter for this pipeline, and any
version that ships needs additional graph/lineage signals, not just the
single cosine ordering.

## Reproduce

```bash
PYTHONPATH=src:. .venv/bin/python -m bench.stage1_filter <out> --seeds 5
```

Artifacts: `bench/results/stage1/` (`stage1_summary.json`, `stage1_rows.json`,
run log). Root-cause note: the live run crashed twice before completing
(concept 18→19 boundary, `httpx.ReadTimeout` then arXiv `503`) because
`search_arxiv` in `src/atlas/retrieval/search.py` had no retry/backoff, unlike
`search_semantic_scholar`. Fixed by generalizing the existing S2 backoff
helper (`_get_with_backoff`) and routing both APIs through it — a real fix to
the shared retrieval module (187/187 tests still pass), not a benchmark-only
patch.

## Next gated step

Per the plan of record, the two remaining candidates are arm 5
(search-grounding, scoped to the recent×coined cell) and the drill seed-quality
fix (recent×derivable leak, alias-seed penalty 0.29 vs 0.65). This result adds
a third, narrower option: fix Stage 1's ranking signal before wiring Stage 2/3
against it — otherwise Stage 2/3 would be benchmarked against a filtered pool
that has silently dropped the seminal paper for 3+ concepts, contaminating
their evaluation with a Stage 1 failure that isn't theirs. Neither arm 5 nor
the seed-quality fix are actually blocked by this (both are scoped to
canonicalization/retrieval, upstream of this filter) — but doing the ranker
fix first avoids tuning the ranker twice against two different pool
distributions.

**Correction to the original framing (fix implemented, not yet validated by a
completed live sweep):** this isn't a new requirement — the pool-ranking item
was specced weeks ago as "SPECTER similarity + graph features (in-pool citation
count, hop distance)." This module shipped the SPECTER half alone; the plateau
on lora/gnn/dropout is that missing half showing up empirically, not a new
failure mode.

The first implementation was an in-pool citation in-degree floor: candidates
reached by >= `IN_DEGREE_FLOOR` drill hops rank above non-floor candidates
regardless of cosine. A later live diagnostic showed this is necessary but not
sufficient: `lora`/`rag` were rescued because their targets had in_degree=2,
but `gnn` and `dropout` targets appeared with in_degree=1 in a 5-seed pool, so
the floor legitimately did not fire. The current ranker in
`src/atlas/retrieval/rank.py` keeps the floor but no longer relies on it alone:
below the floor, it interleaves SPECTER similarity, in-pool degree, and older
citation-neighborhood candidates. That gives low-degree old seminals a route
into the retained frontier without turning the unrun sweep into a claimed
metric.

**One thing worth stating plainly: this fix required a code change, not just
an offline rescore.** `drill()` deduplicated candidates by `paper_id` before
ever returning them, so in-degree multiplicity across seeds was destroyed at
the source — not just unreported. Combined with `stage1_rows.json` persisting
only summary stats (pool size, ranks) rather than raw pool candidates, there
was no artifact anywhere that "in-pool citation count" could be recovered
from after the fact. The fix therefore needs a live rerun, not a pure
rescore — same category of gap as the missing `search_arxiv` backoff, and the
reason `bench/stage1_filter.py`'s `main()` now persists the full ranked pool
+ in_degree per concept (`stage1_rows.jsonl`, `"pool"` field) alongside a
disk response cache (`bench.sweep.CachingClient`) and checkpointing
(`bench.sweep.checkpointed_sweep`) — so the *next* ranker change is a rescore
against that file, not another sweep.

**Re-run pre-registration (bar stated before running):** strict-seminal
retention >= 0.95 at N <= 20 (vs. the prior N=100), with any-acceptable
retention reported alongside as a guard. Graph/age signals are biased toward
famous old papers by construction, so the failure mode to watch for is rescuing
old seminals while quietly pushing out a low-citation, high-relevance recent
paper from the any-acceptable set. If any-acceptable degrades while strict
improves, the blend needs rebalancing before this ships as the Stage 1 cut.

Reproduce (now checkpointed + cached — a crash resumes from the last
completed concept instead of restarting):
```bash
PYTHONPATH=src:. .venv/bin/python -m bench.stage1_filter <out> --seeds 5
```
