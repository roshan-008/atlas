# Atlas Stages 1–4 — Test, Debug & Novelty-Retrieval Report

**Scope:** Intake (1) → Retrieval (2) → Verification (3) → Novelty Report (4), tested
at scale with mixed genuine / reframed / laundered / contradicted / partial ideas.
**Verdict up front (updated — see §9–11 for the evidence):** the *kernel* is sound
and the *reviewer* is sound. Novelty accuracy is bottlenecked at **two complementary
points**, not one: (A) concept canonicalization fails specifically on
**recent × coined** names (0.88 invented-rate in that cell; §9), and (B) even with
canonicalization held perfect, keyword retrieval fails to surface **old seminal
papers** (§10) — drill (citation-graph expansion) fixes (B) decisively (+0.68
strict-recall) and is confirmed superior to a dense-ANN build. Composing the real
(imperfect) canonicalizer with drill lands at **0.49 strict-recall** (§11) — that
number, not the earlier single-bottleneck framing below, is the one any future
component must beat. The sections that follow are kept in their original,
chronological form — including superseded early conclusions — with supersession
notes added at the points later results overturned them, so the progression of
what was tested, found, and retracted stays visible rather than smoothed over.

---

## 1. Test design — two tiers

| Tier | Ideas | Agents | Purpose |
|---|---|---|---|
| **Scale** | 5000 | deterministic faked | prove the kernel/orchestrator is correct & crash-free at volume |
| **Live** | 16 | real arXiv + Semantic Scholar + Ollama (`qwen2.5:7b`) | measure *real* retrieval + review end-to-end |
| **Stage-2 decomposition** | 8 reframed | real ladder + real arXiv | isolate *which cognitive step* fails (new, per your directive) |

Reframed ideas are seminal techniques reworded to **avoid canonical vocabulary**
(e.g. MoE described as "route each token to a small subset of parallel FFN
sub-networks"). A genuine novelty detector must map that back to "mixture of
experts" or it will never pool the real prior art.

---

## 2. Scale tier — kernel is correct at volume

- 5000 ideas, **0 crashes**, accuracy **1.0000**, P/R/F1 = **1.0/1.0/1.0**, 187 missions/s.
- Every category perfect: contradicted 485/485, genuine 1436/1436, laundered 515/515,
  partial 763/763, reframed 1801/1801.

**Reading:** the deterministic "physics" — event store, fact store, provenance
tracing, evidence gate, verdict roll-up — is correct and scales. No bug lives in
the kernel. This isolates all real-world error to the *agents*.

---

## 3. Live tier — the failure is recall, not precision

16 real missions (8 genuine absurd ideas + 8 reframed real techniques):

| label \ pred | PRIOR_ART | NO_PRIOR_ART |
|---|---|---|
| **reframed (real prior art exists)** | **1** | **7** |
| **genuine (no prior art)** | 0 | **8** |

- Accuracy 0.5625 · **Precision 1.000** · Recall 0.125 · **Zero false positives**.

**This is the single most important number in the report.** A system that
*hallucinated* prior art would light up false positives on the 8 absurd ideas —
there are none. Every error is a reframed idea Atlas *failed to connect* to its
known prior art. The reviewer never wrongly convicts; retrieval never surfaces the
right paper. Correct reviewer, wrong candidate pool.

---

## 4. The eight-issue debug cascade (all fixed)

Each fix exposed the next layer down — the value of testing end-to-end:

1. **arXiv 301 redirect** — search silently returned nothing → `follow_redirects=True`.
2. **Late-binding mock** — a test double bound after import masked the real path → fixed patch target.
3. **S2-masking flag** — Semantic Scholar's constant `429`s made *every* `NO_PRIOR_ART`
   look like a retrieval failure, poisoning the confusion matrix → `RETRIEVAL_FAILED`
   now fires only when the **primary** source (arXiv) fails **and** zero spans were
   retrieved (`bench/run_live.py:220`).
4. **Evidence starvation** *(your Msg-4 fix)* — only sentence-1 of each abstract reached
   the reviewer, manufacturing false `NO_PRIOR_ART`. Now papers are **chunked** into
   rich multi-sentence spans (`chunk_spans`, `bench/run_live.py:55`) that live only
   through Stage 4, then are discarded.
5. **Raw-query irrelevance** — throwing the raw proposal at arXiv literally matched the
   *ATLAS particle-physics experiment*. Fixed by wiring the **real concept ladder** into
   live retrieval (`bench/run_live.py:116`).
6. **Ladder JSON fragility** *(your Msg-6 fix)* — the 7B model returns facets as
   list-of-dicts / dict-keyed-by-concept / bare strings; a parse failure silently
   degraded Stage 2 back to a raw-proposal query. Fixed with a `_coerce_terms`
   validator (`ladder.py:45`) + regression test.
7. **Ladder canonical-naming gap** — the old L1/L2/L3 keyword tiers never produced the
   *accepted name*. **Redesigned** into your 7-facet spec (below).
8. **7B de-anonymization ceiling** — even with a canonicalization-first prompt, the 7B
   cannot always name a maximally-reworded technique. A **capability ceiling**, not a
   code bug — and the reason the remaining fixes are *architectural*, not a prompt tweak.

Reviewer proven sound in isolation: on a true-MoE span it returns **ENTAILS**; on a
DTRNet look-alike it correctly returns **NOT_ADDRESSED**. The false negatives are
100% upstream retrieval recall.

---

## 5. Concept Ladder — redesigned (your facet spec)

`src/atlas/retrieval/ladder.py` now emits per-concept **facets**, canonical first:

```
canonical_names → aliases → historical_names → competing_terminology
                → child_concepts → parent_concepts → adjacent_concepts
```

The system prompt's *first* job is explicit de-anonymization ("a description of
routing tokens to expert subnetworks IS 'mixture of experts' — NAME IT, do not
re-describe the mechanism"). `all_queries()` fires canonical names first (most
precise), neighbours last (noisiest — the reviewer's entailment, not retrieval,
enforces precision). 147 tests green (was 146).

---

## 6. Stage-2 decomposition benchmark — *which* step fails

Per your directive, we no longer report a single pass/fail. We measure each
capability independently (`bench/stage2.py`, 8 reframed ideas, real ladder + arXiv):

| Metric | Score | Meaning |
|---|---|---|
| **Canonical Recognition** | **3/8 = 0.375** | ladder generated the accepted name at all |
| **Canonical Rank** (mean over recognized) | **1.0** | position of the first canonical query |
| **Alias Recall** | **7/38 = 0.184** | fraction of cross-community aliases produced |
| **Prior-Art Recall@20 (exact arXiv id)** | **0/8 = 0.000** | seminal paper's id in the pool |
| **Prior-Art Recall@20 (canonical title)** | **6/8 = 0.750** | a topically-correct paper in the pool |

Per-idea: **moe / rag / lora** canonicalize correctly; **diffusion_policy, ssm_mamba,
speculative_decoding, clip, dpo** do not — the 7B invents plausible-but-wrong names
("Input-Dependent Linear Recurrent Layer" for Mamba, "prefix decoding" for
speculative decoding).

### Recognition vs Rank — the failure is *capability*, not *ordering*

> **Superseded (n=8 result).** "Query re-ranking would recover nothing" does not
> survive later evidence: §10–11 treat pool-ranking as a real, unresolved
> component — drill pools average 357 candidates and are explicitly logged as
> needing ranking/filtering before the reviewer (tracked as an open work item).
> A blanket "ranking can't help" claim from n=8 is superseded by that finding.
> The bimodal Recognition/Rank split itself (rank 1.0, all-or-nothing) is kept
> below as the original n=8 result; it was not independently re-measured at
> larger n in this repo's persisted artifacts, so treat it as directional only,
> not reconfirmed.

Splitting Canonical Recall into "generated at all?" (Recognition) and "at what
position?" (Rank) produced a sharp result: **mean rank = 1.0**. Recognition is
**bimodal** — the 7B either names the technique correctly *at rank 1*, or invents a
plausible wrong name and never produces the canonical term at any rank. There is no
"MoE buried at rank 18" case. That rules out an entire class of fix: **query
re-ranking would recover nothing**, because a missed name is absent, not mis-ordered.
The only lever is canonicalization *capability* (multi-pass / taxonomy grounding).

### The candidate-cap sweep (retrieve depth-30 pool once, score by slicing)

| cutoff | @4 | @8 | @12 | @16 | @20 | @30 |
|---|---|---|---|---|---|---|
| **title recall** | 0.50 | 0.62 | 0.62 | 0.62 | **0.75** | 0.75 |
| **id recall** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Reading the curve: title recall climbs **0.50 → 0.75** from cap 4 → 20, then
**plateaus** (no gain 20 → 30). So the ship decision is *measured, not guessed*:
**cap = 20** — 4 leaves ~a third of recoverable recall on the table; beyond 20 buys
nothing but latency. The live tier's `MAX_CANDS=4` sat on the steepest part of the curve.

### The exact-id 0.000 finding (across *all* cutoffs)

id-recall is 0.000 even at depth 30 — the *seminal* paper's arXiv id never appears.
The trace shows why: for `moe` the ladder correctly queries "Mixture of Experts" but
arXiv keyword search returns *recent topical* papers (ExpertFlow, Expert Pruning), not
Shazeer/Switch/GShard. This is **not** a novelty failure (you need *a* paper that
entails the claim, not *the* seminal one — supplied by the 0.750 title recall), but it
*is* a signal that exact-seminal retrieval needs citation-graph / S2 expansion, not
keyword depth. Logged so it isn't mistaken for a canonicalization miss.

### Per-example trace makes every number debuggable (`stage2_trace.json`)

The clearest single example, `ssm_mamba` (canonicalization → retrieval cascade):

```
GT canonical : ["state space model", "selective state space", "mamba"]
generated    : ["Input-Dependent Linear Recurrent Layer", "IDLRL"]   ← invented
top returned : "Intra-Layer Recurrence in Transformers ..."          ← look-alike
               "Direct Numerical Simulation of the Moist Stratified ..." ← pure noise
```

The invented name deterministically produces junk retrieval. The trace turns "Atlas
missed prior art" into "the ladder failed to canonicalize Mamba at row N" — which is
the whole point of measuring capabilities instead of outcomes.

---

## 7. The research contribution, stated precisely

> **Novelty retrieval fails not because the reviewer is weak, but because proposals
> rarely use canonical vocabulary — and keyword search over non-canonical wording
> pools look-alikes, not prior art.**

Atlas's architecture is the right response: bias **retrieval toward recall** (noisy
candidates are fine) and let the **reviewer's stance-blind entailment enforce
precision**. The data confirms the split cleanly — precision 1.000, recall the
bottleneck — and the decomposition localizes the recall loss to two fixable places:
canonicalization capability (Recognition 0.375, all-or-nothing at rank 1) and the
candidate cap (title recall 0.50@4 → 0.75@20, measured, plateauing at 20).

---

## 8. Recommended next steps (still Phase 2 — no agents, no debate)

> **Written before §9–11; item 2 was since tested, item 3 partially addressed
> by a different approach.** Multi-pass canonicalization (item 2) was built
> and run at n=37: outcome ≈ single-pass (+1 recognized, marginal), mechanism
> traced to hint-poisoning rather than genuine rescue (§9). Taxonomy grounding
> as literally proposed here — embedding-NN selection over an external
> vocabulary so a name is *retrieved, not invented* — was **not** built or
> tested; it remains open (tracked downstream as "vocab-NN," gated on whether
> arm 5 leaves a recent×coined gap). A related but distinct fix, HyDE
> (generate a descriptive abstract, canonicalize from that), was tested
> instead and **rejected** — it manufactures new coined acronyms rather than
> recovering real ones (§9, "HyDE — rejected, with a visible mechanism"). Item
> 1 (cap=20) and item 4 (semantic-justification benchmark) are unaffected.

Ranked by leverage, all model-agnostic (order per the reviewer's Phase-2 roadmap):

1. **Set the cap to 20 (sweep-determined), not 4.** Zero model risk, recovers the
   0.50→0.75 retrieval-recall gap; the sweep proves 30 buys nothing, so no over-fetch.
2. **Multi-pass canonicalization.** Round 1 canonicalize → search → feed top titles back
   → round 2 re-canonicalize. The bimodal Rank result says this is the *right* lever:
   the 7B can't name Mamba cold, but seeing "Mamba"/"state space" in returned titles may
   let it recognize on pass 2. Re-ranking would not help (nothing is mis-ordered).
3. **Taxonomy grounding.** Anchor canonical names against an external vocabulary
   (PapersWithCode methods / CSO / arXiv concepts) so "mixture of experts" is *retrieved*,
   not *invented* — the direct cure for the 0.375 Recognition ceiling without a larger model.
4. **Semantic-justification benchmark (Stage-3 companion).** Capture the reviewer's
   already-produced `EntailmentJudgment.rationale` for each confirmed PRIOR_ART, and score
   it against ~20–30 human gold labels on two axes — *evidence-quote correctness* (did it
   cite the span that entails?) and *mapping faithfulness* (is the stated semantic
   correspondence real, not hallucinated?). Measures "can it *explain* why it retrieved",
   not just "did it retrieve". Harness + gold schema to be scaffolded; needs human labels.

Only after Stage-2 Prior-Art Recall@20 (title) is strong across **all 8** ideas — not
just 6 — should Phase 3 (multi-agent / debate) begin. The benchmark, not intuition,
signals when.

---

## 9. Phase-1 four-arm experiment (n=37, 2×2 pre-registered)

The next-steps above were built and run head-to-head. Ground truth was expanded
15 → 37 concepts on a **2×2 design**: `pub_year` (old ≤2021 / recent ≥2022) ×
`name_derivable` (compositional like "grouped query attention" vs coined like
"Mamba"). Four arms, identical ideas: **single** (cold canonicalization,
baseline), **multipass** (search → feed titles back → re-canonicalize),
**hyde** (generate a hypothetical abstract, canonicalize from *that*), **verify**
(SPECTER-coherence gate discards queries whose retrieved pool is incoherent vs
the proposal, falls back to a broader-field query).

*Scoring note (disclosed):* one taxonomy-completeness bug was found in a
post-run audit — `layer normalization` / `batch normalization` were absent, so
`batchnorm` (model answered "Layer Normalization", a real adjacent technique it
confused, not a coined fabrication) was mislabeled `invented`. Fixed in
`taxonomy.py` and applied uniformly by **re-scoring the stored traces**
(`python -m bench.rescore`) — no LLM re-run. The fix *reduces* a false-invented
(more conservative), and moved exactly one label per arm (`batchnorm`
invented → related), nothing else.

### Canonicalization outcome (n=37, re-scored)

| arm | canon | alias | related | **invented** | recognized |
|---|---|---|---|---|---|
| single | 17 | 7 | 4 | 9 | 24/37 = **0.65** |
| multipass | 19 | 6 | 4 | 8 | 25/37 = **0.68** |
| hyde | 12 | 2 | 3 | 20 | 14/37 = **0.38** |
| verify | 17 | 7 | 4 | 9 | 24/37 = **0.65** |

### The keeper finding — 2×2 invented-rate (single arm)

| cell | invented-rate |
|---|---|
| old / derivable | 0/10 = **0.00** |
| old / coined | 0/9 = **0.00** |
| recent / derivable | 2/10 = **0.20** |
| recent / coined | 7/8 = **0.88** |

The off-diagonals settle the mechanism question. **Neither coinedness nor
recency alone drives invention — their conjunction does.** Old coined names
(CLIP, NeRF, BERT, word2vec) are recalled *perfectly*: a coined token that has
been in the training data long enough is fine. Recent *derivable* names cost
only 0.20 because the name is reconstructable from the description. It is
specifically **recent × coined** (Mamba, Hyena, Toolformer, Chinchilla) that
collapses to 0.88. The driver is **training-data frequency of the specific
coined token**, not coinedness or recency as standalone factors.

### HyDE — rejected, with a visible mechanism

HyDE was meant to *route around* coined-name recall; instead it was worse in
**every** cell (recognized 0.38 vs 0.65) and catastrophic on recent/derivable
(0.90 invented vs single's 0.20). The traces show why — HyDE **manufactures**
coined names:

| concept | single (correct) | hyde (invented) |
|---|---|---|
| sliding_window_attention | "local attention" | "Local-Global Attention Windowing (LGAW)" |
| self_consistency | "ensemble decoding" | "Diverse Sampling Ensemble (DSE)" |
| rlhf | "reward model alignment" | "human-aligned reinforcement learning (HARL)" |

The HyDE prompt asks the model to write the abstract *"as if you were the
authors introducing it"* — which induces it to coin a proper-noun method name
with a fabricated acronym, then canonicalize from that. HyDE-for-canonicalization
is **rejected**. (A Phase-2 variant — neutral mechanism description, or HyDE only
for retrieval-embedding, never for naming — is the salvage path.)

### Verify gate — under-powered (gate-level metrics, held separate from outcomes)

85 per-query decisions → 18 discarded (21%), fallback fired on 3/37 concepts.
Treating "fallback fired" as the confabulation detector:

- **Sensitivity 1/9** — caught only `hyena` (its fabricated "Implicitly-
  Parameterized Convolutional Recurrence" retrieved an incoherent pool). The
  other 8 invented concepts' queries cleared the 0.55 threshold, because
  tangential-but-still-ML papers score > 0.55 against an ML proposal.
- **Specificity: 2 false discards** on correctly-canonicalized concepts (`gan`,
  `in_context_learning`).
- End-to-end, verify's outcome distribution is **identical to single** (the gate
  is retrieval-side, not a canonicalization intervention); title recall dipped
  28 → 26 from the 2 false discards.

Verdict: the SPECTER-coherence gate at 0.55 is too permissive — raising the
threshold trades directly against specificity. It needs a **better signal**, not
a knob.

### Strict-vs-any recall — bottleneck B, unchanged (as pre-committed)

`strict = 0/37` across **all four arms**; `any` = 0 except multipass 1; title
20–28. This is **not** read as "the fixes failed": even the 24–25/37 concepts we
now canonicalize correctly still get strict-id-recall 0, which cleanly isolates
**bottleneck B** (arXiv keyword-ranking cannot surface seminal papers) from
**bottleneck A** (canonicalization). Bottleneck B is the subject of Exp B
(`bench/expb.py`): oracle GT-canonical queries × {naive-keyword, +drill,
scoped-keyword}, so retrieval is measured with canonicalization held perfect.

**Net Phase-1 verdict:** multipass ≈ single (+1, marginal); verify neutral and
diagnosed as under-powered; HyDE rejected. The durable result is the 2×2
gradient — *recent × coined* is the failure mode, and it is the conjunction, not
either factor alone. Raw artifacts + re-score in `bench/results/n37_2x2/`.

---

## 10. Exp B — bottleneck B is citation-reachability, and drill fixes it

Exp A left strict-seminal recall at 0/37 even for correctly-canonicalized
concepts, which localized a *second* bottleneck downstream of naming. Exp B
(`bench/expb.py`) tests it with canonicalization held **perfect** — the query is
the ground-truth canonical name (the oracle) — across three arms:
naive-keyword, +drill (S2 citation-graph expansion of the naive hits), and
scoped-keyword (arXiv `ti:"phrase"`). Pre-registered decision rule (Law 7, in
the module docstring): "drill helps" iff Δ strict-recall ≥ +0.15 **and** < 50%
of citation edges fail (so a low result can't be a silent throttle artifact).

### Result (n=37, oracle queries)

| arm | strict-seminal | any-acceptable | mean \|set\| |
|---|---|---|---|
| naive-keyword | 5/37 = **0.14** | 6/37 | 19.6 |
| **+drill** | 30/37 = **0.81** | 30/37 | 357.5 |
| scoped-keyword | 7/37 = 0.19 | 7/37 | 18.1 |

**Primary endpoint: Δ strict (drill − naive) = +25/37 = +0.68**, at **5% edges
failed (17/370)**. Both pre-registered conditions cleared by a wide margin →
**drill helps, decisively.** Scoped-keyword barely moves (+2): the fix is *not*
query scoping, it is the citation graph. This is the direct, mechanism-level
confirmation that bottleneck B is **retrieval-reachability**, not query wording:
even with a perfect query, arXiv's relevance/recency sort will not surface a
seminal paper — its citation neighbours will.

### The cell breakdown *inverts* Exp A's gradient (strict-seminal, per cell)

| cell | naive | **+drill** | scoped |
|---|---|---|---|
| old / derivable | 0/10 | **9/10** | 2/10 |
| old / coined | 0/9 | **8/9** | 0/9 |
| recent / derivable | 1/10 | **7/10** | 1/10 |
| recent / coined | 4/8 | **6/8** | 4/8 |

Naive keyword is worst on **old** concepts (0/19) and best on recent/coined
(4/8) — the mirror image of canonicalization. Mechanism: querying "mixture of
experts" or "generative adversarial network" returns *recent topical* papers
(relevance sort favours new work), never the 2017/2014 seminal; whereas a
recent coined method (Chinchilla, FlashAttention) is named that in its own title
and keyword-findable. Drill rescues the old cells almost completely (17/19)
precisely because the citation graph is recency-blind. So the two bottlenecks
are **complementary**: canonicalization fails on recent-coined names, retrieval
fails on old seminal papers, and they are fixed by different components.

### Residual and caveats

7 concepts miss strict under drill, and a clean re-run (3× retry + backoff)
recovers **none** of them. Four (`mixture_of_depths`, `gan`, `nerf`,
`constitutional_ai`) ran with all edges OK and still missed — genuine
citation-graph misses where the naive seeds' neighbourhoods do not contain the
seminal. Three (`ssm_mamba`, `self_consistency`, `sliding_window_attention`)
have persistent unfetchable S2 edges. So the ceiling is **30/37 = 0.81 and the
misses are real**, not a throttle artifact — the "~34/37 estimated" first
reported here was too optimistic and is retracted. One honest cost stands:
drill returns large pools (mean 357 vs naive's 20) — recall is "seminal present
anywhere in the pool", so the pool needs ranking before the reviewer (a
downstream precision task, tracked as the drill-pool ranking work item).

### Decision this settles

**Family 2 (retrieval augmentation) = graph expansion.** The +drill arm *is* the
graph method, and it works, so the dense-ANN index — the most expensive build on
the ledger — is **deferred indefinitely**, not built speculatively. It gets
promoted only if a future gap shows graph is insufficient. Next gated build is
**search-grounding as canonicalization arm 5** against frozen-v1, pre-registered
on the recent×coined cell (the bottleneck-A residual) — not started until this
result was in. Artifacts in `expb_out/` (`expb_summary.json`, `expb_rows.json`).

---

## 11. Composed pipeline — the end-to-end number, and why 0.49 ≈ 0.53 is a trap

Exp A measured canonicalization alone (0.65 recognized); Exp B measured
retrieval+drill on **oracle** queries (0.81 strict). Neither measured the
composed system: real canonicalization feeding its own (often wrong) queries
into drill's seed pool. `bench/compose.py` runs it end-to-end against frozen-v1
(single cold canonicalization) with the independence prediction **pre-registered
before the run**: composed strict ≈ P(recognized) × P(drill|oracle) ≈
0.65 × 0.81 ≈ **0.53** if the stages are independent.

### Result (n=37, frozen-v1)

| metric | value |
|---|---|
| composed naive-strict | 1/37 = 0.03 |
| **composed DRILL-strict** | **18/37 = 0.49** (pred 0.53, Δ −0.04) |
| drill \| recognized | 13/24 = 0.54 (oracle was 0.81) |
| drill \| NOT-recognized | 5/13 = **0.385** (independence assumed ≈0) |
| drill edges failed | 20/360 = 6% |

**The Δ of −0.04 says "independent" — and that is a coincidence hiding two large
offsetting effects.** Composition *degrades* the recognized fraction (0.81 →
0.54) and *rescues* the not-recognized fraction (0 → 0.385); they nearly cancel.
Reporting "independent" would bury the mechanism. Two sub-findings:

- **Alias seeds are the poison, not invention.** Among recognized concepts,
  `correct_canonical` drills **11/17 = 0.65** but `correct_alias` only
  **2/7 = 0.29**. When the model returns an alias ("ensemble decoding" for
  self-consistency, "conditional generation" for classifier-free-guidance)
  instead of the exact canonical, the seed neighbourhood is wrong and drill fails.
- **Drill rescues topical-but-wrong queries ~38% of the time.** `clip` via
  "Contrastive Learning", `batchnorm` via "Layer Normalization", `toolformer`
  via "Tool-Calling" all reached their seminal — tangential-but-ML pools *do*
  cite foundational work. The hypothesis behind the whole graph-expansion bet,
  confirmed.

### The composition loss is entirely in the recent cells

| cell | oracle drill (Exp B) | **composed drill** | recognized |
|---|---|---|---|
| old / derivable | 9/10 | 8/10 | 9 |
| old / coined | 8/9 | 7/9 | 8 |
| recent / derivable | 7/10 | **2/10** | 6 |
| recent / coined | 6/8 | **1/8** | 1 |

Old cells survive composition — foundational papers have dense citation graphs,
so *any* topical query drills to them. Recent cells collapse, for **two
different reasons**, and the distinction is what scopes the next fix.

### What this settles about arm 5 (search-grounding): a recall fix, but narrowly

- **recent × coined (1/8 composed):** the binding constraint is recognition
  (1/8 recognized — bottleneck A), and Exp B proved that *with* the name drill
  reaches **6/8**. So importing the coined name via search-grounding should lift
  this cell ~1 → ~6. **Here arm 5 is a genuine, dominant recall fix.**
- **recent × derivable (2/10 composed, but 6/10 already recognized):**
  recognition is *not* the constraint, so arm 5 barely helps. The loss is
  **seed quality** — the alias penalty (0.29 vs 0.65) plus recent papers' sparse
  citation graphs. This is a *separate* recall leak the composition exposed,
  fixed by seeding drill from the clean canonical as a single oracle-style query,
  not by importing names.

**Verdict:** arm 5 is a recall fix *scoped to recent × coined*; it does not touch
the recent × derivable leak, which is a drill-seeding problem. The highest
combined leverage is to pursue **drill-seed quality** (canonical-only seeding;
adjacent to the pool-ranking work item) *alongside* arm 5, evaluated against the
0.49 composed baseline — not the 0.81 oracle. The composed 0.49, not the oracle
0.81, is now the number any shipped component must beat.

Degenerate case logged: `constitutional_ai` returned an empty pool (0 candidates)
under composition — all 8 model queries pooled nothing and drill had no seed.
Counted as a miss. Artifacts: `bench/results/compose/`.

---

## Appendix — reproduce

```bash
# scale tier (fast, deterministic)
PYTHONPATH=src .venv/bin/python -m bench.run_scale <out> --n 5000
# live tier (real arXiv+S2+Ollama; ~27 min for 16)
PYTHONPATH=src .venv/bin/python -m bench.run_live <out>
# stage-2 decomposition + cap-sweep + Recognition/Rank + trace (~4 min)
PYTHONPATH=src .venv/bin/python -m bench.stage2 <out> --k 20 --max-queries 8
#   -> stage2_report.md, stage2_rows.json, stage2_trace.json
# stage-2 four-arm 2x2 (n=37; single/multipass/hyde/verify; ~3.5h total)
for arm in single multipass hyde verify; do
  PYTHONPATH=src .venv/bin/python -m bench.stage2 <out>/$arm --arm $arm --k 20 --max-queries 8
done
# re-score persisted traces with corrected taxonomy (no LLM; deterministic)
PYTHONPATH=src:. .venv/bin/python -m bench.rescore   # -> results/n37_2x2/rescored_summary.json
# Exp B: oracle-query retrieval, isolates bottleneck B (~S2/arXiv live)
PYTHONPATH=src:. .venv/bin/python -m bench.expb <out>
# composed pipeline: real canonicalization -> retrieve -> drill (~50 min live)
PYTHONPATH=src:. .venv/bin/python -m bench.compose <out> --max-queries 8 --per-query 10 --seeds 5
# tests
PYTHONPATH=src .venv/bin/python -m pytest -q   # 183 passed
```
