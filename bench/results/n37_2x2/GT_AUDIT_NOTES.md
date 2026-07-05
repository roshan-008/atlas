# n=37 GT audit (read-only, done while run cooks) — 2026-07-03

Scope: the 22 NEW concepts, first-ever exercised. Checked single-arm traces:
does each `invented`/`related` label reflect genuine confabulation, or a
scorer/GT/taxonomy gap? (Feedback's GQA concern generalized.)

## Method
Compared `generated_canonical_terms` (trace) vs GT canonical/aliases and
`taxonomy.is_known()`. Matcher (`_matches_term`) is intentionally tight;
`invented` vs `related` split hinges on `taxonomy.is_known(g)`.

## Findings
- GQA `invented` is REAL: model emitted ['Memory-Efficient Attention','Grouped
  Attention'] — dropped "query", the defining word. Not a matcher miss. Correct.
- Genuine confabulations (correctly `invented`): grouped_query_attention,
  process_reward_model, flash_attention ("tiled attention"), chinchilla
  ("compute-agnostic scaling" — note: ~opposite of compute-optimal), toolformer
  ("Tool-Calling"), hyena (fabricated "IPCR"), constitutional_ai
  ("Self-critiquing Models"). All descriptive paraphrases, not established names.

## ONE correction (unambiguous taxonomy-completeness bug)
- **batchnorm**: generated "Layer Normalization" -> labeled `invented`.
  `taxonomy.is_known("layer normalization")` == False. LayerNorm is a real,
  ubiquitous technique; by the scorer's own definition this is `related`
  ("a real concept, just not this one"), exactly like mixture_of_depths ->
  "Mixture of Experts" which got `related` (MoE IS in taxonomy).
  batchnorm is old/derivable, so this inflates that cell's invented-rate.

## Fix decision (pre-committed BEFORE final analysis)
- Add "layer normalization" to taxonomy. Rule for inclusion: ONLY unambiguous,
  established, widely-named techniques the taxonomy plainly lacks. NOT the
  model's descriptive paraphrases. Under this rule ONLY batchnorm/LayerNorm
  qualifies from this audit; Grouped Attention / Tool-Calling / tiled attention /
  step-wise reasoning do NOT (they are paraphrases -> stay `invented`).
  This fix REDUCES a false-invented -> makes invented-rate more conservative,
  not more favorable. Direction-of-fix documented to guard against motivated
  scoring.
- Apply as POST-RUN offline RE-SCORE of all four arms' traces (uniform rules).
  Do NOT edit taxonomy while arms are running (would split scoring rules).

## Verify-arm reminder (from feedback, for the analysis)
- Report gate-level sensitivity/specificity SEPARATELY from end-to-end outcome
  flips. A false discard on an already-correct concept that still resolves via
  fallback is NOT an outcome regression but IS a gate false-positive. Denominator
  = per-query decisions, not per-concept outcomes.

## Scope reminder
- strict-seminal recall expected ~0 across all arms (bottleneck B, untested until
  Exp B). Do NOT read ~0 as "fixes failed".
