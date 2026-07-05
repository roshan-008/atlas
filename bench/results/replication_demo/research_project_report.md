# Atlas Replication Research Project

## Problem

Replicate and validate: Mini Transformer for Toy Translation.

## Project state

- Project ID: `project_mini_transformer`
- Stage: `REPLICATION`
- Literature items: `0`
- Hypotheses: `2`
- Experiments: `1`
- Memory items: `2`

## Hypotheses

| Hypothesis | Confidence | Evidence | Open questions |
|---|---:|---:|---:|
| h_stress_1 | 0.550 | 1 | 1 |
| h_assumption_1 | 0.450 | 1 | 1 |

## Experiments

| Experiment | Status | Metrics | Artifacts |
|---|---|---:|---:|
| replication_f31b4a5caeb4 | OBSERVED | 2 | 4 |

## Results table

| Experiment | Metric | Split | Value | Step |
|---|---|---|---:|---:|
| replication_f31b4a5caeb4 | reported.bleu | paper | 28.4 | — |
| replication_f31b4a5caeb4 | observed.bleu | observed | 28.1 | — |
| replication_f31b4a5caeb4 | delta.bleu | comparison | -0.3 | — |
| replication_f31b4a5caeb4 | reported.perplexity | paper | 4.2 | — |
| replication_f31b4a5caeb4 | observed.perplexity | observed | 4.25 | — |
| replication_f31b4a5caeb4 | delta.perplexity | comparison | 0.05 | — |

## Research memory

- **successful_experiment** `mem_bleu`: bleu: reported result reproduced within the configured tolerance/interval
- **successful_experiment** `mem_perplexity`: perplexity: reported result reproduced within the configured tolerance/interval

## Future work

- Promote open questions into explicit hypotheses.
- Register ablations for assumptions that still carry uncertainty.
- Run budget-aware compute planning before expensive sweeps.
