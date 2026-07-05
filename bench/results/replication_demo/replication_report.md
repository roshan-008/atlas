# Paper replication report

- Paper: `Mini Transformer for Toy Translation.`
- Paper ID: `mini_transformer`
- Status: `OBSERVED`
- Run kind: `observed`

## Extracted replication contract

- Assumptions: `4`
- Datasets: `1`
- Reported metrics: `2`
- Implementation hints: `2`

### Datasets

- WMT14

### Reported metrics

| Metric | Reported | Tolerance | Evidence |
|---|---:|---:|---|
| bleu | 28.4 | 0.852 | former on the WMT14 dataset. We use AdamW, label smoothing and a cosine schedule. The main evaluation reports BLEU 28.4 and perplexity 4.2 on the validation split. Code is available at https://github.com/example/mini-transformer. |
| perplexity | 4.2 | 0.126 | WMT14 dataset. We use AdamW, label smoothing and a cosine schedule. The main evaluation reports BLEU 28.4 and perplexity 4.2 on the validation split. Code is available at https://github.com/example/mini-transformer. A limitation is tha |

## Experiment graph

| Node | Action | Depends on | Success criteria |
|---|---|---|---|
| extract | parse paper assumptions, datasets, metrics and code hints | — | — |
| environment | resolve implementation, dependencies and deterministic seeds | extract | environment_receipt.resolved == true |
| dataset_1 | download/validate dataset checksum and split contract | environment | dataset_1_receipt.validated == true |
| baseline | run author/baseline configuration before changing anything | dataset_1 | — |
| replication | run target configuration across declared seeds | baseline | — |
| statistics | compare reproduced metrics against paper values and tolerance | replication | — |
| deviation_analysis | explain gaps using dataset, implementation, metric and stochasticity checks | statistics | — |
| hypothesis_tree | turn deviations and reproduced claims into next experiments | deviation_analysis | — |

## Metric comparison

| Metric | Reported | Observed | Δ | 95% CI | Status |
|---|---:|---:|---:|---|---|
| bleu | 28.4 | 28.1 | -0.3000 | [27.924692, 28.275308] | REPRODUCED |
| perplexity | 4.2 | 4.25 | +0.0500 | [4.162346, 4.337654] | REPRODUCED |

## Deviation analysis

- **bleu** (info): reported result reproduced within the configured tolerance/interval Next check: stress-test across seeds, data subsets and implementation variants
- **perplexity** (info): reported result reproduced within the configured tolerance/interval Next check: stress-test across seeds, data subsets and implementation variants

## Follow-up hypothesis tree

- `h_stress_1`: The reproduced result is robust across seeds and data slices — run seed sweep and subgroup/error-slice analysis
- `h_assumption_1`: One extracted assumption is a hidden moderator of the reported result — turn each assumption into a controlled ablation in the experiment graph
