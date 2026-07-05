# Stage-2 decomposition benchmark (concept canonicalization — arm: hyde)

- Ideas: **37** (reframed proposals; canonical vocabulary deliberately removed)
- **Canonical Recognition: 22/37 = 0.595** — did the ladder generate the accepted name AT ALL (e.g. "mixture of experts")?
- **Canonical Rank (mean | conditional on recognition, n=22): 3.4** — position of the first canonical query, computed ONLY over the recognized cases (so it cannot be inflated by the misses).
- **False Canonicalization Rate: 21/37 = 0.568** — fraction where the ladder INVENTED a name in no taxonomy (the severe failure).
- **Alias Recall: 35/151 = 0.232** — fraction of important cross-community aliases produced.
- **Prior-Art Recall@20 (strict seminal id): 0/37 = 0.000** — the seminal paper's exact id in the top-K pool (the hard, clean target).
- **Prior-Art Recall@20 (any-acceptable id): 0/37 = 0.000** — seminal OR a canonical follow-up (a recent near-neighbour can be the damning prior art).
- **Prior-Art Recall@20 (canonical title): 20/37 = 0.541** — any top-K candidate titled with a canonical/alias term (topical reach, NOT prior art).
- Wall time: **2969s**

## Recall vs candidate count (the cap sweep)

Retrieve the pool once, score recall at each cutoff. This is where the live tier's `MAX_CANDS=4` bleeds recall — read across the row to find where it plateaus.

| cutoff | @4 | @8 | @12 | @16 | @20 | @30 | curve |
|---|---|---|---|---|---|---|---|
| **title recall** | 0.41 | 0.46 | 0.51 | 0.51 | 0.54 | 0.68 | `▄▄▅▅▅▆` |
| **any-acceptable id** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `▁▁▁▁▁▁` |
| **strict seminal id** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `▁▁▁▁▁▁` |

## Invented-rate by 2×2 cell (year × name-derivability)

The off-diagonal cells are the informative ones: if *coined-but-old* canonicalizes fine, training-data frequency — not coinedness — is the driver.

| cell | n | recognized | invented |
|---|---|---|---|
| old/coined | 9 | 8/9 | 3/9 |
| old/derivable | 10 | 10/10 | 2/10 |
| recent/coined | 8 | 0/8 | 7/8 |
| recent/derivable | 10 | 4/10 | 9/10 |

## Canonicalization outcome distribution (failure modes)

Not all misses are equal — an *invented* name is a severe error, *related* is a real-but-wrong concept, *empty* is honest uncertainty.

| correct_canonical | correct_alias | related | invented | empty |
|---|---|---|---|---|
| 12 | 2 | 2 | 21 | 0 |

## Per-idea

| idea | outcome | canon rank | aliases | id@K | title@K | #cand | top canonical queries |
|---|---|---|---|---|---|---|---|
| moe | correct_canonical | r2 | 0/6 | ❌ | ✅ | 35 | `TokenRouter, mixture of experts, Dynamic Routing Transformer` |
| rag | correct_canonical | r1 | 1/4 | ❌ | ✅ | 35 | `retrieval-augmented generation, document-aware generation, content-aware generation` |
| diffusion_policy | related | — | 2/5 | ❌ | ✅ | 32 | `denoising diffusion probabilistic model, CDDM, generative adversarial networks (GANs)` |
| ssm_mamba | invented | — | 1/5 | ❌ | ❌ | 32 | `input-dependent linear recurrent layer, parameterized state-transition recurrent layer, parameterized attention` |
| speculative_decoding | invented | — | 0/4 | ❌ | ❌ | 30 | `FastDraft, Concurrent Verification, Simultaneous Verification` |
| clip | related | — | 0/4 | ❌ | ❌ | 35 | `contrastive learning, Contrastive Multimodal Pretraining, Contrastive Multimodal Training` |
| dpo | invented | — | 0/5 | ❌ | ✅ | 31 | `Preference-Based Alignment, PBA, Fine-tuning of language models` |
| lora | correct_canonical | r1 | 2/5 | ❌ | ✅ | 30 | `low-rank adaptation, LW-LRA, parameter-efficient fine-tuning` |
| gan | correct_canonical | r1 | 1/4 | ❌ | ✅ | 31 | `generative adversarial network, Adversarial Training Framework, Competitive Neural Networks` |
| vae | correct_canonical | r1 | 1/4 | ❌ | ✅ | 31 | `variational autoencoder, variational generative model, probabilistic encoder-decoder` |
| vit | correct_alias | r7 | 1/4 | ❌ | ❌ | 30 | `Patch Embedding, Image Tokenization, Tokenized Image Representation` |
| ppo | correct_canonical | r1 | 3/4 | ❌ | ✅ | 30 | `proximal policy optimization, S-PPPO, Clip Ratio Method` |
| gnn | invented | r3 | 1/4 | ❌ | ✅ | 32 | `GraphSage, inductive representation learning on large graphs, Graph Neural Networks` |
| chain_of_thought | invented | — | 0/4 | ❌ | ❌ | 32 | `structured prompting, step-by-step working, explicit reasoning` |
| nerf | correct_canonical | r1 | 1/4 | ❌ | ✅ | 32 | `neural radiance field, Continuous Function Representation, Volumetric Ray Marching` |
| seq2seq | correct_canonical | r1 | 3/3 | ❌ | ✅ | 32 | `sequence-to-sequence model, seq2seq model, encoder-decoder model` |
| batchnorm | invented | r5 | 0/3 | ❌ | ❌ | 35 | `Layer Normalization, LN, Normalization Techniques` |
| word2vec | correct_canonical | r1 | 1/4 | ❌ | ✅ | 32 | `Word2Vec, Neural Language Models, Distributional Semantics` |
| adam | correct_alias | r6 | 3/4 | ❌ | ✅ | 32 | `AdaGrad-Lite, Adaptive Gradient Lite, Stochastic Optimization Methods` |
| dropout | correct_canonical | r1 | 1/4 | ❌ | ✅ | 34 | `Dropout, dropout regularization, stochastic depth` |
| transformer | invented | r7 | 1/3 | ❌ | ❌ | 32 | `Parallel Full-Attention Sequence Model, PFSM, Purely Attention-Based Models` |
| bert | correct_canonical | r1 | 2/4 | ❌ | ✅ | 32 | `masked language modeling, MLM, masked token prediction` |
| in_context_learning | invented | r8 | 2/4 | ❌ | ✅ | 30 | `Few-Shot Prompt Learning, FSP, Few-Shot Adaptation` |
| t5 | invented | r6 | 0/4 | ❌ | ❌ | 33 | `Unified Framework for NLP, Single-Model Multitask Learning in NLP, Multitask Learning with Unified Format` |
| instruction_tuning | invented | r2 | 0/4 | ❌ | ✅ | 37 | `task-specific fine-tuning, instruction-following fine-tuning, fine-tuning for instruction following` |
| rlhf | invented | — | 2/4 | ❌ | ❌ | 33 | `human-aligned reinforcement learning, HARL, aligned reinforcement learning` |
| self_consistency | invented | r5 | 0/4 | ❌ | ❌ | 35 | `Diverse Sampling Ensemble, DSE, Diverse Beam Sampling` |
| classifier_free_guidance | invented | r6 | 1/4 | ❌ | ❌ | 34 | `Steering Conditional Generators, Joint Training for Conditional Generation, Steering Mechanism in Conditional Generative Models` |
| grouped_query_attention | invented | — | 0/4 | ❌ | ❌ | 34 | `Grouped Shared Attention, GSA, Reduced-Rank Attention` |
| sliding_window_attention | invented | r8 | 1/4 | ❌ | ❌ | 30 | `Local-Global Attention Windowing, LGAW, Fixed-Size Window Attention` |
| process_reward_model | invented | — | 1/4 | ❌ | ✅ | 32 | `step-wise verification, intermediate step scoring, step-level supervision` |
| mixture_of_depths | invented | — | 0/4 | ❌ | ❌ | 30 | `Token-Skipping Transformers, TST, Selective Computation Transformers` |
| flash_attention | invented | — | 1/4 | ❌ | ❌ | 32 | `attention tiling, tiling attention, sparsity methods in attention` |
| chinchilla | correct_canonical | — | 2/4 | ❌ | ✅ | 31 | `model scaling, scaling law, model size and data scaling` |
| toolformer | invented | — | 0/4 | ❌ | ✅ | 34 | `Tool-Agnostic External Tool Invocation, Self-Supervised Tool Integration, Dynamic External Tool Invocation` |
| hyena | invented | — | 0/4 | ❌ | ❌ | 30 | `Recurrent Convolutional Attention (RCA), Long, Implicitly Parameterized Convolutions (LIPCs) with Data-Controlled Gating, Efficient Attention Networks` |
| constitutional_ai | invented | — | 0/4 | ❌ | ❌ | 31 | `AutoCritique, Self-Criticizing AI Assistant, Human-in-the-Loop (HITL)` |

_Per-example traces (GT → generated canonical → queries → returned papers) in `stage2_trace.json`._