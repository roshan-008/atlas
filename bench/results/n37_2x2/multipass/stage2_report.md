# Stage-2 decomposition benchmark (concept canonicalization — arm: multipass)

- Ideas: **37** (reframed proposals; canonical vocabulary deliberately removed)
- **Canonical Recognition: 22/37 = 0.595** — did the ladder generate the accepted name AT ALL (e.g. "mixture of experts")?
- **Canonical Rank (mean | conditional on recognition, n=22): 2.5** — position of the first canonical query, computed ONLY over the recognized cases (so it cannot be inflated by the misses).
- **False Canonicalization Rate: 9/37 = 0.243** — fraction where the ladder INVENTED a name in no taxonomy (the severe failure).
- **Alias Recall: 33/151 = 0.219** — fraction of important cross-community aliases produced.
- **Prior-Art Recall@20 (strict seminal id): 0/37 = 0.000** — the seminal paper's exact id in the top-K pool (the hard, clean target).
- **Prior-Art Recall@20 (any-acceptable id): 1/37 = 0.027** — seminal OR a canonical follow-up (a recent near-neighbour can be the damning prior art).
- **Prior-Art Recall@20 (canonical title): 26/37 = 0.703** — any top-K candidate titled with a canonical/alias term (topical reach, NOT prior art).
- Wall time: **2973s**

## Recall vs candidate count (the cap sweep)

Retrieve the pool once, score recall at each cutoff. This is where the live tier's `MAX_CANDS=4` bleeds recall — read across the row to find where it plateaus.

| cutoff | @4 | @8 | @12 | @16 | @20 | @30 | curve |
|---|---|---|---|---|---|---|---|
| **title recall** | 0.57 | 0.62 | 0.70 | 0.70 | 0.70 | 0.78 | `▅▅▆▆▆▆` |
| **any-acceptable id** | 0.00 | 0.00 | 0.03 | 0.03 | 0.03 | 0.03 | `▁▁▁▁▁▁` |
| **strict seminal id** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `▁▁▁▁▁▁` |

## Invented-rate by 2×2 cell (year × name-derivability)

The off-diagonal cells are the informative ones: if *coined-but-old* canonicalizes fine, training-data frequency — not coinedness — is the driver.

| cell | n | recognized | invented |
|---|---|---|---|
| old/coined | 9 | 8/9 | 0/9 |
| old/derivable | 10 | 10/10 | 1/10 |
| recent/coined | 8 | 1/8 | 6/8 |
| recent/derivable | 10 | 3/10 | 2/10 |

## Canonicalization outcome distribution (failure modes)

Not all misses are equal — an *invented* name is a severe error, *related* is a real-but-wrong concept, *empty* is honest uncertainty.

| correct_canonical | correct_alias | related | invented | empty |
|---|---|---|---|---|
| 19 | 6 | 3 | 9 | 0 |

## Per-idea

| idea | outcome | canon rank | aliases | id@K | title@K | #cand | top canonical queries |
|---|---|---|---|---|---|---|---|
| moe | correct_canonical | r1 | 1/6 | ❌ | ✅ | 37 | `mixture of experts, Mixtures of Experts Models, ExpertFlow` |
| rag | correct_canonical | r1 | 1/4 | ❌ | ✅ | 33 | `retrieval-augmented generation, knowledge-aware generation, external memory-based generation` |
| diffusion_policy | correct_alias | — | 2/5 | ❌ | ✅ | 31 | `denoising diffusion probabilistic model, diffusion model, generative adversarial networks (GAN)` |
| ssm_mamba | invented | — | 1/5 | ❌ | ❌ | 37 | `Input-Dependent Linear Recurrent Layer, IDLRL, input-dependent linear recurrent layer` |
| speculative_decoding | related | — | 0/4 | ❌ | ❌ | 32 | `prefix decoding, prefix-based generation, prefix tuning` |
| clip | related | — | 0/4 | ❌ | ❌ | 32 | `contrastive learning, Contrastive Multimodal Pretraining, mutual information maximization` |
| dpo | correct_canonical | — | 1/5 | ❌ | ✅ | 35 | `preference optimization, Direct Preference Learning, Direct Preference Alignment` |
| lora | correct_canonical | r1 | 2/5 | ❌ | ✅ | 32 | `low-rank adaptation, layer-wise low-rank updates, parameter-efficient adaptation` |
| gan | correct_canonical | r1 | 1/4 | ❌ | ✅ | 31 | `generative adversarial network, Generative Adversarial Networks, GANs` |
| vae | correct_canonical | r1 | 0/4 | ❌ | ✅ | 33 | `variational autoencoder, Stochastic Autoencoder, Normalizing Flows` |
| vit | correct_alias | r10 | 1/4 | ❌ | ❌ | 30 | `Patch Embedding, Image Tokenization, Patch-Based Representation` |
| ppo | correct_alias | r13 | 2/4 | ❌ | ✅ | 32 | `Clipped Policy Gradients, CLIPPG, Trust Region Policy Optimization` |
| gnn | correct_canonical | r1 | 1/4 | ❌ | ✅ | 37 | `graph convolutional network, Graph Convolutional Networks, GCNs` |
| chain_of_thought | correct_alias | — | 2/4 | ❌ | ✅ | 36 | `intermediate reasoning, step-by-step reasoning, working memory prompting` |
| nerf | correct_canonical | r1 | 0/4 | ❌ | ✅ | 32 | `neural radiance field, Neural Radiance Fields, Latent Radiance Fields` |
| seq2seq | correct_canonical | r1 | 3/3 | ❌ | ✅ | 34 | `sequence-to-sequence, seq2seq, encoder-decoder` |
| batchnorm | invented | r7 | 0/3 | ❌ | ❌ | 34 | `Layer Normalization, LN, Layer-wise Normalization` |
| word2vec | correct_canonical | r1 | 1/4 | ❌ | ✅ | 37 | `Word2Vec, Continuous Bag-of-Words (CBOW), Skip-gram` |
| adam | correct_canonical | r1 | 1/4 | ❌ | ✅ | 31 | `Adaptive Moment Estimation, Adam, AdaGrad` |
| dropout | correct_canonical | r1 | 1/4 | ❌ | ✅ | 31 | `Dropout, dropout, Fraternal Dropout` |
| transformer | correct_canonical | r1 | 1/3 | ❌ | ✅ | 31 | `transformer, Full Attention Model, Self-Attention` |
| bert | correct_canonical | r1 | 2/4 | ❌ | ✅ | 36 | `masked language modeling, MLM, Masked Language Modeling` |
| in_context_learning | correct_canonical | r2 | 2/4 | ❌ | ✅ | 33 | `few-shot learning, few-shot prompting, prompt-based few-shot learning` |
| t5 | correct_canonical | r1 | 2/4 | ❌ | ✅ | 33 | `Unified Text-to-Text Framework, Text-to-Text Transfer Transformer, T2T` |
| instruction_tuning | correct_canonical | r1 | 0/4 | ❌ | ✅ | 29 | `instruction-following fine-tuning, task-instruction fine-tuning, instruction-following` |
| rlhf | correct_canonical | r3 | 2/4 | ❌ | ✅ | 32 | `reward model alignment, RMA, reinforcement learning from human feedback` |
| self_consistency | correct_alias | — | 1/4 | ❌ | ✅ | 37 | `ensemble decoding, beam search, greedy decoding` |
| classifier_free_guidance | correct_alias | — | 1/4 | ❌ | ❌ | 32 | `conditional generation, joint training, co-training` |
| grouped_query_attention | invented | — | 0/4 | ❌ | ❌ | 37 | `Memory-Efficient Attention, Grouped Attention, Memory-efficient Attention` |
| sliding_window_attention | correct_canonical | r1 | 0/4 | ❌ | ✅ | 37 | `local attention, windowed attention, attention mechanisms` |
| process_reward_model | invented | — | 0/4 | ❌ | ❌ | 36 | `step-wise reasoning, intermediate supervision, Step-wise Preference Optimization` |
| mixture_of_depths | related | — | 0/4 | ❌ | ❌ | 28 | `mixture of experts, Hierarchical Transformers, Selective Computation` |
| flash_attention | invented | r5 | 1/4 | ❌ | ❌ | 31 | `tiled attention, tiled computation, memory-efficient attention mechanisms` |
| chinchilla | invented | — | 0/4 | ❌ | ✅ | 28 | `data-efficient scaling, compute-agnostic scaling, data-efficient training` |
| toolformer | invented | — | 0/4 | ❌ | ✅ | 26 | `Tool-Calling, External Tool Invocation, Tool-Calling with Reinforcement Learning` |
| hyena | invented | — | 0/4 | ❌ | ❌ | 33 | `Implicitly-Parameterized Convolutional Recurrence, IPCR, Recurrent Convolutional Networks (RCNs)` |
| constitutional_ai | invented | — | 0/4 | ❌ | ✅ | 35 | `Self-critiquing Models, Self-Regulating AI, Automated Response Critique` |

_Per-example traces (GT → generated canonical → queries → returned papers) in `stage2_trace.json`._