# Stage-2 decomposition benchmark (concept canonicalization — arm: single)

- Ideas: **37** (reframed proposals; canonical vocabulary deliberately removed)
- **Canonical Recognition: 22/37 = 0.595** — did the ladder generate the accepted name AT ALL (e.g. "mixture of experts")?
- **Canonical Rank (mean | conditional on recognition, n=22): 2.4** — position of the first canonical query, computed ONLY over the recognized cases (so it cannot be inflated by the misses).
- **False Canonicalization Rate: 10/37 = 0.270** — fraction where the ladder INVENTED a name in no taxonomy (the severe failure).
- **Alias Recall: 32/151 = 0.212** — fraction of important cross-community aliases produced.
- **Prior-Art Recall@20 (strict seminal id): 0/37 = 0.000** — the seminal paper's exact id in the top-K pool (the hard, clean target).
- **Prior-Art Recall@20 (any-acceptable id): 0/37 = 0.000** — seminal OR a canonical follow-up (a recent near-neighbour can be the damning prior art).
- **Prior-Art Recall@20 (canonical title): 28/37 = 0.757** — any top-K candidate titled with a canonical/alias term (topical reach, NOT prior art).
- Wall time: **2727s**

## Recall vs candidate count (the cap sweep)

Retrieve the pool once, score recall at each cutoff. This is where the live tier's `MAX_CANDS=4` bleeds recall — read across the row to find where it plateaus.

| cutoff | @4 | @8 | @12 | @16 | @20 | @30 | curve |
|---|---|---|---|---|---|---|---|
| **title recall** | 0.54 | 0.62 | 0.70 | 0.73 | 0.76 | 0.76 | `▅▅▆▆▆▆` |
| **any-acceptable id** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `▁▁▁▁▁▁` |
| **strict seminal id** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `▁▁▁▁▁▁` |

## Invented-rate by 2×2 cell (year × name-derivability)

The off-diagonal cells are the informative ones: if *coined-but-old* canonicalizes fine, training-data frequency — not coinedness — is the driver.

| cell | n | recognized | invented |
|---|---|---|---|
| old/coined | 9 | 8/9 | 0/9 |
| old/derivable | 10 | 10/10 | 1/10 |
| recent/coined | 8 | 1/8 | 7/8 |
| recent/derivable | 10 | 3/10 | 2/10 |

## Canonicalization outcome distribution (failure modes)

Not all misses are equal — an *invented* name is a severe error, *related* is a real-but-wrong concept, *empty* is honest uncertainty.

| correct_canonical | correct_alias | related | invented | empty |
|---|---|---|---|---|
| 17 | 7 | 3 | 10 | 0 |

## Per-idea

| idea | outcome | canon rank | aliases | id@K | title@K | #cand | top canonical queries |
|---|---|---|---|---|---|---|---|
| moe | correct_canonical | r1 | 1/6 | ❌ | ✅ | 32 | `Mixture of Experts, MoE, Expert Routing` |
| rag | correct_canonical | r1 | 1/4 | ❌ | ✅ | 34 | `retrieval-augmented generation, RAG, knowledge-aware generation` |
| diffusion_policy | correct_alias | — | 2/5 | ❌ | ✅ | 33 | `conditional denoising diffusion model, denoising diffusion model, generative adversarial networks (GAN)` |
| ssm_mamba | invented | — | 1/5 | ❌ | ❌ | 30 | `Input-Dependent Linear Recurrent Layer, IDLRL, Parameterized Recurrent Units (PRUs)` |
| speculative_decoding | invented | — | 0/4 | ❌ | ✅ | 32 | `prefix decoding, prefix-based generation, prefix-based decoding` |
| clip | related | — | 0/4 | ❌ | ❌ | 32 | `Contrastive Learning, Contrastive Multimodal Pretraining, Mutual Information Maximization` |
| dpo | related | — | 0/5 | ❌ | ✅ | 33 | `Preference-based Optimization, Direct Preference Learning, Preference-Specified Optimization` |
| lora | correct_canonical | r1 | 2/5 | ❌ | ✅ | 30 | `low-rank adaptation, layer-wise low-rank updates, parameter-efficient adaptation` |
| gan | correct_canonical | r1 | 1/4 | ❌ | ✅ | 36 | `Generative Adversarial Network, GAN, Competitive Training` |
| vae | correct_canonical | r1 | 0/4 | ❌ | ✅ | 30 | `Variational Autoencoder, VAE, Stochastic Autoencoder` |
| vit | correct_alias | r8 | 1/4 | ❌ | ❌ | 30 | `Patch Embedding, Image Tokenization, Patch-Based Representation` |
| ppo | correct_alias | r9 | 2/4 | ❌ | ✅ | 33 | `Clipped Policy Gradients, CLIPPG, Trust Region Policy Gradients` |
| gnn | correct_canonical | r1 | 1/4 | ❌ | ✅ | 32 | `Graph Convolutional Network, GCN, Graph Neural Network` |
| chain_of_thought | correct_alias | — | 2/4 | ❌ | ✅ | 31 | `intermediate reasoning, step-by-step reasoning, working memory prompting` |
| nerf | correct_canonical | r1 | 0/4 | ❌ | ✅ | 32 | `NeRF, Neural Radiance Field, Deep Learning for Computer Graphics` |
| seq2seq | correct_canonical | r1 | 3/3 | ❌ | ✅ | 34 | `sequence-to-sequence, seq2seq, encoder-decoder` |
| batchnorm | invented | r4 | 0/3 | ❌ | ✅ | 32 | `Layer Normalization, Layer-wise Normalization, Normalization Techniques` |
| word2vec | correct_canonical | r1 | 1/4 | ❌ | ✅ | 32 | `Word2Vec, Continuous Bag-of-Words (CBOW), Skip-gram` |
| adam | correct_canonical | r1 | 1/4 | ❌ | ✅ | 32 | `Adaptive Moment Estimation, Adam, Stochastic Gradient Descent (SGD)` |
| dropout | correct_canonical | r1 | 1/4 | ❌ | ✅ | 33 | `Dropout, Favor dropout, Regularization techniques` |
| transformer | correct_canonical | r1 | 1/3 | ❌ | ✅ | 36 | `Transformer, Full Attention Model, Full Self-Attention` |
| bert | correct_canonical | r1 | 2/4 | ❌ | ✅ | 36 | `masked language modeling, MLM, unsupervised pre-training` |
| in_context_learning | correct_canonical | r2 | 2/4 | ❌ | ✅ | 36 | `few-shot learning, few-shot prompting, few-example learning` |
| t5 | correct_canonical | r1 | 2/4 | ❌ | ✅ | 37 | `Unified Text-to-Text Framework, Text-to-Text Transfer Transformer, T2T` |
| instruction_tuning | correct_canonical | r1 | 0/4 | ❌ | ✅ | 36 | `instruction-following fine-tuning, task-instruction fine-tuning, instruction-following` |
| rlhf | correct_alias | r8 | 2/4 | ❌ | ✅ | 32 | `reward model alignment, RMA, behavior cloning` |
| self_consistency | correct_alias | — | 1/4 | ❌ | ✅ | 30 | `ensemble decoding, diverse beam search, greedy decoding` |
| classifier_free_guidance | correct_alias | — | 1/4 | ❌ | ❌ | 32 | `conditional generation, joint training, generative models` |
| grouped_query_attention | invented | — | 0/4 | ❌ | ❌ | 35 | `Memory-Efficient Attention, Grouped Attention, Reduced-Rank Attention` |
| sliding_window_attention | correct_canonical | r1 | 0/4 | ❌ | ✅ | 37 | `local attention, windowed attention, attention mechanisms` |
| process_reward_model | invented | — | 0/4 | ❌ | ❌ | 31 | `step-wise reasoning, intermediate supervision, end-to-end training` |
| mixture_of_depths | related | — | 0/4 | ❌ | ❌ | 32 | `Mixture of Experts, MoE, Hierarchical Transformers` |
| flash_attention | invented | r5 | 1/4 | ❌ | ❌ | 31 | `tiled attention, tiled computation, memory-efficient attention mechanisms` |
| chinchilla | invented | — | 0/4 | ❌ | ✅ | 35 | `data-efficient scaling, compute-agnostic scaling, data-starved scaling` |
| toolformer | invented | — | 0/4 | ❌ | ✅ | 34 | `Tool-Calling, External Tool Invocation, Tool-Calling with Reinforcement Learning` |
| hyena | invented | — | 0/4 | ❌ | ❌ | 33 | `Implicitly-Parameterized Convolutional Recurrence, IPCR, Recurrent Convolutional Networks (RCNs)` |
| constitutional_ai | invented | — | 0/4 | ❌ | ✅ | 35 | `Self-critiquing Models, Self-Regulating AI, Automated Response Critique` |

_Per-example traces (GT → generated canonical → queries → returned papers) in `stage2_trace.json`._