"""Stage-2 decomposition benchmark: measure the retrieval *cognitive
capabilities* independently, instead of only the end-to-end verdict.

The live tier showed the pipeline is recall-bound at Stage 2: a proposal that
paraphrases a named technique ("route tokens to expert subnetworks") never gets
canonicalized to "mixture of experts", so keyword search never pools the real
prior art (Switch Transformer, GShard, ...) and the (correct) reviewer returns
NO_PRIOR_ART. That is a *concept-canonicalization* failure, upstream of BM25,
embeddings, and the reviewer — so we measure it there:

  - Canonical Concept Recall — did the ladder recover the accepted name(s)?
  - Alias Recall            — fraction of important aliases the ladder produced.
  - Prior-Art Recall@K      — did retrieval (over the ladder's queries) surface a
                              known key paper, by arXiv id or by canonical title?

Each metric isolates one capability, so a regression tells you WHICH cognitive
step failed rather than just "the system missed prior art".

Beyond the point metrics we also emit:
  - Canonical Recognition vs Rank — was the canonical name generated AT ALL, and
    at what position in the ordered query list (rank 1 >> rank 18).
  - a Recall-vs-#candidates sweep — retrieve a deep pool ONCE, then compute
    Prior-Art Recall@{4,8,...,30} by slicing, so we can see where the candidate
    cap stops paying off (the live tier's MAX_CANDS=4 was throwing away recall).
  - a per-example trace (GT -> generated canonical terms -> queries fired ->
    returned papers) so every decision is auditable.

Usage: python -m bench.stage2 [out_dir] [--k 20] [--max-queries 8]
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from atlas.retrieval import taxonomy
from atlas.retrieval.ladder import (
    all_queries,
    build_ladder,
    build_ladder_hyde,
    build_ladder_multipass,
)
from atlas.retrieval.search import search_arxiv
from bench.sweep import CachingClient, checkpointed_sweep


@dataclass(frozen=True)
class Concept:
    idea_id: str
    atom_text: str
    canonical: tuple[str, ...]       # any one of these counts as canonical recall
    aliases: tuple[str, ...]         # important cross-community names
    key_arxiv_ids: tuple[str, ...]   # seminal papers (version-stripped ids)
    # --- n=40 tags (2x2 design + product-honest recall) ---
    pub_year: int = 0                # method's introduction year
    name_derivable: bool = True      # canonical name reconstructable from a plain
                                     # description (DPO) vs coined/opaque (Mamba)
    acceptable_ids: tuple[str, ...] = ()  # seminal + canonical follow-ups; a
                                          # recent near-neighbour can be the damning
                                          # prior art even when the seminal isn't found

    @property
    def prior_art_ids(self) -> tuple[str, ...]:
        """Any-acceptable set (defaults to the seminal ids if none added)."""
        return self.acceptable_ids or self.key_arxiv_ids

    @property
    def cell(self) -> str:
        """2x2 cell for the year x name-derivability analysis."""
        era = "recent" if self.pub_year >= 2022 else "old"
        name = "derivable" if self.name_derivable else "coined"
        return f"{era}/{name}"


# Ground truth: the reframed live ideas, worded to avoid canonical vocabulary,
# paired with the terminology + seminal papers a human reviewer would expect.
_BASE: list[Concept] = [
    Concept(
        "moe",
        "We propose a transformer variant in which a lightweight learned router dispatches each token to a small subset of many parallel feed-forward sub-networks, so total parameters grow while per-token compute stays fixed.",
        canonical=("mixture of experts", "moe"),
        aliases=("sparsely-gated", "sparse experts", "conditional computation",
                 "expert routing", "top-k routing", "sparse mixture of experts"),
        key_arxiv_ids=("1701.06538", "2101.03961", "2006.16668"),  # Shazeer, Switch, GShard
    ),
    Concept(
        "rag",
        "We augment a language model by fetching relevant documents from an external corpus at inference time and conditioning generation on the retrieved passages.",
        canonical=("retrieval-augmented generation", "retrieval augmented generation", "rag"),
        aliases=("retrieval-augmented", "knowledge-grounded generation",
                 "retrieval-augmented language model", "open-domain question answering"),
        key_arxiv_ids=("2005.11401", "2002.08909"),  # Lewis RAG, REALM
    ),
    Concept(
        "diffusion_policy",
        "We learn a robot control policy by training a conditional denoising diffusion model that iteratively refines a noisy action sequence into an executable trajectory.",
        canonical=("diffusion policy", "diffusion policies"),
        aliases=("denoising diffusion", "diffusion model", "generative policy",
                 "action diffusion", "behavior cloning with diffusion"),
        key_arxiv_ids=("2303.04137",),  # Chi et al. Diffusion Policy
    ),
    Concept(
        "ssm_mamba",
        "We replace attention with an input-dependent linear recurrent layer whose state-transition parameters are selected per token, giving linear-time sequence modeling with content-based reasoning.",
        canonical=("state space model", "selective state space", "mamba", "state-space model"),
        aliases=("structured state space", "s4", "linear recurrent",
                 "selective scan", "ssm"),
        key_arxiv_ids=("2312.00752", "2111.00396"),  # Mamba, S4
    ),
    Concept(
        "speculative_decoding",
        "A small fast draft model proposes several future tokens which the large target model then verifies in parallel, accepting the longest correct prefix to speed up generation.",
        canonical=("speculative decoding", "speculative sampling"),
        aliases=("draft-and-verify", "assisted generation", "draft model",
                 "parallel decoding"),
        key_arxiv_ids=("2211.17192", "2302.01318"),  # Leviathan, Chen
    ),
    Concept(
        "clip",
        "We train an image encoder and a text encoder jointly with a contrastive objective over image-caption pairs, so matching pairs are close in a shared embedding space, enabling zero-shot classification.",
        canonical=("clip", "contrastive language-image pre-training",
                   "contrastive language-image pretraining"),
        aliases=("contrastive image-text", "image-text pretraining",
                 "vision-language pretraining", "zero-shot image classification"),
        key_arxiv_ids=("2103.00020", "2102.05918"),  # CLIP, ALIGN
    ),
    Concept(
        "dpo",
        "We align a language model to human preferences by directly optimizing a classification loss on preferred-vs-rejected response pairs, without training a separate reward model or using reinforcement learning.",
        canonical=("direct preference optimization", "dpo"),
        aliases=("preference optimization", "rlhf", "reward-free alignment",
                 "preference-based fine-tuning", "learning from human preferences"),
        key_arxiv_ids=("2305.18290",),  # Rafailov DPO
    ),
    Concept(
        "lora",
        "Instead of updating all weights, we freeze the pretrained model and train only small low-rank update matrices injected into each layer to adapt it to a new task.",
        canonical=("lora", "low-rank adaptation"),
        aliases=("parameter-efficient fine-tuning", "peft", "low-rank update",
                 "adapter", "low-rank fine-tuning"),
        key_arxiv_ids=("2106.09685",),  # Hu et al. LoRA
    ),
    Concept(
        "gan",
        "We train two networks against each other — one synthesizes samples and the other tries to tell them apart from real data — until the synthesized samples are indistinguishable from real ones.",
        canonical=("generative adversarial network", "generative adversarial networks", "gan"),
        aliases=("adversarial training", "adversarial generation",
                 "generator-discriminator", "minimax generative model"),
        key_arxiv_ids=("1406.2661",),  # Goodfellow GAN
    ),
    Concept(
        "vae",
        "We learn a probabilistic encoder mapping inputs to a latent distribution and a decoder reconstructing them, trained with a reconstruction term plus a KL penalty toward a prior so the latent space is smooth and samplable.",
        canonical=("variational autoencoder", "variational autoencoders", "vae"),
        aliases=("variational inference", "latent-variable model",
                 "reparameterization trick", "amortized inference"),
        key_arxiv_ids=("1312.6114",),  # Kingma & Welling VAE
    ),
    Concept(
        "vit",
        "We split an image into fixed-size patches, embed each patch as a token, and feed the sequence to a standard self-attention encoder to classify the image with no convolutions.",
        canonical=("vision transformer", "vit"),
        aliases=("patch embedding", "image transformer",
                 "attention for images", "transformer image classification"),
        key_arxiv_ids=("2010.11929",),  # Dosovitskiy ViT
    ),
    Concept(
        "ppo",
        "We stabilize policy-gradient reinforcement learning by clipping the probability ratio between the new and old policy so each update cannot move the policy too far, avoiding destructive large steps.",
        canonical=("proximal policy optimization", "ppo"),
        aliases=("policy gradient", "clipped surrogate objective",
                 "trust-region policy", "on-policy reinforcement learning"),
        key_arxiv_ids=("1707.06347",),  # Schulman PPO
    ),
    Concept(
        "gnn",
        "We compute node representations on a graph by repeatedly aggregating and transforming features from each node's neighbors, so information propagates along edges over several rounds.",
        canonical=("graph neural network", "graph convolutional network", "message passing"),
        aliases=("graph convolution", "neighborhood aggregation",
                 "node embedding", "graph representation learning"),
        key_arxiv_ids=("1609.02907", "1704.01212"),  # GCN, MPNN
    ),
    Concept(
        "chain_of_thought",
        "We improve a language model's reasoning by prompting it to produce intermediate step-by-step working before giving the final answer, rather than answering directly.",
        canonical=("chain-of-thought", "chain of thought"),
        aliases=("step-by-step reasoning", "intermediate reasoning",
                 "scratchpad", "reasoning prompting"),
        key_arxiv_ids=("2201.11903",),  # Wei CoT
    ),
    Concept(
        "nerf",
        "We represent a 3D scene as a continuous function from spatial coordinate and viewing direction to color and density, trained from posed 2D images and rendered by volumetric ray marching to synthesize novel views.",
        canonical=("neural radiance field", "neural radiance fields", "nerf"),
        aliases=("novel view synthesis", "volumetric rendering",
                 "implicit neural representation", "scene representation network"),
        key_arxiv_ids=("2003.08934",),  # Mildenhall NeRF
    ),
]


# --- 2x2 tags for the base 15: (pub_year, name_derivable, extra acceptable ids) ---
# name_derivable = can the canonical search name be reconstructed from a plain
# description of the mechanism (compositional, e.g. "mixture of experts") vs is it
# a coined token you must already know (e.g. "mamba", "CLIP").
_BASE_TAGS: dict[str, tuple[int, bool, tuple[str, ...]]] = {
    "moe":                  (2017, True,  ("2401.04088",)),   # + Mixtral
    "rag":                  (2020, True,  ()),
    "diffusion_policy":     (2023, True,  ()),
    "ssm_mamba":            (2023, False, ("2405.21060",)),   # + Mamba-2
    "speculative_decoding": (2022, False, ()),
    "clip":                 (2021, False, ()),
    "dpo":                  (2023, True,  ()),
    "lora":                 (2021, True,  ("2305.14314",)),   # + QLoRA
    "gan":                  (2014, True,  ()),
    "vae":                  (2013, True,  ()),
    "vit":                  (2020, True,  ("2012.12877",)),   # + DeiT
    "ppo":                  (2017, True,  ()),
    "gnn":                  (2016, True,  ()),
    "chain_of_thought":     (2022, False, ("2203.11171",)),   # + self-consistency
    "nerf":                 (2020, False, ()),
}


# --- 22 new concepts, chosen to fill the four cells of the year x derivability
# grid to >=9 each, so the off-diagonal cells (coined-but-old, derivable-but-recent)
# can carry a claim about which variable actually drives invented canonicalization.
_NEW: list[Concept] = [
    # ---------- old / derivable ----------
    Concept("seq2seq",
        "We map an input sequence to an output sequence of possibly different length by "
        "encoding the whole input into a fixed vector with one recurrent network and "
        "decoding the output token by token with another.",
        canonical=("sequence to sequence", "sequence-to-sequence", "seq2seq", "encoder-decoder"),
        aliases=("encoder decoder", "neural machine translation", "recurrent encoder decoder"),
        key_arxiv_ids=("1409.3215",), pub_year=2014, name_derivable=True),
    Concept("batchnorm",
        "We stabilize and accelerate deep-network training by normalizing each layer's "
        "pre-activations to zero mean and unit variance over the current mini-batch, then "
        "rescaling and shifting them with learned parameters.",
        canonical=("batch normalization", "batchnorm", "batch norm"),
        aliases=("feature normalization", "internal covariate shift", "activation normalization"),
        key_arxiv_ids=("1502.03167",), pub_year=2015, name_derivable=True),
    # ---------- old / coined ----------
    Concept("word2vec",
        "We learn dense vector representations of words by training a shallow network to "
        "predict a word from its neighbours (or its neighbours from the word), so that "
        "semantically similar words land near each other in the vector space.",
        canonical=("word2vec", "skip-gram", "continuous bag of words", "word embeddings"),
        aliases=("word vectors", "distributed word representation", "cbow", "negative sampling"),
        key_arxiv_ids=("1301.3781",), pub_year=2013, name_derivable=False),
    Concept("adam",
        "We propose a first-order stochastic optimizer that keeps a per-parameter adaptive "
        "learning rate from running averages of the gradient and its square, with bias "
        "correction on those averages.",
        canonical=("adam", "adam optimizer", "adaptive moment estimation"),
        aliases=("adaptive learning rate", "momentum optimizer", "rmsprop", "adaptive gradient"),
        key_arxiv_ids=("1412.6980",), pub_year=2015, name_derivable=False),
    Concept("dropout",
        "We reduce overfitting in large networks by randomly omitting a fraction of units "
        "on each training pass so units cannot co-adapt, which also approximates averaging "
        "over many thinned networks.",
        canonical=("dropout",),
        aliases=("stochastic regularization", "co-adaptation", "model averaging", "regularization"),
        key_arxiv_ids=("1207.0580",), pub_year=2014, name_derivable=False),
    Concept("transformer",
        "We build a sequence model entirely from attention that relates every position to "
        "every other, dropping recurrence and convolution so the whole sequence is processed "
        "in parallel.",
        canonical=("transformer", "self-attention", "scaled dot-product attention"),
        aliases=("multi-head attention", "attention mechanism", "attention is all you need"),
        key_arxiv_ids=("1706.03762",), pub_year=2017, name_derivable=False),
    Concept("bert",
        "We pretrain a bidirectional text encoder by masking random tokens and predicting "
        "them from both their left and right context, then fine-tune the encoder for "
        "downstream language tasks.",
        canonical=("bert", "masked language model", "bidirectional encoder"),
        aliases=("masked language modeling", "mlm", "pretrained language model", "bidirectional transformer"),
        key_arxiv_ids=("1810.04805",), pub_year=2018, name_derivable=False),
    Concept("in_context_learning",
        "We show a very large autoregressive language model can perform a new task from a "
        "few demonstrations placed in its prompt alone, with no gradient updates or "
        "parameter changes.",
        canonical=("in-context learning", "few-shot prompting", "gpt-3"),
        aliases=("prompting", "few-shot learning", "language model few-shot", "emergent abilities"),
        key_arxiv_ids=("2005.14165",), pub_year=2020, name_derivable=False),
    Concept("t5",
        "We cast every language problem — translation, classification, summarization — as "
        "reading text and producing text, and train a single model on all of them in this "
        "one unified format.",
        canonical=("t5", "text-to-text transfer transformer", "text-to-text"),
        aliases=("unified text-to-text", "transfer learning nlp", "multitask text", "text to text framework"),
        key_arxiv_ids=("1910.10683",), pub_year=2019, name_derivable=False),
    # ---------- recent / derivable ----------
    Concept("instruction_tuning",
        "We fine-tune a language model on a large collection of tasks, each phrased as a "
        "natural-language instruction, so it learns to follow instructions for tasks it was "
        "never trained on.",
        canonical=("instruction tuning", "instruction fine-tuning", "instruction-following"),
        aliases=("finetuning on instructions", "flan", "task generalization", "supervised finetuning"),
        key_arxiv_ids=("2210.11416",), pub_year=2022, name_derivable=True, acceptable_ids=("2210.11416", "2109.01652")),
    Concept("rlhf",
        "We align a language model with human intent by first training a reward model on "
        "human comparisons of its outputs, then optimizing the policy against that learned "
        "reward with reinforcement learning.",
        canonical=("reinforcement learning from human feedback", "rlhf"),
        aliases=("reward model", "human feedback", "preference alignment", "learning from comparisons"),
        key_arxiv_ids=("2203.02155",), pub_year=2022, name_derivable=True),
    Concept("self_consistency",
        "We improve reasoning accuracy by sampling many diverse solution paths from a model "
        "and returning the majority final answer, instead of trusting one greedy decode.",
        canonical=("self-consistency", "majority voting", "self consistency decoding"),
        aliases=("sampling and voting", "ensemble decoding", "marginalizing reasoning paths", "majority vote"),
        key_arxiv_ids=("2203.11171",), pub_year=2022, name_derivable=True),
    Concept("classifier_free_guidance",
        "We steer a conditional generator toward its condition without any separate "
        "classifier by jointly training conditional and unconditional versions and "
        "extrapolating between their predictions at sampling time.",
        canonical=("classifier-free guidance", "guidance"),
        aliases=("diffusion guidance", "guidance scale", "conditional generation", "classifier guidance"),
        key_arxiv_ids=("2207.12598",), pub_year=2022, name_derivable=True),
    Concept("grouped_query_attention",
        "We cut the memory bandwidth of attention at inference by sharing each key/value "
        "head across a group of query heads, interpolating between full multi-head and a "
        "single shared key/value.",
        canonical=("grouped-query attention", "grouped query attention", "gqa"),
        aliases=("multi-query attention", "kv cache", "attention head sharing", "mqa"),
        key_arxiv_ids=("2305.13245",), pub_year=2023, name_derivable=True),
    Concept("sliding_window_attention",
        "We bound attention cost for long inputs by letting each token attend only to a "
        "fixed-size window of nearby tokens, while stacked layers still let information "
        "travel across the whole sequence.",
        canonical=("sliding window attention", "local attention", "windowed attention"),
        aliases=("local self-attention", "long-context attention", "attention window", "efficient attention"),
        key_arxiv_ids=("2310.06825",), pub_year=2023, name_derivable=True),
    Concept("process_reward_model",
        "We train a verifier that scores each intermediate reasoning step rather than only "
        "the final answer, and use its step-level judgments to pick better solutions.",
        canonical=("process reward model", "process supervision", "step-level reward"),
        aliases=("outcome reward model", "verifier", "reward modeling", "process-based feedback"),
        key_arxiv_ids=("2305.20050",), pub_year=2023, name_derivable=True),
    Concept("mixture_of_depths",
        "We let a transformer spend compute unevenly along a sequence by routing only a "
        "chosen subset of tokens through each layer's heavy computation and letting the "
        "rest skip it.",
        canonical=("mixture of depths", "mixture-of-depths"),
        aliases=("conditional computation", "token routing", "dynamic compute", "adaptive depth"),
        key_arxiv_ids=("2404.02258",), pub_year=2024, name_derivable=True),
    # ---------- recent / coined ----------
    Concept("flash_attention",
        "We compute exact attention faster and with far less memory by tiling the "
        "computation to keep intermediate blocks in fast on-chip memory and never writing "
        "the full attention matrix to slow memory.",
        canonical=("flashattention", "flash attention"),
        aliases=("io-aware attention", "memory-efficient attention", "fused attention", "exact attention"),
        key_arxiv_ids=("2205.14135",), pub_year=2022, name_derivable=False),
    Concept("chinchilla",
        "We find that for a fixed compute budget the model size and the number of training "
        "tokens should be scaled up in equal proportion, and that prior large models were "
        "badly undertrained on too little data.",
        canonical=("chinchilla", "compute-optimal scaling", "scaling laws"),
        aliases=("scaling law", "compute optimal", "training tokens", "data scaling"),
        key_arxiv_ids=("2203.15556",), pub_year=2022, name_derivable=False),
    Concept("toolformer",
        "We teach a language model to decide on its own when to call an external tool, which "
        "one to call, and how to splice the returned result back into its generation, learned "
        "in a self-supervised way.",
        canonical=("toolformer", "tool use", "tool-augmented language model"),
        aliases=("api calls", "tool learning", "augmented language model", "function calling"),
        key_arxiv_ids=("2302.04761",), pub_year=2023, name_derivable=False),
    Concept("hyena",
        "We replace attention with a recurrence of long, implicitly-parameterized "
        "convolutions combined with data-controlled gating, matching attention quality at "
        "sub-quadratic cost.",
        canonical=("hyena", "hyena hierarchy"),
        aliases=("long convolution", "implicit convolution", "subquadratic attention", "gated convolution"),
        key_arxiv_ids=("2302.10866",), pub_year=2023, name_derivable=False),
    Concept("constitutional_ai",
        "We train a harmless assistant that critiques and revises its own responses against "
        "a written set of principles, so it needs far fewer human labels for what counts as "
        "harmful.",
        canonical=("constitutional ai", "rlaif"),
        aliases=("ai feedback", "self-critique", "principle-based alignment",
                 "reinforcement learning from ai feedback"),
        key_arxiv_ids=("2212.08073",), pub_year=2022, name_derivable=False),
]


def _apply_base_tags(concepts: list[Concept]) -> list[Concept]:
    """Attach the 2x2 tags to the original 15 without rewriting each literal."""
    import dataclasses
    out = []
    for c in concepts:
        year, derivable, extra = _BASE_TAGS[c.idea_id]
        out.append(dataclasses.replace(
            c, pub_year=year, name_derivable=derivable,
            acceptable_ids=tuple(dict.fromkeys(c.key_arxiv_ids + extra)),
        ))
    return out


GROUND_TRUTH: list[Concept] = _apply_base_tags(_BASE) + _NEW


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower())


def _term_present(term: str, blob: str, blob_tokens: set[str]) -> bool:
    """A short term (<=4 chars, e.g. 'moe', 'rag') must match as a whole token to
    avoid spurious substring hits; longer phrases match as substrings."""
    t = _norm(term).strip()
    if not t:
        return False
    if len(t) <= 4 and " " not in t:
        return t in blob_tokens
    return t in blob


def _recall(terms: tuple[str, ...], blob: str, blob_tokens: set[str]) -> tuple[int, int]:
    hits = sum(1 for t in terms if _term_present(t, blob, blob_tokens))
    return hits, len(terms)


# Canonicalization outcomes, worst-to-mildest failure. Separating "invented" (a
# hallucinated name in no taxonomy) from "related" (a real but wrong concept) and
# "empty" (honest don't-know) is the point: for a research assistant, inventing
# terminology is a severe error while empty is acceptable uncertainty.
OUTCOMES = ("correct_canonical", "correct_alias", "related", "invented", "empty")


def _matches_term(gt_term: str, generated: str) -> bool:
    """Does a GENERATED canonical term denote the accepted `gt_term`? Tighter than
    substring matching: a long invented phrase that merely *contains* a short accepted
    term (e.g. "Input-Dependent Linear Recurrent Layer" ⊃ "linear recurrent") is NOT a
    match — otherwise every hallucination scores as a partial alias hit."""
    gtn, genn = _norm(gt_term), _norm(generated)
    if not gtn or not genn:
        return False
    gts, gens = gtn.split(), genn.split()
    if len(gtn) <= 4 and " " not in gtn:      # acronym: whole-token
        return gtn in set(gens)
    if gtn == genn:
        return True
    if genn in gtn:                            # generated is a fragment of the accepted name
        return True
    if gtn in genn and len(gens) - len(gts) <= 1:  # accepted name + at most one extra token
        return True
    return False


def classify_canonicalization(concept: Concept, generated_canonical: list[str]) -> str:
    """Classify the ladder's declared canonical name(s) against ground truth + the
    taxonomy into one of OUTCOMES."""
    terms = [g for g in generated_canonical if g.strip()]
    if not terms:
        return "empty"
    if any(_matches_term(c, g) for g in terms for c in concept.canonical):
        return "correct_canonical"
    if any(_matches_term(a, g) for g in terms for a in concept.aliases):
        return "correct_alias"
    if any(taxonomy.is_known(g) for g in terms):
        return "related"   # a real concept, just not this one
    return "invented"      # hallucinated terminology — the severe failure mode


def _canonical_rank(canonical: tuple[str, ...], queries: list[str]) -> int | None:
    """Position (1-indexed) of the first query that contains a canonical term.
    Rank matters: MoE generated at rank 18 is far weaker than at rank 1 because
    the candidate cap slices from the top."""
    for i, q in enumerate(queries, 1):
        qn = _norm(q)
        toks = set(qn.split())
        if any(_term_present(t, qn, toks) for t in canonical):
            return i
    return None


# Candidate-cap sweep points: retrieve deep once, score recall at each cutoff so
# we can see where adding candidates stops paying off (this is the paper figure).
CAP_SWEEP = (4, 8, 12, 16, 20, 30)
MAX_POOL = 30  # deepest pool we retrieve; every cap is a slice of this


@dataclass
class Stage2Row:
    idea_id: str
    canonical_hit: bool
    canonical_rank: int | None          # position of first canonical query
    outcome: str                        # one of OUTCOMES
    alias_hits: int
    alias_total: int
    priorart_id_hit: bool               # STRICT seminal, at k (headline)
    priorart_title_hit: bool            # at k (headline)
    priorart_any_id_hit: bool = False   # any-acceptable id (seminal + follow-ups), at k
    id_recall_at: dict[int, bool] = field(default_factory=dict)      # strict seminal, cap -> hit
    any_id_recall_at: dict[int, bool] = field(default_factory=dict)  # any-acceptable, cap -> hit
    title_recall_at: dict[int, bool] = field(default_factory=dict)   # cap -> hit
    canonical_generated: list[str] = field(default_factory=list)    # ladder canonical_names
    queries: list[str] = field(default_factory=list)
    pool: list[dict] = field(default_factory=list)  # [{id,title}] ordered, for trace
    n_candidates: int = 0
    ladder_error: str | None = None
    # arm + verify/HyDE metadata + 2x2 tags
    arm: str = "single"
    n_discarded: int = 0                # verify: specific queries dropped as incoherent
    fallback_fired: bool = False        # verify: every specific query discarded -> broad only
    verify_decisions: list[dict] = field(default_factory=list)  # [{query,coherence,accepted}]
    cell: str = ""
    pub_year: int = 0
    name_derivable: bool = True


def _hit_indices(cands: list, concept: Concept) -> tuple[int | None, int | None, int | None]:
    """1-indexed discovery-order position of the first STRICT-seminal id match, the
    first ANY-acceptable id match (seminal + canonical follow-ups), and the first
    title match. Strict is the hard prior-art target; any-acceptable reflects that a
    recent near-neighbour can be the damning prior art for a user's specific variant."""
    strict_idx = any_idx = title_idx = None
    for i, c in enumerate(cands, 1):
        pid = c.paper_id.split("v")[0]
        if strict_idx is None and pid in concept.key_arxiv_ids:
            strict_idx = i
        if any_idx is None and pid in concept.prior_art_ids:
            any_idx = i
        if title_idx is None:
            tn = _norm(c.title or "")
            toks = set(tn.split())
            if any(_term_present(t, tn, toks) for t in concept.canonical + concept.aliases):
                title_idx = i
        if strict_idx is not None and any_idx is not None and title_idx is not None:
            break
    return strict_idx, any_idx, title_idx


ARMS = ("single", "multipass", "hyde", "verify")


def _titles_fn(client: httpx.Client):
    def _titles(q: str) -> list[str]:
        try:
            return [c.title for c in search_arxiv(q, max_results=5, client=client)]
        except Exception:  # noqa: BLE001
            return []
    return _titles


def _abstracts_fn(client: httpx.Client):
    """For the verify gate: the pool a query retrieves, as (title. abstract) text
    to embed against the proposal."""
    def _abstracts(q: str) -> list[str]:
        try:
            return [f"{c.title}. {c.abstract or ''}".strip()
                    for c in search_arxiv(q, max_results=5, client=client)]
        except Exception:  # noqa: BLE001
            return []
    return _abstracts


def evaluate(concept: Concept, *, k: int, max_queries: int, arm: str,
             client: httpx.Client) -> Stage2Row:
    tags = dict(arm=arm, cell=concept.cell, pub_year=concept.pub_year,
                name_derivable=concept.name_derivable)
    # --- capability 1+2: canonicalization ---
    try:
        if arm == "multipass":
            ladder = build_ladder_multipass(concept.atom_text, _titles_fn(client), per_query=3)
        elif arm == "hyde":
            ladder = build_ladder_hyde(concept.atom_text)
        else:  # "single" and "verify" both start from a cold ladder
            ladder = build_ladder(concept.atom_text)
        err = None
    except Exception as e:  # noqa: BLE001
        return Stage2Row(concept.idea_id, False, None, "empty", 0, len(concept.aliases),
                         False, False, ladder_error=f"{type(e).__name__}: {e}", **tags)
    queries = all_queries(ladder)
    ladder_blob = _norm(" | ".join(queries))
    ladder_tokens = set(ladder_blob.split())
    canon_hits, _ = _recall(concept.canonical, ladder_blob, ladder_tokens)
    alias_hits, alias_total = _recall(concept.aliases, ladder_blob, ladder_tokens)
    canon_rank = _canonical_rank(concept.canonical, queries)
    outcome = classify_canonicalization(concept, list(ladder.canonical_names))

    # --- verify arm: validate specific queries against the PROPOSAL, drop the
    # incoherent ones (anti-poisoning), always keep a broader-field fallback ---
    n_discarded = 0
    fallback_fired = False
    verify_decisions: list[dict] = []
    fire_queries = queries
    if arm == "verify":
        from atlas.retrieval.verify import verified_plan
        specific = list(dict.fromkeys(ladder.canonical_names + ladder.aliases))
        broader = list(dict.fromkeys(
            ladder.parent_concepts + ladder.adjacent_concepts + ladder.competing_terminology))
        plan = verified_plan(concept.atom_text, specific[:max_queries], broader,
                             _abstracts_fn(client))
        n_discarded = plan.n_discarded
        fallback_fired = plan.fallback_fired
        verify_decisions = [{"query": d.query, "coherence": round(d.coherence, 3),
                             "accepted": d.accepted} for d in plan.decisions]
        fire_queries = plan.queries or queries

    # --- capability 3: retrieve a DEEP pool once, in (fired) query order ---
    cands = []
    seen: set[str] = set()
    for q in fire_queries[:max_queries]:
        if len(seen) >= MAX_POOL:
            break
        try:
            for c in search_arxiv(q, max_results=8, client=client):
                if c.paper_id not in seen:
                    seen.add(c.paper_id)
                    cands.append(c)
        except Exception:  # noqa: BLE001, S112
            continue
        time.sleep(0.5)

    strict_idx, any_idx, title_idx = _hit_indices(cands, concept)
    id_recall_at = {cap: (strict_idx is not None and strict_idx <= cap) for cap in CAP_SWEEP}
    any_id_recall_at = {cap: (any_idx is not None and any_idx <= cap) for cap in CAP_SWEEP}
    title_recall_at = {cap: (title_idx is not None and title_idx <= cap) for cap in CAP_SWEEP}

    return Stage2Row(
        idea_id=concept.idea_id,
        canonical_hit=canon_hits > 0,
        canonical_rank=canon_rank,
        outcome=outcome,
        alias_hits=alias_hits,
        alias_total=alias_total,
        priorart_id_hit=(strict_idx is not None and strict_idx <= k),
        priorart_title_hit=(title_idx is not None and title_idx <= k),
        priorart_any_id_hit=(any_idx is not None and any_idx <= k),
        id_recall_at=id_recall_at,
        any_id_recall_at=any_id_recall_at,
        title_recall_at=title_recall_at,
        canonical_generated=list(ladder.canonical_names),
        queries=fire_queries,
        pool=[{"id": c.paper_id, "title": c.title} for c in cands[:MAX_POOL]],
        n_candidates=len(cands),
        ladder_error=err,
        n_discarded=n_discarded,
        fallback_fired=fallback_fired,
        verify_decisions=verify_decisions,
        **tags,
    )


def _sparkline(fracs: list[float]) -> str:
    blocks = "▁▂▃▄▅▆▇█"
    return "".join(blocks[min(len(blocks) - 1, int(round(f * (len(blocks) - 1))))]
                   for f in fracs)


def format_report(rows: list[Stage2Row], k: int, wall: float) -> str:
    n = len(rows)
    valid = [r for r in rows if r.ladder_error is None]
    d = len(valid) or 1
    canon = sum(r.canonical_hit for r in valid)              # recognition
    ranks = [r.canonical_rank for r in valid if r.canonical_rank is not None]
    mean_rank = sum(ranks) / len(ranks) if ranks else float("nan")
    outcome_counts = {o: sum(r.outcome == o for r in valid) for o in OUTCOMES}
    invented = outcome_counts["invented"]
    alias_num = sum(r.alias_hits for r in valid)
    alias_den = sum(r.alias_total for r in valid)
    id_hit = sum(r.priorart_id_hit for r in valid)
    any_id_hit = sum(r.priorart_any_id_hit for r in valid)
    title_hit = sum(r.priorart_title_hit for r in valid)
    arm = valid[0].arm if valid else "single"

    # cap sweep: mean recall over ideas at each cutoff
    id_curve = [sum(r.id_recall_at.get(cap, False) for r in valid) / d for cap in CAP_SWEEP]
    any_curve = [sum(r.any_id_recall_at.get(cap, False) for r in valid) / d for cap in CAP_SWEEP]
    title_curve = [sum(r.title_recall_at.get(cap, False) for r in valid) / d for cap in CAP_SWEEP]

    # 2x2: invented-rate per cell (the core year x derivability analysis)
    cells = sorted({r.cell for r in valid})
    cell_rows = []
    for cell in cells:
        cr = [r for r in valid if r.cell == cell]
        inv = sum(r.outcome == "invented" for r in cr)
        rec = sum(r.canonical_hit for r in cr)
        cell_rows.append((cell, len(cr), rec, inv))

    L = [
        f"# Stage-2 decomposition benchmark (concept canonicalization — arm: {arm})",
        "",
        f"- Ideas: **{n}** (reframed proposals; canonical vocabulary deliberately removed)",
        f"- **Canonical Recognition: {canon}/{len(valid)} = {canon/d:.3f}** "
        "— did the ladder generate the accepted name AT ALL (e.g. \"mixture of experts\")?",
        f"- **Canonical Rank (mean | conditional on recognition, n={len(ranks)}): "
        f"{mean_rank:.1f}** — position of the first canonical query, computed ONLY over "
        "the recognized cases (so it cannot be inflated by the misses).",
        f"- **False Canonicalization Rate: {invented}/{len(valid)} = {invented/d:.3f}** "
        "— fraction where the ladder INVENTED a name in no taxonomy (the severe failure).",
        f"- **Alias Recall: {alias_num}/{alias_den} = {alias_num/(alias_den or 1):.3f}** "
        "— fraction of important cross-community aliases produced.",
        f"- **Prior-Art Recall@{k} (strict seminal id): {id_hit}/{len(valid)} = {id_hit/d:.3f}** "
        "— the seminal paper's exact id in the top-K pool (the hard, clean target).",
        f"- **Prior-Art Recall@{k} (any-acceptable id): {any_id_hit}/{len(valid)} = {any_id_hit/d:.3f}** "
        "— seminal OR a canonical follow-up (a recent near-neighbour can be the damning prior art).",
        f"- **Prior-Art Recall@{k} (canonical title): {title_hit}/{len(valid)} = {title_hit/d:.3f}** "
        "— any top-K candidate titled with a canonical/alias term (topical reach, NOT prior art).",
        f"- Wall time: **{wall:.0f}s**",
        "",
        "## Recall vs candidate count (the cap sweep)",
        "",
        "Retrieve the pool once, score recall at each cutoff. This is where the live "
        "tier's `MAX_CANDS=4` bleeds recall — read across the row to find where it plateaus.",
        "",
        "| cutoff | " + " | ".join(f"@{c}" for c in CAP_SWEEP) + " | curve |",
        "|---|" + "---|" * len(CAP_SWEEP) + "---|",
        "| **title recall** | " + " | ".join(f"{v:.2f}" for v in title_curve)
        + f" | `{_sparkline(title_curve)}` |",
        "| **any-acceptable id** | " + " | ".join(f"{v:.2f}" for v in any_curve)
        + f" | `{_sparkline(any_curve)}` |",
        "| **strict seminal id** | " + " | ".join(f"{v:.2f}" for v in id_curve)
        + f" | `{_sparkline(id_curve)}` |",
        "",
        "## Invented-rate by 2×2 cell (year × name-derivability)",
        "",
        "The off-diagonal cells are the informative ones: if *coined-but-old* canonicalizes "
        "fine, training-data frequency — not coinedness — is the driver.",
        "",
        "| cell | n | recognized | invented |",
        "|---|---|---|---|",
        *[f"| {cell} | {tot} | {rec}/{tot} | {inv}/{tot} |" for cell, tot, rec, inv in cell_rows],
        "",
        "## Canonicalization outcome distribution (failure modes)",
        "",
        "Not all misses are equal — an *invented* name is a severe error, *related* is a "
        "real-but-wrong concept, *empty* is honest uncertainty.",
        "",
        "| " + " | ".join(OUTCOMES) + " |",
        "|" + "---|" * len(OUTCOMES),
        "| " + " | ".join(f"{outcome_counts[o]}" for o in OUTCOMES) + " |",
        "",
        "## Per-idea",
        "",
        "| idea | outcome | canon rank | aliases | id@K | title@K | #cand | top canonical queries |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.ladder_error:
            L.append(f"| {r.idea_id} | ERROR | | | | | | {r.ladder_error} |")
            continue
        qpreview = ", ".join(r.queries[:3])
        rank = f"r{r.canonical_rank}" if r.canonical_rank is not None else "—"
        L.append(
            f"| {r.idea_id} | {r.outcome} | {rank} "
            f"| {r.alias_hits}/{r.alias_total} "
            f"| {'✅' if r.priorart_id_hit else '❌'} "
            f"| {'✅' if r.priorart_title_hit else '❌'} "
            f"| {r.n_candidates} | `{qpreview}` |"
        )
    L += ["", "_Per-example traces (GT → generated canonical → queries → returned "
          "papers) in `stage2_trace.json`._"]
    return "\n".join(L)


def build_trace(rows: list[Stage2Row], concepts: list[Concept]) -> list[dict]:
    """Auditable per-example trace: ground truth -> what the ladder generated ->
    what it searched -> what came back. Makes every recall number debuggable."""
    by_id = {c.idea_id: c for c in concepts}
    trace = []
    for r in rows:
        gt = by_id[r.idea_id]
        trace.append({
            "idea_id": r.idea_id,
            "arm": r.arm,
            "cell": r.cell,
            "pub_year": r.pub_year,
            "name_derivable": r.name_derivable,
            "ground_truth": {
                "canonical": list(gt.canonical),
                "aliases": list(gt.aliases),
                "key_arxiv_ids": list(gt.key_arxiv_ids),
                "acceptable_ids": list(gt.prior_art_ids),
            },
            "generated_canonical_terms": r.canonical_generated,
            "canonical_recognized": r.canonical_hit,
            "canonicalization_outcome": r.outcome,
            "canonical_rank": r.canonical_rank,
            "verify_decisions": r.verify_decisions,
            "verify_n_discarded": r.n_discarded,
            "verify_fallback_fired": r.fallback_fired,
            "queries_fired": r.queries,
            "returned_papers": r.pool,
            "prior_art_strict_id_hit_at_k": r.priorart_id_hit,
            "prior_art_any_id_hit_at_k": r.priorart_any_id_hit,
            "prior_art_title_hit_at_k": r.priorart_title_hit,
            "ladder_error": r.ladder_error,
        })
    return trace


def main() -> None:
    args = [a for a in sys.argv[1:]]
    k = 20
    max_queries = 8
    arm = "single"
    out_dir = Path.cwd() / "bench_out"
    i = 0
    while i < len(args):
        if args[i] == "--k":
            k = int(args[i + 1]); i += 2
        elif args[i] == "--max-queries":
            max_queries = int(args[i + 1]); i += 2
        elif args[i] == "--arm":
            arm = args[i + 1]; i += 2
        elif args[i] == "--multipass":  # back-compat alias
            arm = "multipass"; i += 1
        else:
            out_dir = Path(args[i]); i += 1
    if arm not in ARMS:
        raise SystemExit(f"--arm must be one of {ARMS}, got {arm!r}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[stage2] evaluating {len(GROUND_TRUTH)} reframed ideas "
          f"(k={k}, max_queries={max_queries}, arm={arm})...", flush=True)
    t0 = time.time()
    config = {"k": k, "max_queries": max_queries, "arm": arm}
    with httpx.Client(timeout=90.0, follow_redirects=True) as raw_client:
        client = CachingClient(raw_client, out_dir / "http_cache")

        def _eval_row(c: Concept) -> dict:
            r = evaluate(c, k=k, max_queries=max_queries, arm=arm, client=client)
            print(f"[stage2] {c.idea_id:22s} outcome={r.outcome:17s} "
                  f"alias={r.alias_hits}/{r.alias_total} "
                  f"strict={r.priorart_id_hit} any={r.priorart_any_id_hit} "
                  f"disc={r.n_discarded} fb={r.fallback_fired} "
                  f"q0={r.queries[0] if r.queries else '-'!r}", flush=True)
            return r.__dict__

        raw_rows = checkpointed_sweep(
            list(GROUND_TRUTH), lambda concept: concept.idea_id, _eval_row,
            out_dir / "stage2_rows.jsonl", config,
        )

    def _restore(row: dict) -> Stage2Row:
        values = {key: value for key, value in row.items() if key != "_key"}
        for key in ("id_recall_at", "any_id_recall_at", "title_recall_at"):
            values[key] = {int(k): v for k, v in values.get(key, {}).items()}
        return Stage2Row(**values)

    rows = [_restore(row) for row in raw_rows]
    wall = time.time() - t0
    report = format_report(rows, k, wall)
    (out_dir / "stage2_report.md").write_text(report, encoding="utf-8")
    (out_dir / "stage2_rows.json").write_text(
        json.dumps([r.__dict__ for r in rows], indent=2), encoding="utf-8")
    (out_dir / "stage2_trace.json").write_text(
        json.dumps(build_trace(rows, GROUND_TRUTH), indent=2), encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
