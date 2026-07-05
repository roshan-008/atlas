"""Benchmark v2: extended concept set + dev/holdout split (benchmark hygiene).

Two hygiene problems with the original n=37 set:

1. **Implicit overfitting** — every retrieval fix is validated against the same
   37 ideas that motivated it, so the eval set silently becomes a tuning set.
   v2 introduces a deterministic dev/holdout split: tune on `dev`, report
   `holdout` (and full-set) numbers.
2. **Cell power** — the 2x2 (era x name-derivability) analysis is the
   benchmark's core claim, but some cells were thin. The 18 extension concepts
   below deliberately fill all four cells.

Curation rule for extension concepts: an idea enters this list only with a
seminal arXiv id the curator is *certain* of — a wrong ground-truth id is
worse than a smaller n. Atom texts paraphrase the mechanism and avoid the
canonical name, exactly like the base set.
"""

from __future__ import annotations

import hashlib

from bench.stage2 import GROUND_TRUTH, Concept

# --- extension concepts (n=18), filling the 2x2 grid ---

EXTENSION: list[Concept] = [
    # ---------- old / derivable ----------
    Concept(
        "batch_norm",
        "We stabilize and accelerate deep network training by standardizing each "
        "layer's activations using the statistics of the current mini-batch, with "
        "learned scale and shift parameters restoring representational power.",
        canonical=("batch normalization", "batchnorm", "batch norm"),
        aliases=("internal covariate shift", "normalization layer",
                 "mini-batch statistics", "activation normalization"),
        key_arxiv_ids=("1502.03167",), pub_year=2015, name_derivable=True,
    ),
    Concept(
        "layer_norm",
        "We normalize each training example's summed inputs across the hidden units "
        "of a layer, rather than across the batch, so the normalization works with "
        "any batch size and in recurrent networks.",
        canonical=("layer normalization", "layernorm", "layer norm"),
        aliases=("normalization layer", "per-example normalization",
                 "recurrent network normalization", "batch normalization"),
        key_arxiv_ids=("1607.06450",), pub_year=2016, name_derivable=True,
    ),
    Concept(
        "knowledge_distillation",
        "We compress a large trained model into a smaller one by training the small "
        "model to match the large model's softened output distribution instead of "
        "only the hard labels.",
        canonical=("knowledge distillation", "distillation"),
        aliases=("teacher-student training", "soft targets", "model compression",
                 "dark knowledge"),
        key_arxiv_ids=("1503.02531",), pub_year=2015, name_derivable=True,
    ),
    Concept(
        "resnet",
        "We train very deep networks by adding identity shortcut connections so "
        "each block only needs to learn a residual correction to its input, which "
        "removes the degradation problem at depth.",
        canonical=("residual learning", "residual network", "resnet"),
        aliases=("skip connection", "identity shortcut", "deep residual",
                 "shortcut connection"),
        key_arxiv_ids=("1512.03385",), pub_year=2015, name_derivable=True,
    ),
    Concept(
        "ddpm",
        "We generate samples by learning to reverse a fixed process that gradually "
        "adds Gaussian noise to data, training a network to denoise step by step "
        "and sampling by iterating it from pure noise.",
        canonical=("denoising diffusion probabilistic model", "diffusion model", "ddpm"),
        aliases=("score-based generative model", "iterative denoising",
                 "reverse diffusion", "noise schedule"),
        key_arxiv_ids=("2006.11239",), pub_year=2020, name_derivable=True,
    ),
    Concept(
        "rope",
        "We encode token positions by rotating query and key vectors by a "
        "position-dependent angle, so attention scores depend on relative offsets "
        "and extrapolate more gracefully.",
        canonical=("rotary position embedding", "rotary positional embedding", "rope"),
        aliases=("roformer", "relative position encoding", "position encoding",
                 "rotation matrix embedding"),
        key_arxiv_ids=("2104.09864",), pub_year=2021, name_derivable=True,
    ),
    Concept(
        "latent_diffusion",
        "We make high-resolution image generation tractable by running the "
        "denoising generative process in the compressed latent space of a "
        "pretrained autoencoder instead of pixel space.",
        canonical=("latent diffusion", "latent diffusion model"),
        aliases=("stable diffusion", "diffusion in latent space",
                 "high-resolution image synthesis", "autoencoder latent space"),
        key_arxiv_ids=("2112.10752",), pub_year=2021, name_derivable=True,
    ),
    Concept(
        "mae_pretraining",
        "We pretrain a vision encoder by hiding a large random subset of image "
        "patches and training the model to reconstruct the missing pixels from the "
        "visible ones, using an asymmetric encoder-decoder.",
        canonical=("masked autoencoder", "masked image modeling", "mae"),
        aliases=("masked pretraining", "patch masking", "reconstruction pretraining",
                 "self-supervised vision pretraining"),
        key_arxiv_ids=("2111.06377",), pub_year=2021, name_derivable=True,
    ),
    # ---------- old / coined ----------
    Concept(
        "adam_optimizer",
        "We adapt each parameter's learning rate using exponentially decayed "
        "running estimates of the gradient's first and second moments, with bias "
        "correction for the early steps.",
        canonical=("adam", "adaptive moment estimation"),
        aliases=("adaptive learning rate", "momentum", "rmsprop", "adagrad"),
        key_arxiv_ids=("1412.6980",), pub_year=2014, name_derivable=False,
    ),
    Concept(
        "moco",
        "We enable contrastive representation learning with many negatives by "
        "maintaining a queue of encoded samples and a slowly moving-averaged "
        "encoder that keeps the queue's keys consistent.",
        canonical=("momentum contrast", "moco"),
        aliases=("contrastive learning", "dictionary queue", "momentum encoder",
                 "instance discrimination"),
        key_arxiv_ids=("1911.05722",), pub_year=2019, name_derivable=False,
    ),
    Concept(
        "simclr",
        "We learn visual representations without labels by maximizing agreement "
        "between two augmented views of the same image with a contrastive loss, "
        "using strong augmentation and a projection head.",
        canonical=("simclr", "simple framework for contrastive learning"),
        aliases=("contrastive learning", "data augmentation", "nt-xent",
                 "projection head"),
        key_arxiv_ids=("2002.05709",), pub_year=2020, name_derivable=False,
    ),
    Concept(
        "alibi",
        "We drop learned position embeddings and instead bias each attention score "
        "with a head-specific penalty proportional to the query-key distance, "
        "letting models trained on short sequences run on much longer ones.",
        canonical=("alibi", "attention with linear biases"),
        aliases=("length extrapolation", "train short test long",
                 "relative position bias", "positional bias"),
        key_arxiv_ids=("2108.12409",), pub_year=2021, name_derivable=False,
    ),
    # ---------- recent / derivable ----------
    Concept(
        "tree_of_thoughts",
        "We let a language model solve hard problems by exploring a branching "
        "search over intermediate reasoning states, evaluating partial progress "
        "and backtracking, instead of committing to one linear chain.",
        canonical=("tree of thoughts", "tree-of-thought"),
        aliases=("deliberate problem solving", "search over reasoning",
                 "branching reasoning", "lookahead and backtracking"),
        key_arxiv_ids=("2305.10601",), pub_year=2023, name_derivable=True,
    ),
    Concept(
        "self_instruct",
        "We improve a language model's instruction-following by bootstrapping: the "
        "model generates its own instructions and responses from a small seed set, "
        "filters them, and is fine-tuned on the synthetic data.",
        canonical=("self-instruct", "self-generated instructions"),
        aliases=("instruction tuning", "bootstrapped instructions",
                 "synthetic instruction data", "seed tasks"),
        key_arxiv_ids=("2212.10560",), pub_year=2022, name_derivable=True,
    ),
    Concept(
        "llm_as_judge",
        "We evaluate open-ended model responses by asking a strong language model "
        "to act as the grader, comparing answers pairwise or scoring them against "
        "a rubric, and validate its agreement with human preferences.",
        canonical=("llm-as-a-judge", "llm as a judge"),
        aliases=("mt-bench", "chatbot arena", "automatic evaluation",
                 "pairwise comparison"),
        key_arxiv_ids=("2306.05685",), pub_year=2023, name_derivable=True,
    ),
    # ---------- recent / coined ----------
    Concept(
        "rwkv",
        "We combine transformer-style parallelizable training with RNN-style "
        "constant-memory inference by replacing attention with a learned "
        "time-decay mixing of past token information.",
        canonical=("rwkv",),
        aliases=("linear attention", "receptance weighted key value",
                 "rnn transformer hybrid", "time mixing"),
        key_arxiv_ids=("2305.13048",), pub_year=2023, name_derivable=False,
    ),
    Concept(
        "gptq",
        "We quantize a large language model's weights to very low bit-width after "
        "training, one layer at a time, using approximate second-order information "
        "to choose rounding that minimizes output error.",
        canonical=("gptq",),
        aliases=("post-training quantization", "weight quantization",
                 "second-order quantization", "optimal brain quantization"),
        key_arxiv_ids=("2210.17323",), pub_year=2022, name_derivable=False,
    ),
    Concept(
        "react_prompting",
        "We interleave a language model's chain of reasoning with concrete actions "
        "against external tools, feeding observations back into the reasoning, so "
        "the model can look things up while it thinks.",
        canonical=("react",),
        aliases=("reasoning and acting", "tool use", "interleaved reasoning and actions",
                 "language model agent"),
        key_arxiv_ids=("2210.03629",), pub_year=2022, name_derivable=False,
    ),
]

GROUND_TRUTH_V2: list[Concept] = GROUND_TRUTH + EXTENSION


# --- deterministic dev/holdout split ---

DEV_FRACTION = 3 / 5  # 60% dev / 40% holdout


def split_of(idea_id: str) -> str:
    """Deterministic split assignment: same idea, same split, forever.

    sha256 (not `hash()`) so the assignment is stable across processes and
    Python versions — a split that reshuffles between runs is no split."""
    digest = hashlib.sha256(idea_id.encode("utf-8")).hexdigest()
    return "dev" if int(digest[:8], 16) % 5 < DEV_FRACTION * 5 else "holdout"


def dev_concepts(concepts: list[Concept] | None = None) -> list[Concept]:
    return [c for c in (concepts or GROUND_TRUTH_V2) if split_of(c.idea_id) == "dev"]


def holdout_concepts(concepts: list[Concept] | None = None) -> list[Concept]:
    return [c for c in (concepts or GROUND_TRUTH_V2) if split_of(c.idea_id) == "holdout"]


def cell_counts(concepts: list[Concept] | None = None) -> dict[str, dict[str, int]]:
    """Per-cell concept counts, split by dev/holdout — the sample-size table."""
    out: dict[str, dict[str, int]] = {}
    for concept in concepts or GROUND_TRUTH_V2:
        cell = out.setdefault(concept.cell, {"dev": 0, "holdout": 0})
        cell[split_of(concept.idea_id)] += 1
    return out
