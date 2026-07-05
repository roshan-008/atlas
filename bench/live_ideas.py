"""Curated labelled ideas for the live tier.

reframed  — reworded descriptions of well-known, heavily-published techniques.
            Real retrieval should surface prior art -> expect PRIOR_ART.
genuine   — deliberately implausible novel combinations with no real prior
            art -> expect NO_PRIOR_ART_FOUND_IN_SCOPE.

The proposals are worded to AVOID the canonical name of the technique, so the
system must match on concepts, not string overlap.
"""

from __future__ import annotations

from bench.harness import NO_PRIOR_ART, PRIOR_ART, Idea

# (proposal_text, label, category)
_REFRAMED = [
    ("We propose a transformer variant in which a lightweight learned router "
     "dispatches each token to a small subset of many parallel feed-forward "
     "sub-networks, so total parameters grow while per-token compute stays fixed.",
     "moe"),
    ("We propose conditioning a language model's generation on passages fetched "
     "at inference time from an external document index, so the model can cite "
     "up-to-date facts it never memorised in its weights.",
     "rag"),
    ("We propose generating a robot's continuous action sequences by iteratively "
     "denoising random noise into a trajectory, conditioned on visual "
     "observations, rather than regressing a single action.",
     "diffusion_policy"),
    ("We propose replacing self-attention with a selective linear-time state "
     "space recurrence whose parameters depend on the input, giving long-range "
     "sequence modelling at sub-quadratic cost.",
     "ssm_mamba"),
    ("We propose accelerating autoregressive text generation by drafting several "
     "future tokens with a small cheap model and verifying them in parallel with "
     "the large model in a single forward pass.",
     "speculative_decoding"),
    ("We propose pretraining a joint image-text embedding space by pulling matched "
     "image and caption pairs together and pushing mismatched pairs apart over a "
     "very large web dataset.",
     "clip"),
    ("We propose fine-tuning a language model from human preference comparisons by "
     "directly optimising a classification-style objective over chosen-versus-"
     "rejected response pairs, without training a separate reward model.",
     "dpo"),
    ("We propose adapting a large pretrained model to a downstream task by freezing "
     "its weights and training only small injected low-rank update matrices.",
     "lora"),
]

_GENUINE = [
    ("We propose using the fermentation kinetics of sourdough starter cultures as "
     "a biologically-derived positional encoding scheme for transformer sequence "
     "models.",
     "sourdough_pe"),
    ("We propose training neural network weights by encoding them into the spin "
     "states of a colony of tardigrades kept in cryptobiosis and reading them back "
     "with a magnetometer.",
     "tardigrade_weights"),
    ("We propose a gradient-descent optimiser whose learning-rate schedule is driven "
     "in real time by the fluctuating market price of frozen orange juice futures.",
     "oj_futures_lr"),
    ("We propose representing attention keys and queries as the harmonic overtones of "
     "Tibetan singing bowls and computing attention scores by physical acoustic "
     "resonance in a sealed chamber.",
     "singing_bowl_attention"),
    ("We propose a language model tokenizer that segments text according to the "
     "migratory flight paths of monarch butterflies recorded by satellite tags.",
     "monarch_tokenizer"),
    ("We propose scheduling distributed training synchronisation barriers to coincide "
     "with the tidal cycles of the Bay of Fundy to reduce gradient staleness.",
     "tidal_barrier"),
    ("We propose encoding convolutional filter banks as the crystallisation patterns "
     "of supersaturated honey and evaluating them through optical diffraction.",
     "honey_conv"),
    ("We propose a reinforcement-learning reward signal derived from the collective "
     "purring frequency of a room full of domestic cats observing the agent.",
     "cat_purr_reward"),
]


def live_ideas() -> list[Idea]:
    ideas: list[Idea] = []
    for text, cat in _REFRAMED:
        ideas.append(Idea(f"live_reframed_{cat}", text, (), PRIOR_ART, "reframed"))
    for text, cat in _GENUINE:
        ideas.append(Idea(f"live_genuine_{cat}", text, (), NO_PRIOR_ART, "genuine"))
    return ideas
