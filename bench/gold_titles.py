"""Gold title-equivalence helpers for benchmark scoring.

Exact identifier matching is necessary but not sufficient for scholarly
benchmarks: the same paper may arrive as an arXiv id, a DOI record, an
OpenAlex work, or an S2 hash with no externalIds. These patterns are narrow:
same-work equivalents, not generic related follow-ups.
"""

from __future__ import annotations

import re

from bench.stage2 import Concept


STRICT_TITLE_PATTERNS: dict[str, tuple[str, ...]] = {
    "moe": (
        "outrageously large neural networks",
        "switch transformers",
        "gshard",
    ),
    "rag": (
        "retrieval-augmented generation for knowledge-intensive nlp tasks",
        "realm: retrieval-augmented language model pre-training",
    ),
    "diffusion_policy": ("diffusion policy",),
    "ssm_mamba": (
        "mamba: linear-time sequence modeling",
        "efficiently modeling long sequences with structured state spaces",
    ),
    "speculative_decoding": (
        "fast inference from transformers via speculative decoding",
        "accelerating large language model decoding with speculative sampling",
    ),
    "clip": ("learning transferable visual models from natural language supervision",),
    "dpo": ("direct preference optimization",),
    "lora": ("lora: low-rank adaptation",),
    "gan": ("generative adversarial nets",),
    "vae": ("auto-encoding variational bayes",),
    "vit": ("an image is worth 16x16 words",),
    "ppo": ("proximal policy optimization algorithms",),
    "gnn": (
        "semi-supervised classification with graph convolutional networks",
        "neural message passing for quantum chemistry",
    ),
    "chain_of_thought": ("chain-of-thought prompting elicits reasoning",),
    "nerf": ("nerf: representing scenes as neural radiance fields",),
    "seq2seq": ("sequence to sequence learning with neural networks",),
    "batchnorm": ("batch normalization: accelerating deep network training",),
    "word2vec": ("efficient estimation of word representations in vector space",),
    "adam": ("adam: a method for stochastic optimization",),
    "dropout": (
        "improving neural networks by preventing co-adaptation of feature detectors",
        "dropout: a simple way to prevent neural networks from overfitting",
    ),
    "transformer": ("attention is all you need",),
    "bert": ("bert: pre-training of deep bidirectional transformers",),
    "in_context_learning": ("language models are few-shot learners",),
    "t5": ("exploring the limits of transfer learning with a unified text-to-text transformer",),
    "instruction_tuning": (
        "scaling instruction-finetuned language models",
    ),
    "rlhf": ("training language models to follow instructions with human feedback",),
    "self_consistency": ("self-consistency improves chain of thought reasoning",),
    "classifier_free_guidance": ("classifier-free diffusion guidance",),
    "grouped_query_attention": ("gqa: training generalized multi-query transformer models",),
    "sliding_window_attention": ("mistral 7b",),
    "process_reward_model": ("let's verify step by step",),
    "mixture_of_depths": ("mixture-of-depths",),
    "flash_attention": ("flashattention",),
    "hyena": ("hyena hierarchy",),
    "toolformer": ("toolformer",),
    "chinchilla": ("training compute-optimal large language models",),
    "constitutional_ai": ("constitutional ai",),
}

ANY_TITLE_PATTERNS: dict[str, tuple[str, ...]] = {
    **STRICT_TITLE_PATTERNS,
    "moe": (*STRICT_TITLE_PATTERNS["moe"], "mixtral"),
    "ssm_mamba": (*STRICT_TITLE_PATTERNS["ssm_mamba"], "mamba-2"),
    "lora": (*STRICT_TITLE_PATTERNS["lora"], "qlora"),
    "vit": (*STRICT_TITLE_PATTERNS["vit"], "training data-efficient image transformers"),
    "chain_of_thought": (
        *STRICT_TITLE_PATTERNS["chain_of_thought"],
        "self-consistency improves chain of thought reasoning",
    ),
    "instruction_tuning": (
        *STRICT_TITLE_PATTERNS["instruction_tuning"],
        "finetuned language models are zero-shot learners",
    ),
}


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def title_equivalent(concept: Concept, title: str, *, strict: bool = True) -> bool:
    normalized = normalize_title(title)
    patterns = STRICT_TITLE_PATTERNS if strict else ANY_TITLE_PATTERNS
    return any(
        normalize_title(pattern) in normalized
        for pattern in patterns.get(concept.idea_id, ())
    )
