"""Gold set for claim extraction + grounding (bench/claims_bench.py).

FIRST TRANCHE, not the full 30-50: 12 hand-verified excerpts (36 gold claims),
including 2 constructed contradiction pairs (excerpts that make opposing claims
about the same technique — exercises whether extraction keeps the claims
distinct rather than collapsing them, ahead of the Stage-2 support/contradict
module that will consume this same gold set later). Expanding to 30-50 is the
next increment once this tranche's numbers are in; padding now with
lower-quality auto-generated excerpts would make the benchmark less trustworthy,
not more.

Each GoldClaim's `span_idx` is the 0-based index into the sentence-order list
`ingest.spanner.spanify(excerpt.text, ..., doc_type="proposal")` produces for
that excerpt — i.e. which sentence the claim should ground to. This is
DELIBERATELY the coarser of two possible gold-set designs: it does not yet
carry lineage-chain fields (extends/originates-from/implements) because those
describe relationships BETWEEN retrieved papers post-retrieval (Stage 3,
"Evidence Lineage"), not within-proposal claim grounding (this module). Adding
lineage fields here would conflate two different gold sets built for two
different pipeline stages — noted so the Stage-3 gold set isn't retrofitted
onto this one later, but built fresh with its own chain schema.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GoldClaim:
    text: str
    span_idx: int  # sentence index within the excerpt this claim grounds to


@dataclass(frozen=True, slots=True)
class GoldExample:
    excerpt_id: str
    text: str
    claims: tuple[GoldClaim, ...]
    contradicts: str | None = None  # excerpt_id of the excerpt this one is a constructed foil for


GOLD: list[GoldExample] = [
    GoldExample(
        "moe_routing",
        "We propose a transformer variant in which a lightweight learned router "
        "dispatches each token to a small subset of many parallel feed-forward "
        "sub-networks. Total parameters grow while per-token compute stays fixed. "
        "We evaluate on WikiText-103 and the Pile, holding wall-clock training time "
        "constant across baselines.",
        (
            GoldClaim("A lightweight learned router dispatches each token to a small subset of feed-forward sub-networks", 0),
            GoldClaim("Total parameters grow while per-token compute stays fixed", 1),
            GoldClaim("Evaluation is on WikiText-103 and the Pile", 2),
            GoldClaim("Wall-clock training time is held constant across baselines", 2),
        ),
    ),
    GoldExample(
        "diffusion_policy",
        "We learn a robot control policy by training a conditional denoising "
        "diffusion model that iteratively refines a noisy action sequence into an "
        "executable trajectory. The policy conditions on RGB observations only, "
        "with no proprioceptive state. We report success rate on six manipulation tasks.",
        (
            GoldClaim("A conditional denoising diffusion model iteratively refines a noisy action sequence into an executable trajectory", 0),
            GoldClaim("The policy conditions on RGB observations only, with no proprioceptive state", 1),
            GoldClaim("Success rate is reported on six manipulation tasks", 2),
        ),
    ),
    GoldExample(
        "speculative_decoding",
        "A small fast draft model proposes several future tokens which the large "
        "target model then verifies in parallel. The longest correct prefix is "
        "accepted, and rejected tokens are resampled from a corrected distribution. "
        "This speeds up generation without changing the output distribution.",
        (
            GoldClaim("A small fast draft model proposes several future tokens which the large target model verifies in parallel", 0),
            GoldClaim("The longest correct prefix is accepted", 1),
            GoldClaim("Rejected tokens are resampled from a corrected distribution", 1),
            GoldClaim("This speeds up generation without changing the output distribution", 2),
        ),
    ),
    GoldExample(
        "rag_grounding",
        "We augment a language model by retrieving relevant documents from an "
        "external corpus at inference time. Generation is conditioned on the "
        "retrieved passages via cross-attention. The retriever is trained jointly "
        "with the generator end-to-end.",
        (
            GoldClaim("Relevant documents are retrieved from an external corpus at inference time", 0),
            GoldClaim("Generation is conditioned on the retrieved passages via cross-attention", 1),
            GoldClaim("The retriever is trained jointly with the generator end-to-end", 2),
        ),
    ),
    GoldExample(
        "lora_adaptation",
        "We freeze the pretrained weight matrices and inject trainable low-rank "
        "decomposition matrices into each attention layer. Only the low-rank "
        "matrices are updated during fine-tuning. This reduces trainable "
        "parameters by three orders of magnitude with no added inference latency.",
        (
            GoldClaim("Pretrained weight matrices are frozen and trainable low-rank decomposition matrices are injected into each attention layer", 0),
            GoldClaim("Only the low-rank matrices are updated during fine-tuning", 1),
            GoldClaim("Trainable parameters are reduced by three orders of magnitude", 2),
            GoldClaim("There is no added inference latency", 2),
        ),
    ),
    GoldExample(
        "dpo_alignment",
        "We optimize a language model directly on human preference pairs, without "
        "fitting an explicit reward model. The objective is a closed-form "
        "transformation of the RLHF objective under a Bradley-Terry preference model. "
        "This removes the need for reinforcement learning entirely.",
        (
            GoldClaim("A language model is optimized directly on human preference pairs without fitting an explicit reward model", 0),
            GoldClaim("The objective is a closed-form transformation of the RLHF objective under a Bradley-Terry preference model", 1),
            GoldClaim("This removes the need for reinforcement learning entirely", 2),
        ),
    ),
    # --- constructed contradiction pair 1: batchnorm helpfulness ---
    GoldExample(
        "batchnorm_helps",
        "Normalizing layer activations using batch statistics stabilizes training "
        "and allows substantially higher learning rates. We show this holds across "
        "convolutional and fully-connected architectures alike.",
        (
            GoldClaim("Normalizing layer activations using batch statistics stabilizes training", 0),
            GoldClaim("Batch normalization allows substantially higher learning rates", 0),
            GoldClaim("This holds across convolutional and fully-connected architectures", 1),
        ),
    ),
    GoldExample(
        "batchnorm_hurts_small_batch",
        "We find that normalizing activations using batch statistics degrades "
        "accuracy when the per-device batch size is small, because the batch "
        "statistics become a noisy estimate of the true population statistics.",
        (
            GoldClaim("Normalizing activations using batch statistics degrades accuracy when the per-device batch size is small", 0),
            GoldClaim("This is because batch statistics become a noisy estimate of the true population statistics", 0),
        ),
        contradicts="batchnorm_helps",
    ),
    # --- constructed contradiction pair 2: dense vs sparse retrieval scaling ---
    GoldExample(
        "dense_retrieval_scales",
        "We show that dense passage retrieval improves monotonically as the "
        "retrieval corpus grows from one million to one billion passages, with no "
        "sign of saturation.",
        (
            GoldClaim("Dense passage retrieval improves monotonically as the retrieval corpus grows from one million to one billion passages", 0),
            GoldClaim("There is no sign of saturation as corpus size increases", 0),
        ),
    ),
    GoldExample(
        "dense_retrieval_saturates",
        "We find that dense retrieval accuracy saturates once the corpus exceeds "
        "roughly ten million passages, and further scaling of the corpus yields no "
        "measurable improvement.",
        (
            GoldClaim("Dense retrieval accuracy saturates once the corpus exceeds roughly ten million passages", 0),
            GoldClaim("Further scaling of the corpus yields no measurable improvement", 1),
        ),
        contradicts="dense_retrieval_scales",
    ),
    GoldExample(
        "flash_attention",
        "We restructure the attention computation to minimize reads and writes "
        "to high-bandwidth memory, computing the output in tiles that fit in fast "
        "on-chip SRAM. No approximation is made to the attention output itself.",
        (
            GoldClaim("The attention computation is restructured to minimize reads and writes to high-bandwidth memory", 0),
            GoldClaim("The output is computed in tiles that fit in fast on-chip SRAM", 0),
            GoldClaim("No approximation is made to the attention output itself", 1),
        ),
    ),
    GoldExample(
        "constitutional_ai",
        "A model critiques and revises its own responses against a written set of "
        "principles, generating a self-improved training set with no additional "
        "human labels. A preference model is then trained on AI-generated "
        "comparisons rather than human ones.",
        (
            GoldClaim("A model critiques and revises its own responses against a written set of principles", 0),
            GoldClaim("This generates a self-improved training set with no additional human labels", 0),
            GoldClaim("A preference model is trained on AI-generated comparisons rather than human ones", 1),
        ),
    ),
]
