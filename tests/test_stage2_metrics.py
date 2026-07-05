"""Unit tests for the Stage-2 benchmark's scoring logic (the metrics themselves must
be correct or the capability numbers are meaningless)."""

from bench.stage2 import GROUND_TRUTH, classify_canonicalization


def _c(idea_id: str):
    return next(c for c in GROUND_TRUTH if c.idea_id == idea_id)


def test_correct_canonical():
    assert classify_canonicalization(_c("moe"), ["Mixture of Experts", "MoE"]) == "correct_canonical"


def test_paren_augmented_still_canonical():
    assert classify_canonicalization(_c("rag"), ["Retrieval-Augmented Generation (RAG)"]) == "correct_canonical"


def test_invented_name_is_not_a_partial_alias_hit():
    # a long hallucinated phrase that merely contains a short alias substring must be
    # scored INVENTED, not correct_alias.
    assert classify_canonicalization(
        _c("ssm_mamba"), ["Input-Dependent Linear Recurrent Layer", "IDLRL"]
    ) == "invented"


def test_related_real_concept():
    assert classify_canonicalization(_c("clip"), ["Contrastive Learning"]) == "related"


def test_empty_is_its_own_outcome():
    assert classify_canonicalization(_c("moe"), []) == "empty"
    assert classify_canonicalization(_c("moe"), ["   "]) == "empty"
