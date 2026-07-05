from atlas.retrieval import taxonomy


def test_nearest_exact_and_acronym():
    assert taxonomy.nearest("mixture of experts") == "mixture of experts"
    assert taxonomy.nearest("MoE") == "mixture of experts"
    assert taxonomy.nearest("Mixture-of-Experts") == "mixture of experts"


def test_nearest_rejects_fully_invented_name():
    # the canonicalization failure mode the benchmark caught: an invented name that
    # shares no meaningful vocabulary with any real concept must NOT ground.
    assert taxonomy.nearest("Input-Dependent Linear Recurrent Layer") is None
    assert taxonomy.is_known("Input-Dependent Linear Recurrent Layer") is False


def test_related_real_concept_is_known():
    # a real-but-wrong concept (for a CLIP proposal) is KNOWN, so scoring can tell it
    # apart from a hallucination.
    assert taxonomy.is_known("contrastive learning") is True


def test_ground_maps_variants_and_dedups():
    grounded = taxonomy.ground(["MoE", "mixture-of-experts", "RAG"])
    assert grounded == ["mixture of experts", "retrieval-augmented generation"]
