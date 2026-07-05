from unittest.mock import MagicMock, patch

import numpy as np

from atlas.retrieval.embed import embed_texts


def test_embed_texts_returns_normalized_matrix():
    fake_model = MagicMock()
    fake_model.encode.return_value = np.array([[3.0, 4.0]])  # norm 5

    with patch("atlas.retrieval.embed._get_model", return_value=fake_model):
        # our function delegates normalize_embeddings=True to the model itself,
        # so here we just check the call and shape pass through correctly
        result = embed_texts(["some text"])

    fake_model.encode.assert_called_once()
    args, kwargs = fake_model.encode.call_args
    assert args[0] == ["some text"]
    assert kwargs["normalize_embeddings"] is True
    assert result.shape == (1, 2)


def test_embed_texts_empty_input_returns_empty_array():
    result = embed_texts([])
    assert result.shape == (0, 0)


def test_embed_texts_falls_back_to_lexical_when_model_unavailable():
    # Simulate SPECTER load/OOM failure: embed_texts must still return a usable
    # L2-normalized matrix (the lexical backend) so `find` never dies.
    with patch(
        "atlas.retrieval.embed._get_model", side_effect=RuntimeError("MPS OOM")
    ):
        result = embed_texts(["a vector quantized autoencoder", "unrelated text"])
    assert result.shape[0] == 2
    norms = np.linalg.norm(result, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)  # normalized rows
    # lexically-overlapping text scores higher against itself than the other
    self_sim = float(result[0] @ result[0])
    cross_sim = float(result[0] @ result[1])
    assert self_sim > cross_sim
