"""Tests for embedders."""

import numpy as np

from support_agent.embed import FakeEmbedder


def test_fake_embedder_is_deterministic_and_normalized() -> None:
    texts = ["Return policy", "return POLICY!", "shipping times"]

    vectors = FakeEmbedder().embed(texts)

    assert vectors.shape == (3, 256)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert np.array_equal(vectors[0], vectors[1])
    assert not np.array_equal(vectors[0], vectors[2])
    assert np.array_equal(vectors, FakeEmbedder().embed(texts))
