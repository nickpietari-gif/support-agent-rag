"""Turn texts into normalized embedding vectors."""

import hashlib
import re
from typing import Protocol

import numpy as np
from fastembed import TextEmbedding


class Embedder(Protocol):
    """Anything that can embed a list of texts."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length vector per text, as rows of a 2D array."""
        ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length; all-zero rows stay zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class FastEmbedder:
    """Local CPU embeddings with fastembed."""

    def __init__(self, model_name: str) -> None:
        """Load the model; fastembed downloads it on first use."""
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts with the model."""
        return _normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))


class FakeEmbedder:
    """Deterministic bag-of-words embeddings for tests."""

    def __init__(self, dim: int = 256) -> None:
        """Set the vector size."""
        self._dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        """Count words into hash buckets, then normalize."""
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                digest = hashlib.sha256(word.encode("utf-8")).digest()
                vectors[row, int.from_bytes(digest[:8], "big") % self._dim] += 1
        return _normalize(vectors)
