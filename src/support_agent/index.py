"""Build the knowledge-base vector index and search it by cosine similarity."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from support_agent.config import load_settings
from support_agent.embed import Embedder, FastEmbedder
from support_agent.kb import Chunk, load_chunks

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.json"


class IndexStoreError(Exception):
    """Raised when the index cannot be built or loaded."""


@dataclass(frozen=True)
class SearchResult:
    """A chunk and its cosine similarity to the query."""

    chunk: Chunk
    score: float


def build_index(chunks: list[Chunk], embedder: Embedder, index_dir: Path) -> None:
    """Embed the chunks and save vectors and chunks into `index_dir`."""
    if not chunks:
        raise IndexStoreError("No chunks to index: check that kb_dir contains .md files")
    vectors = embedder.embed([f"{chunk.heading}\n{chunk.text}" for chunk in chunks])
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / VECTORS_FILE, vectors)
    payload = json.dumps([asdict(chunk) for chunk in chunks], ensure_ascii=False)
    (index_dir / CHUNKS_FILE).write_text(payload, encoding="utf-8")


def _load_index(index_dir: Path) -> tuple[np.ndarray, list[Chunk]]:
    """Read the saved vectors and chunks."""
    try:
        vectors = np.load(index_dir / VECTORS_FILE)
        items = json.loads((index_dir / CHUNKS_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise IndexStoreError(
            f"Index not found in {index_dir}: run `python -m support_agent.index build`"
        ) from exc
    return vectors, [Chunk(**item) for item in items]


def search(query: str, k: int, embedder: Embedder, index_dir: Path) -> list[SearchResult]:
    """Return up to `k` chunks most similar to the query, best first."""
    vectors, chunks = _load_index(index_dir)
    # Vectors are unit length, so the dot product is the cosine similarity.
    scores = vectors @ embedder.embed([query])[0]
    best = np.argsort(-scores, kind="stable")[:k]
    return [SearchResult(chunk=chunks[i], score=float(scores[i])) for i in best]


def main() -> None:
    """Run the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m support_agent.index")
    parser.add_argument("command", choices=["build"])
    parser.parse_args()
    settings = load_settings()
    chunks = load_chunks(settings.kb_dir, settings.chunk_max_chars)
    build_index(chunks, FastEmbedder(settings.embedding_model), settings.index_dir)
    print(f"Indexed {len(chunks)} chunks into {settings.index_dir}")


if __name__ == "__main__":
    main()
