"""Tests for the vector index."""

from pathlib import Path

from support_agent.embed import FakeEmbedder
from support_agent.index import build_index, search
from support_agent.kb import Chunk


def test_build_then_search_returns_best_chunk_with_score(tmp_path: Path) -> None:
    chunks = [
        Chunk(source="shipping.md", heading="Delivery", text="Parcels arrive in five days."),
        Chunk(source="returns.md", heading="Refunds", text="Refunds take two weeks."),
    ]
    embedder = FakeEmbedder()
    build_index(chunks, embedder, tmp_path / "index")

    results = search("refunds take how long", 1, embedder, tmp_path / "index")

    assert [result.chunk for result in results] == [chunks[1]]
    assert 0 < results[0].score <= 1
