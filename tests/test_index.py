"""Tests for the vector index."""

from pathlib import Path

import pytest

from support_agent.embed import FakeEmbedder
from support_agent.index import IndexStoreError, build_index, search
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


def test_search_ranks_chunks_from_most_to_least_similar(tmp_path: Path) -> None:
    worst = Chunk(source="c.md", heading="Gifts", text="Wrapping paper and ribbons.")
    best = Chunk(source="a.md", heading="Cables", text="USB charger cable warranty.")
    middle = Chunk(source="b.md", heading="Chargers", text="USB charger colours.")
    embedder = FakeEmbedder()
    build_index([worst, best, middle], embedder, tmp_path)

    results = search("usb charger cable warranty", 3, embedder, tmp_path)

    assert [result.chunk for result in results] == [best, middle, worst]
    assert results[0].score > results[1].score > results[2].score


def test_search_with_k_above_chunk_count_returns_all_chunks(tmp_path: Path) -> None:
    chunks = [
        Chunk(source="a.md", heading="One", text="First."),
        Chunk(source="b.md", heading="Two", text="Second."),
    ]
    embedder = FakeEmbedder()
    build_index(chunks, embedder, tmp_path)

    results = search("first", 10, embedder, tmp_path)

    assert len(results) == len(chunks)
    assert {result.chunk for result in results} == set(chunks)


def test_search_before_build_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(IndexStoreError, match="support_agent.index build"):
        search("refunds", 1, FakeEmbedder(), tmp_path / "missing")


def test_rebuild_overwrites_old_index(tmp_path: Path) -> None:
    old = [
        Chunk(source="old.md", heading="Old", text="Old delivery terms."),
        Chunk(source="old.md", heading="Older", text="Older delivery terms."),
    ]
    new = Chunk(source="new.md", heading="New", text="New delivery terms.")
    embedder = FakeEmbedder()
    build_index(old, embedder, tmp_path)

    build_index([new], embedder, tmp_path)

    results = search("delivery terms", 10, embedder, tmp_path)
    assert [result.chunk for result in results] == [new]
