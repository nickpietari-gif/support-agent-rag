"""Tests for knowledge-base loading and chunking."""

from pathlib import Path

from support_agent.kb import Chunk, load_chunks


def test_load_chunks_splits_by_headings_and_paragraphs(tmp_path: Path) -> None:
    (tmp_path / "shipping.md").write_text(
        "# Shipping\n\n## Where\nWe ship to the EU.\n\n## Cost\nFree over $50.\n\nElse $4.90.\n",
        encoding="utf-8",
    )

    chunks = load_chunks(tmp_path, max_chars=20)

    assert chunks == [
        Chunk("shipping.md", "Where", "We ship to the EU."),
        Chunk("shipping.md", "Cost", "Free over $50."),
        Chunk("shipping.md", "Cost", "Else $4.90."),
    ]
