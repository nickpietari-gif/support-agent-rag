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


def test_load_chunks_skips_empty_file(tmp_path: Path) -> None:
    (tmp_path / "empty.md").write_text("", encoding="utf-8")

    assert load_chunks(tmp_path, max_chars=100) == []


def test_load_chunks_file_without_headings_is_one_chunk(tmp_path: Path) -> None:
    (tmp_path / "note.md").write_text("Plain text only.\n", encoding="utf-8")

    assert load_chunks(tmp_path, max_chars=100) == [
        Chunk("note.md", "", "Plain text only.")
    ]


def test_load_chunks_splits_very_long_section_on_paragraphs(tmp_path: Path) -> None:
    paragraphs = [str(number) * 40 for number in range(10)]
    (tmp_path / "long.md").write_text(
        "## Long\n" + "\n\n".join(paragraphs), encoding="utf-8"
    )

    chunks = load_chunks(tmp_path, max_chars=100)

    assert [chunk.text for chunk in chunks] == [
        "\n\n".join(paragraphs[i : i + 2]) for i in range(0, 10, 2)
    ]
    assert {chunk.heading for chunk in chunks} == {"Long"}


def test_load_chunks_ignores_non_md_files(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("## Secret\nNot indexed.\n", encoding="utf-8")
    (tmp_path / "data.json").write_text("{}", encoding="utf-8")

    assert load_chunks(tmp_path, max_chars=100) == []
