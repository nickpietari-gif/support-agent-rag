"""Read Markdown knowledge-base files and split them into chunks."""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    """A piece of a knowledge-base document."""

    source: str
    heading: str
    text: str


def _split_sections(document: str) -> list[tuple[str, str]]:
    """Split a document at `##` headings into (heading, body) pairs.

    Text before the first `##` heading gets the `#` title as its heading.
    """
    preamble, *parts = re.split(r"^##[ \t]+(.*)$", document, flags=re.MULTILINE)
    title_match = re.match(r"\s*#[ \t]+(.*)", preamble)
    title = title_match.group(1).strip() if title_match else ""
    intro = preamble[title_match.end() :] if title_match else preamble
    headings = [heading.strip() for heading in parts[::2]]
    return [(title, intro), *zip(headings, parts[1::2])]


def _split_long(body: str, max_chars: int) -> list[str]:
    """Pack whole paragraphs into pieces of at most `max_chars` characters.

    A single paragraph longer than `max_chars` is kept whole.
    """
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body.strip()):
        if pieces and len(pieces[-1]) + 2 + len(paragraph) <= max_chars:
            pieces[-1] = f"{pieces[-1]}\n\n{paragraph}"
        elif paragraph:
            pieces.append(paragraph)
    return pieces


def load_chunks(kb_dir: Path, max_chars: int) -> list[Chunk]:
    """Return the chunks of all `.md` files in `kb_dir`, ordered by file name."""
    return [
        Chunk(source=path.name, heading=heading, text=text)
        for path in sorted(kb_dir.glob("*.md"))
        for heading, body in _split_sections(path.read_text(encoding="utf-8"))
        for text in _split_long(body, max_chars)
    ]
