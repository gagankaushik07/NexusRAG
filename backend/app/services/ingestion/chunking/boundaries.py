"""Paragraph and sentence boundary detection for document chunking."""

import re
from dataclasses import dataclass
from typing import Literal

BoundaryKind = Literal["paragraph", "sentence"]

_PARAGRAPH_SEPARATOR = re.compile(r"\n[ \t]*\n+")

_SENTENCE_SEPARATOR = re.compile(
    r"""([.!?]["'”’)\]]*)[ \t\n]+(?=[A-Z0-9“"'(\[])"""
)

_ABBREVIATIONS = {
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "fig.",
    "eq.",
    "no.",
    "inc.",
    "approx.",
    "u.s.",
    "u.k.",
    "a.m.",
    "p.m.",
}


@dataclass(frozen=True, slots=True)
class TextBoundary:
    """A preferred splitting position in the original text."""

    char_offset: int
    kind: BoundaryKind


def _is_abbreviation(text: str, end: int) -> bool:
    """Avoid splitting common abbreviations such as Dr. and e.g."""

    prefix = text[:end]
    match = re.search(
        r"([A-Za-z]+(?:\.[A-Za-z]+)*\.)$",
        prefix,
    )

    return bool(match and match.group(1).lower() in _ABBREVIATIONS)


def find_text_boundaries(text: str) -> tuple[TextBoundary, ...]:
    """Find preferred paragraph and sentence endings.

    Positions are character offsets in the original string.
    Paragraph boundaries take precedence over sentence boundaries
    when both occur at the same position.
    """

    if not text:
        return ()

    candidates: dict[int, BoundaryKind] = {}

    def add_boundary(position: int, kind: BoundaryKind) -> None:
        if not 0 < position <= len(text):
            return

        current = candidates.get(position)

        if current != "paragraph" and (
            kind == "paragraph" or current is None
        ):
            candidates[position] = kind

    # Detect paragraph separators such as blank lines.
    for match in _PARAGRAPH_SEPARATOR.finditer(text):
        position = match.start()

        while position > 0 and text[position - 1] in " \t\r":
            position -= 1

        add_boundary(position, "paragraph")

    # Detect sentence endings followed by another sentence.
    for match in _SENTENCE_SEPARATOR.finditer(text):
        position = match.start(1) + len(match.group(1))

        if not _is_abbreviation(text, position):
            add_boundary(position, "sentence")

    # The end of the source section is always a valid boundary.
    final_position = len(text.rstrip())

    if final_position > 0:
        add_boundary(final_position, "paragraph")

    return tuple(
        TextBoundary(char_offset=position, kind=kind)
        for position, kind in sorted(candidates.items())
    )
