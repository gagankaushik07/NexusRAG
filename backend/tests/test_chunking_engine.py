"""Tests for sentence-aware and token-limited chunk generation."""

import re

import pytest

from app.services.ingestion.chunking import (
    ChunkingConfig,
    ChunkingError,
    IntelligentChunker,
    TokenizedText,
    find_text_boundaries,
)
from app.services.ingestion.parser import ExtractedSection


class WordTokenizer:
    """Offline test tokenizer with exact whitespace-delimited offsets."""

    def encode(self, text: str) -> TokenizedText:
        matches = list(re.finditer(r"\S+", text))

        return TokenizedText(
            input_ids=tuple(range(1, len(matches) + 1)),
            offsets=tuple(
                (match.start(), match.end())
                for match in matches
            ),
        )

    def count_tokens(self, text: str) -> int:
        return self.encode(text).token_count


def make_chunker(
    *,
    max_tokens: int = 4,
    overlap_tokens: int = 0,
    min_tokens: int = 1,
) -> IntelligentChunker:
    config = ChunkingConfig(
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        min_tokens=min_tokens,
    )

    return IntelligentChunker(
        config,
        tokenizer=WordTokenizer(),
    )


def make_section(
    text: str,
    *,
    section_index: int = 1,
    page_number: int | None = 1,
) -> ExtractedSection:
    return ExtractedSection(
        section_index=section_index,
        page_number=page_number,
        text=text,
    )


def test_short_section_produces_one_chunk():
    chunker = make_chunker(max_tokens=10)

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section("Alpha beta gamma.")],
    )

    assert len(chunks) == 1
    assert chunks[0].text == "Alpha beta gamma."
    assert chunks[0].token_count == 3


def test_sentence_boundaries_are_preferred():
    text = "Alpha beta. Gamma delta. Epsilon zeta."
    chunker = make_chunker(max_tokens=4)

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section(text)],
    )

    assert len(chunks) == 2
    assert chunks[0].text == "Alpha beta. Gamma delta."
    assert chunks[1].text == "Epsilon zeta."


def test_paragraph_boundaries_are_preferred():
    text = "Alpha beta.\n\nGamma delta.\n\nEpsilon zeta."
    chunker = make_chunker(max_tokens=4)

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section(text)],
    )

    assert len(chunks) == 2
    assert chunks[0].text == "Alpha beta.\n\nGamma delta."


def test_long_sentence_falls_back_to_token_limit():
    text = "one two three four five six seven eight nine ten"
    chunker = make_chunker(
        max_tokens=4,
        overlap_tokens=0,
    )

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section(text)],
    )

    assert [chunk.token_count for chunk in chunks] == [4, 4, 2]
    assert all(chunk.token_count <= 4 for chunk in chunks)


def test_overlap_preserves_neighboring_context():
    text = "one two three four five six seven eight"
    chunker = make_chunker(
        max_tokens=4,
        overlap_tokens=1,
    )

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section(text)],
    )

    assert len(chunks) == 3
    assert chunks[0].text.endswith("four")
    assert chunks[1].text.startswith("four")
    assert chunks[1].text.endswith("seven")
    assert chunks[2].text.startswith("seven")


def test_zero_overlap_has_no_repeated_tokens():
    chunker = make_chunker(
        max_tokens=3,
        overlap_tokens=0,
    )

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section("one two three four five six")],
    )

    assert chunks[0].text == "one two three"
    assert chunks[1].text == "four five six"


def test_pdf_page_and_section_metadata_are_preserved():
    chunker = make_chunker(max_tokens=3)

    sections = [
        make_section(
            "one two three four",
            section_index=1,
            page_number=4,
        ),
        make_section(
            "five six seven eight",
            section_index=2,
            page_number=5,
        ),
    ]

    chunks = chunker.chunk_document("doc-1", sections)

    assert all(chunk.document_id == "doc-1" for chunk in chunks)
    assert all(chunk.chunk_index == i for i, chunk in enumerate(chunks))

    first_page_chunks = [
        chunk for chunk in chunks
        if chunk.source_section_index == 1
    ]

    second_page_chunks = [
        chunk for chunk in chunks
        if chunk.source_section_index == 2
    ]

    assert first_page_chunks
    assert second_page_chunks
    assert all(chunk.page_number == 4 for chunk in first_page_chunks)
    assert all(chunk.page_number == 5 for chunk in second_page_chunks)


def test_non_pdf_documents_preserve_missing_page_number():
    chunker = make_chunker(max_tokens=3)

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section("one two three four", page_number=None)],
    )

    assert chunks
    assert all(chunk.page_number is None for chunk in chunks)


def test_empty_sections_are_skipped():
    chunker = make_chunker()

    chunks = chunker.chunk_document(
        "doc-1",
        [
            make_section("  \n  "),
            make_section("one two"),
        ],
    )

    assert len(chunks) == 1
    assert chunks[0].text == "one two"


def test_character_offsets_reference_original_text():
    text = "one two three four five six"
    chunker = make_chunker(max_tokens=3)

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section(text)],
    )

    for chunk in chunks:
        assert (
            text[chunk.start_char:chunk.end_char]
            == chunk.text
        )


def test_chunk_ids_are_deterministic():
    text = "one two three four five"
    section = make_section(text)
    chunker = make_chunker(max_tokens=3)

    first = chunker.chunk_document("doc-1", [section])
    second = chunker.chunk_document("doc-1", [section])

    assert [c.chunk_id for c in first] == [
        c.chunk_id for c in second
    ]


def test_different_documents_have_different_chunk_ids():
    section = make_section("one two three")
    chunker = make_chunker()

    first = chunker.chunk_document("doc-1", [section])
    second = chunker.chunk_document("doc-2", [section])

    assert first[0].chunk_id != second[0].chunk_id


def test_all_chunks_respect_hard_token_limit():
    text = " ".join(f"token{i}" for i in range(100))

    chunker = make_chunker(
        max_tokens=12,
        overlap_tokens=3,
        min_tokens=4,
    )

    chunks = chunker.chunk_document(
        "doc-1",
        [make_section(text)],
    )

    assert chunks
    assert all(chunk.token_count <= 12 for chunk in chunks)


def test_empty_document_id_is_rejected():
    chunker = make_chunker()

    with pytest.raises(ValueError, match="document_id"):
        chunker.chunk_document(
            " ",
            [make_section("one two")],
        )


def test_invalid_token_offsets_are_rejected():
    class InvalidTokenizer:
        def encode(self, text):
            return TokenizedText(
                input_ids=(1,),
                offsets=((0, len(text) + 10),),
            )

        def count_tokens(self, text):
            return 1

    chunker = IntelligentChunker(
        ChunkingConfig(max_tokens=4, overlap_tokens=1, min_tokens=1),
        tokenizer=InvalidTokenizer(),
    )

    with pytest.raises(ChunkingError, match="Invalid tokenizer offset"):
        chunker.chunk_document(
            "doc-1",
            [make_section("one two")],
        )


def test_abbreviations_do_not_create_unnecessary_sentence_splits():
    text = "Dr. Smith reviewed the paper. It discusses retrieval."

    boundaries = find_text_boundaries(text)

    dr_position = text.index("Dr.") + len("Dr.")

    assert all(
        boundary.char_offset != dr_position
        for boundary in boundaries
    )

    assert any(
        boundary.kind == "sentence"
        for boundary in boundaries
    )


def test_document_chunk_metadata_is_globally_indexed():
    sections = [
        make_section("one two three", section_index=1),
        make_section("four five six", section_index=2),
    ]

    chunks = make_chunker(max_tokens=2).chunk_document(
        "doc-1",
        sections,
    )

    assert [chunk.chunk_index for chunk in chunks] == list(
        range(len(chunks))
    )
