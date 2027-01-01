"""Quality and provenance validation tests."""

import re
from dataclasses import replace

from app.services.ingestion.chunking import (
    ChunkingConfig,
    IntelligentChunker,
    TokenizedText,
    validate_chunks,
)
from app.services.ingestion.parser import ExtractedSection


class WordTokenizer:
    """Deterministic offline tokenizer for quality tests."""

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


def make_fixture():
    config = ChunkingConfig(
        max_tokens=4,
        overlap_tokens=1,
        min_tokens=1,
    )
    tokenizer = WordTokenizer()

    sections = [
        ExtractedSection(
            section_index=1,
            page_number=1,
            text="one two three four five six seven eight",
        ),
        ExtractedSection(
            section_index=2,
            page_number=2,
            text="nine ten eleven twelve thirteen fourteen",
        ),
    ]

    chunker = IntelligentChunker(
        config,
        tokenizer=tokenizer,
    )

    document_id = "quality-test-document"

    chunks = chunker.chunk_document(
        document_id,
        sections,
    )

    return document_id, sections, chunks, tokenizer, config


def issue_codes(report):
    return {issue.code for issue in report.issues}


def test_valid_chunks_pass_quality_validation():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    report = validate_chunks(
        document_id,
        sections,
        chunks,
        tokenizer,
        config,
    )

    assert report.is_valid
    assert not report.issues


def test_quality_report_contains_chunk_distribution():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    report = validate_chunks(
        document_id,
        sections,
        chunks,
        tokenizer,
        config,
    )

    assert report.total_chunks == len(chunks)
    assert report.unique_chunk_ids == len(chunks)
    assert report.source_tokens == 14
    assert report.covered_tokens == 14
    assert report.overlap_tokens > 0
    assert report.maximum_tokens <= 4
    assert report.minimum_tokens >= 1
    assert report.pages_covered == (1, 2)
    assert dict(report.chunks_per_page)[1] > 0
    assert dict(report.chunks_per_page)[2] > 0


def test_quality_report_is_json_serializable():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    report = validate_chunks(
        document_id,
        sections,
        chunks,
        tokenizer,
        config,
    )

    result = report.to_dict()

    assert result["is_valid"] is True
    assert result["total_chunks"] == len(chunks)
    assert isinstance(result["chunks_per_page"], dict)
    assert result["issues"] == []


def test_duplicate_chunk_ids_are_detected():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    corrupted = list(chunks)
    corrupted[1] = replace(
        corrupted[1],
        chunk_id=corrupted[0].chunk_id,
    )

    report = validate_chunks(
        document_id,
        sections,
        corrupted,
        tokenizer,
        config,
    )

    assert "duplicate_chunk_id" in issue_codes(report)
    assert not report.is_valid


def test_token_limit_violations_are_detected():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    corrupted = list(chunks)
    corrupted[0] = replace(
        corrupted[0],
        token_count=config.max_tokens + 1,
    )

    report = validate_chunks(
        document_id,
        sections,
        corrupted,
        tokenizer,
        config,
    )

    assert "token_limit_exceeded" in issue_codes(report)
    assert "token_count_mismatch" in issue_codes(report)


def test_missing_chunks_are_detected():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    corrupted = [
        chunk
        for chunk in chunks
        if chunk.chunk_index != 1
    ]

    report = validate_chunks(
        document_id,
        sections,
        corrupted,
        tokenizer,
        config,
    )

    codes = issue_codes(report)

    assert "non_sequential_chunk_index" in codes
    assert "overlap_or_coverage_mismatch" in codes
    assert report.covered_tokens < report.source_tokens
    assert not report.is_valid


def test_missing_section_chunks_are_detected():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    corrupted = [
        chunk
        for chunk in chunks
        if chunk.source_section_index != 2
    ]

    report = validate_chunks(
        document_id,
        sections,
        corrupted,
        tokenizer,
        config,
    )

    assert "missing_section_chunks" in issue_codes(report)


def test_wrong_document_id_is_detected():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    corrupted = list(chunks)
    corrupted[0] = replace(
        corrupted[0],
        document_id="another-document",
    )

    report = validate_chunks(
        document_id,
        sections,
        corrupted,
        tokenizer,
        config,
    )

    assert "document_id_mismatch" in issue_codes(report)
    assert "chunk_id_mismatch" in issue_codes(report)


def test_wrong_page_number_is_detected():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    corrupted = list(chunks)
    corrupted[0] = replace(
        corrupted[0],
        page_number=99,
    )

    report = validate_chunks(
        document_id,
        sections,
        corrupted,
        tokenizer,
        config,
    )

    assert "page_number_mismatch" in issue_codes(report)


def test_wrong_source_text_is_detected():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    corrupted = list(chunks)
    corrupted[0] = replace(
        corrupted[0],
        text="wrong source text",
    )

    report = validate_chunks(
        document_id,
        sections,
        corrupted,
        tokenizer,
        config,
    )

    assert "source_text_mismatch" in issue_codes(report)
    assert "chunk_id_mismatch" in issue_codes(report)


def test_invalid_document_id_is_reported():
    _, sections, chunks, tokenizer, config = make_fixture()

    report = validate_chunks(
        " ",
        sections,
        chunks,
        tokenizer,
        config,
    )

    assert "invalid_document_id" in issue_codes(report)


def test_non_pdf_missing_page_metadata_is_valid():
    document_id = "text-document"

    sections = [
        ExtractedSection(
            section_index=1,
            page_number=None,
            text="one two three four five",
        )
    ]

    config = ChunkingConfig(
        max_tokens=3,
        overlap_tokens=1,
        min_tokens=1,
    )
    tokenizer = WordTokenizer()

    chunks = IntelligentChunker(
        config,
        tokenizer=tokenizer,
    ).chunk_document(document_id, sections)

    report = validate_chunks(
        document_id,
        sections,
        chunks,
        tokenizer,
        config,
    )

    assert report.is_valid
    assert report.pages_covered == ()


def test_empty_document_produces_valid_empty_report():
    document_id = "empty-document"
    sections = []
    chunks = []
    tokenizer = WordTokenizer()
    config = ChunkingConfig()

    report = validate_chunks(
        document_id,
        sections,
        chunks,
        tokenizer,
        config,
    )

    assert report.is_valid
    assert report.total_chunks == 0
    assert report.source_tokens == 0


def test_unknown_section_reference_is_detected():
    document_id, sections, chunks, tokenizer, config = make_fixture()

    corrupted = list(chunks)
    corrupted[0] = replace(
        corrupted[0],
        source_section_index=99,
    )

    report = validate_chunks(
        document_id,
        sections,
        corrupted,
        tokenizer,
        config,
    )

    assert "unknown_source_section" in issue_codes(report)
