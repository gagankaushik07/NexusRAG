"""Quality validation and diagnostics for generated document chunks."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import mean, median

from app.services.ingestion.chunking.config import ChunkingConfig
from app.services.ingestion.chunking.models import (
    DocumentChunk,
    TokenizedText,
    build_chunk_id,
)
from app.services.ingestion.chunking.tokenizer import TokenizerAdapter
from app.services.ingestion.parser import ExtractedSection


@dataclass(frozen=True, slots=True)
class ChunkValidationIssue:
    """One validation finding associated with a chunk or source section."""

    code: str
    message: str
    chunk_index: int | None = None
    section_index: int | None = None


@dataclass(frozen=True, slots=True)
class ChunkQualityReport:
    """Machine-readable summary of document chunk quality."""

    document_id: str
    total_chunks: int
    source_sections: int
    source_tokens: int
    covered_tokens: int
    overlap_tokens: int
    unique_chunk_ids: int
    minimum_tokens: int
    maximum_tokens: int
    average_tokens: float
    median_tokens: float
    pages_covered: tuple[int, ...]
    chunks_per_page: tuple[tuple[int, int], ...]
    issues: tuple[ChunkValidationIssue, ...]

    @property
    def is_valid(self) -> bool:
        """Whether all required quality checks passed."""

        return not self.issues

    def to_dict(self) -> dict:
        """Return a JSON-serializable quality report."""

        return {
            "document_id": self.document_id,
            "is_valid": self.is_valid,
            "total_chunks": self.total_chunks,
            "source_sections": self.source_sections,
            "source_tokens": self.source_tokens,
            "covered_tokens": self.covered_tokens,
            "overlap_tokens": self.overlap_tokens,
            "unique_chunk_ids": self.unique_chunk_ids,
            "minimum_tokens": self.minimum_tokens,
            "maximum_tokens": self.maximum_tokens,
            "average_tokens": self.average_tokens,
            "median_tokens": self.median_tokens,
            "pages_covered": list(self.pages_covered),
            "chunks_per_page": {
                str(page): count
                for page, count in self.chunks_per_page
            },
            "issues": [
                {
                    "code": issue.code,
                    "message": issue.message,
                    "chunk_index": issue.chunk_index,
                    "section_index": issue.section_index,
                }
                for issue in self.issues
            ],
        }


def _token_boundaries(
    tokenized: TokenizedText,
) -> tuple[dict[int, int], dict[int, int]]:
    """Map exact character starts and ends to token boundaries."""

    starts = {
        start: index
        for index, (start, _) in enumerate(tokenized.offsets)
    }

    ends = {
        end: index + 1
        for index, (_, end) in enumerate(tokenized.offsets)
    }

    return starts, ends


def _count_union(intervals: list[tuple[int, int]]) -> int:
    """Count unique covered token positions across overlapping ranges."""

    if not intervals:
        return 0

    total = 0
    cursor = -1

    for start, end in sorted(intervals):
        if end <= cursor:
            continue

        total += end - max(start, cursor)
        cursor = max(cursor, end)

    return total


def validate_chunks(
    document_id: str,
    sections: Sequence[ExtractedSection],
    chunks: Sequence[DocumentChunk],
    tokenizer: TokenizerAdapter,
    config: ChunkingConfig,
) -> ChunkQualityReport:
    """Validate chunk integrity, source coverage and provenance.

    The validator independently tokenizes each original source section.
    It does not trust token counts or source offsets supplied by chunks.

    Each source section is validated independently so that token
    overlap never crosses a PDF page or extracted-section boundary.
    """

    issues: list[ChunkValidationIssue] = []

    def add_issue(
        code: str,
        message: str,
        *,
        chunk_index: int | None = None,
        section_index: int | None = None,
    ) -> None:
        issues.append(
            ChunkValidationIssue(
                code=code,
                message=message,
                chunk_index=chunk_index,
                section_index=section_index,
            )
        )

    if not document_id.strip():
        add_issue("invalid_document_id", "Document ID cannot be empty.")

    sections_by_index: dict[int, ExtractedSection] = {}

    for section in sections:
        if section.section_index in sections_by_index:
            add_issue(
                "duplicate_source_section",
                "Source section indexes must be unique.",
                section_index=section.section_index,
            )
        else:
            sections_by_index[section.section_index] = section


    ids = [chunk.chunk_id for chunk in chunks]
    id_counts = Counter(ids)

    for duplicate_id, count in id_counts.items():
        if count > 1:
            add_issue(
                "duplicate_chunk_id",
                f"Chunk ID {duplicate_id} occurs {count} times.",
            )

    for position, chunk in enumerate(chunks):
        if chunk.chunk_index != position:
            add_issue(
                "non_sequential_chunk_index",
                f"Expected chunk index {position}, "
                f"received {chunk.chunk_index}.",
                chunk_index=chunk.chunk_index,
            )

        if chunk.document_id != document_id:
            add_issue(
                "document_id_mismatch",
                "Chunk belongs to a different document.",
                chunk_index=chunk.chunk_index,
            )

        if not chunk.text.strip():
            add_issue(
                "empty_chunk",
                "Chunk contains no meaningful text.",
                chunk_index=chunk.chunk_index,
            )

        if chunk.token_count > config.max_tokens:
            add_issue(
                "token_limit_exceeded",
                f"Chunk contains {chunk.token_count} tokens; "
                f"maximum is {config.max_tokens}.",
                chunk_index=chunk.chunk_index,
            )

        if chunk.source_section_index not in sections_by_index:
            add_issue(
                "unknown_source_section",
                "Chunk references a section that does not exist.",
                chunk_index=chunk.chunk_index,
                section_index=chunk.source_section_index,
            )

        expected_id = build_chunk_id(
            chunk.document_id,
            chunk.source_section_index,
            chunk.chunk_index,
            chunk.start_char,
            chunk.end_char,
            chunk.text,
        )

        if chunk.chunk_id != expected_id:
            add_issue(
                "chunk_id_mismatch",
                "Chunk ID does not match its source identity.",
                chunk_index=chunk.chunk_index,
            )

    groups: dict[int, list[DocumentChunk]] = {
        section_index: []
        for section_index in sections_by_index
    }

    for chunk in chunks:
        if chunk.source_section_index in groups:
            groups[chunk.source_section_index].append(chunk)

    source_tokens = 0
    covered_tokens = 0
    overlap_tokens = 0

    page_counts: Counter[int] = Counter()

    for chunk in chunks:
        if chunk.page_number is not None:
            page_counts[chunk.page_number] += 1

    for section_index, section in sections_by_index.items():
        source_text = section.text

        if not source_text.strip():
            if groups[section_index]:
                add_issue(
                    "chunks_for_empty_section",
                    "An empty source section produced chunks.",
                    section_index=section_index,
                )
            continue

        tokenized = tokenizer.encode(source_text)
        source_tokens += tokenized.token_count

        if tokenized.token_count == 0:
            add_issue(
                "source_without_tokens",
                "Non-empty source section produced no tokens.",
                section_index=section_index,
            )
            continue

        starts, ends = _token_boundaries(tokenized)

        section_chunks = sorted(
            groups[section_index],
            key=lambda chunk: chunk.chunk_index,
        )

        if not section_chunks:
            add_issue(
                "missing_section_chunks",
                "Non-empty source section has no chunks.",
                section_index=section_index,
            )
            continue

        intervals: list[
            tuple[int, int, DocumentChunk]
        ] = []

        for chunk in section_chunks:
            if chunk.page_number != section.page_number:
                add_issue(
                    "page_number_mismatch",
                    f"Expected source page {section.page_number}, "
                    f"received {chunk.page_number}.",
                    chunk_index=chunk.chunk_index,
                    section_index=section_index,
                )

            start_token = starts.get(chunk.start_char)
            end_token = ends.get(chunk.end_char)

            if start_token is None or end_token is None:
                add_issue(
                    "invalid_source_offset",
                    "Chunk character offsets do not align "
                    "with original token boundaries.",
                    chunk_index=chunk.chunk_index,
                    section_index=section_index,
                )
                continue

            if start_token >= end_token:
                add_issue(
                    "invalid_token_range",
                    "Chunk token range is empty or reversed.",
                    chunk_index=chunk.chunk_index,
                    section_index=section_index,
                )
                continue

            actual_text = source_text[
                chunk.start_char:chunk.end_char
            ]

            if actual_text != chunk.text:
                add_issue(
                    "source_text_mismatch",
                    "Chunk text differs from the original source slice.",
                    chunk_index=chunk.chunk_index,
                    section_index=section_index,
                )

            actual_count = end_token - start_token

            if chunk.token_count != actual_count:
                add_issue(
                    "token_count_mismatch",
                    f"Declared {chunk.token_count} tokens; "
                    f"source offsets contain {actual_count}.",
                    chunk_index=chunk.chunk_index,
                    section_index=section_index,
                )

            intervals.append(
                (start_token, end_token, chunk)
            )

        if not intervals:
            add_issue(
                "section_without_valid_ranges",
                "No valid source token ranges were found.",
                section_index=section_index,
            )
            continue

        intervals.sort(key=lambda item: item[2].chunk_index)

        ranges = [
            (start, end)
            for start, end, _ in intervals
        ]

        covered_tokens += _count_union(ranges)

        if intervals[0][0] != 0:
            add_issue(
                "source_prefix_missing",
                "Chunk sequence does not start at the first source token.",
                section_index=section_index,
            )

        for previous, current in pairwise(intervals):
            previous_start, previous_end, previous_chunk = previous
            current_start, _, current_chunk = current

            actual_overlap = max(
                0,
                previous_end - current_start,
            )

            overlap_tokens += actual_overlap

            expected_overlap = min(
                config.overlap_tokens,
                max(
                    0,
                    previous_end - previous_start - 1,
                ),
            )

            expected_start = previous_end - expected_overlap

            if current_start != expected_start:
                add_issue(
                    "overlap_or_coverage_mismatch",
                    f"After chunk {previous_chunk.chunk_index}, "
                    f"expected token start {expected_start}; "
                    f"received {current_start}.",
                    chunk_index=current_chunk.chunk_index,
                    section_index=section_index,
                )

        if intervals[-1][1] != tokenized.token_count:
            add_issue(
                "source_suffix_missing",
                "Chunk sequence does not reach the final source token.",
                section_index=section_index,
            )

    token_values = [
        chunk.token_count
        for chunk in chunks
    ]

    return ChunkQualityReport(
        document_id=document_id,
        total_chunks=len(chunks),
        source_sections=len(sections),
        source_tokens=source_tokens,
        covered_tokens=covered_tokens,
        overlap_tokens=overlap_tokens,
        unique_chunk_ids=len(set(ids)),
        minimum_tokens=min(token_values, default=0),
        maximum_tokens=max(token_values, default=0),
        average_tokens=round(mean(token_values), 2) if token_values else 0.0,
        median_tokens=median(token_values) if token_values else 0.0,
        pages_covered=tuple(sorted(page_counts)),
        chunks_per_page=tuple(sorted(page_counts.items())),
        issues=tuple(issues),
    )
