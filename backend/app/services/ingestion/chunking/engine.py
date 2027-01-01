"""Structure-aware, token-limited document chunking engine."""

from bisect import bisect_right
from collections.abc import Sequence

from app.services.ingestion.chunking.boundaries import (
    find_text_boundaries,
)
from app.services.ingestion.chunking.config import ChunkingConfig
from app.services.ingestion.chunking.models import (
    DocumentChunk,
    TokenizedText,
    build_chunk_id,
)
from app.services.ingestion.chunking.tokenizer import (
    HuggingFaceTokenizer,
    TokenizerAdapter,
)
from app.services.ingestion.parser import ExtractedSection


class ChunkingError(RuntimeError):
    """Raised when a document cannot be safely chunked."""


class IntelligentChunker:
    """Create deterministic chunks while preserving document provenance.

    Each extracted section is chunked independently. This prevents
    PDF page metadata from being incorrectly merged across pages.
    """

    def __init__(
        self,
        config: ChunkingConfig | None = None,
        *,
        tokenizer: TokenizerAdapter | None = None,
    ) -> None:
        self.config = config or ChunkingConfig()
        self.tokenizer = tokenizer or HuggingFaceTokenizer(self.config)

    @staticmethod
    def _validate_offsets(
        text: str,
        tokenized: TokenizedText,
    ) -> None:
        """Ensure token offsets safely reference the original text."""

        previous_start = -1
        previous_end = -1

        for start, end in tokenized.offsets:
            if not 0 <= start < end <= len(text):
                raise ChunkingError(
                    f"Invalid tokenizer offset ({start}, {end}) "
                    f"for text length {len(text)}."
                )

            if start < previous_start or end < previous_end:
                raise ChunkingError(
                    "Tokenizer returned non-monotonic character offsets."
                )

            previous_start = start
            previous_end = end

    def _map_boundaries_to_tokens(
        self,
        text: str,
        tokenized: TokenizedText,
    ) -> dict[int, set[str]]:
        """Map character boundaries to exclusive token-end indices."""

        token_ends = [end for _, end in tokenized.offsets]
        mapped: dict[int, set[str]] = {}

        for boundary in find_text_boundaries(text):
            token_index = bisect_right(
                token_ends,
                boundary.char_offset,
            )

            if 0 < token_index <= tokenized.token_count:
                mapped.setdefault(token_index, set()).add(
                    boundary.kind
                )

        return mapped

    def _choose_end(
        self,
        start: int,
        hard_end: int,
        boundaries: dict[int, set[str]],
    ) -> int:
        """Choose a preferred boundary without exceeding max_tokens."""

        minimum_end = min(
            hard_end,
            start + self.config.min_tokens,
        )

        paragraph_ends = sorted(
            index
            for index, kinds in boundaries.items()
            if "paragraph" in kinds
            and minimum_end <= index <= hard_end
        )

        sentence_ends = sorted(
            index
            for index, kinds in boundaries.items()
            if "sentence" in kinds
            and minimum_end <= index <= hard_end
        )

        # Prefer a paragraph break when it is sufficiently close
        # to the hard token limit.
        paragraph_window = max(
            4,
            self.config.max_tokens // 8,
        )

        if paragraph_ends:
            latest_paragraph = paragraph_ends[-1]

            if hard_end - latest_paragraph <= paragraph_window:
                return latest_paragraph

        # Otherwise, use the latest available sentence ending.
        if sentence_ends:
            return sentence_ends[-1]

        # A more distant paragraph break is still better than
        # splitting a paragraph unnecessarily.
        if paragraph_ends:
            return paragraph_ends[-1]

        # No suitable structural boundary: enforce the hard limit.
        return hard_end

    def chunk_document(
        self,
        document_id: str,
        sections: Sequence[ExtractedSection],
    ) -> list[DocumentChunk]:
        """Chunk all extracted document sections in source order."""

        if not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        chunks: list[DocumentChunk] = []

        for section in sections:
            text = section.text

            if not text.strip():
                continue

            tokenized = self.tokenizer.encode(text)

            if tokenized.token_count == 0:
                continue

            self._validate_offsets(text, tokenized)

            boundaries = self._map_boundaries_to_tokens(
                text,
                tokenized,
            )

            start = 0

            while start < tokenized.token_count:
                hard_end = min(
                    start + self.config.max_tokens,
                    tokenized.token_count,
                )

                end = self._choose_end(
                    start,
                    hard_end,
                    boundaries,
                )

                if not start < end <= hard_end:
                    raise ChunkingError(
                        f"Invalid chunk token range: {start}:{end}"
                    )

                start_char = tokenized.offsets[start][0]
                end_char = tokenized.offsets[end - 1][1]

                chunk_text = text[start_char:end_char]

                if not chunk_text.strip():
                    raise ChunkingError(
                        "Chunk generation produced empty text."
                    )

                chunk_index = len(chunks)

                chunks.append(
                    DocumentChunk(
                        chunk_id=build_chunk_id(
                            document_id=document_id,
                            section_index=section.section_index,
                            chunk_index=chunk_index,
                            start_char=start_char,
                            end_char=end_char,
                            text=chunk_text,
                        ),
                        document_id=document_id,
                        chunk_index=chunk_index,
                        source_section_index=section.section_index,
                        page_number=section.page_number,
                        text=chunk_text,
                        token_count=end - start,
                        start_char=start_char,
                        end_char=end_char,
                    )
                )

                if end == tokenized.token_count:
                    break

                actual_overlap = min(
                    self.config.overlap_tokens,
                    max(0, end - start - 1),
                )

                next_start = end - actual_overlap

                if next_start <= start:
                    raise ChunkingError(
                        "Chunking did not advance. Check overlap settings."
                    )

                start = next_start

        return chunks
