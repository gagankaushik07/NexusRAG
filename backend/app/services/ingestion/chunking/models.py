"""Typed data models for tokenization and document chunks."""

from dataclasses import dataclass
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5


@dataclass(frozen=True, slots=True)
class TokenizedText:
    """Token IDs and their character ranges in the original text."""

    input_ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if len(self.input_ids) != len(self.offsets):
            raise ValueError(
                "Token IDs and character offsets must have equal lengths."
            )

        if any(
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or token_id < 0
            for token_id in self.input_ids
        ):
            raise ValueError("Token IDs must be non-negative integers.")

        for start, end in self.offsets:
            if start < 0 or end < start:
                raise ValueError("Invalid token character offset.")

    @property
    def token_count(self) -> int:
        return len(self.input_ids)


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A traceable chunk produced from an extracted document section.

    chunk_index is zero-based within the document.
    source_section_index preserves the parser's one-based index.
    Character offsets are relative to the original source section.
    end_char is exclusive.
    """

    chunk_id: str
    document_id: str

    chunk_index: int
    source_section_index: int
    page_number: int | None

    text: str
    token_count: int

    start_char: int
    end_char: int

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("chunk_id cannot be empty.")

        if not self.document_id.strip():
            raise ValueError("document_id cannot be empty.")

        if not self.text.strip():
            raise ValueError("Chunk text cannot be empty.")

        if self.chunk_index < 0:
            raise ValueError("chunk_index cannot be negative.")

        if self.source_section_index < 1:
            raise ValueError("source_section_index must be positive.")

        if self.page_number is not None and self.page_number < 1:
            raise ValueError("page_number must be positive or None.")

        if self.token_count < 1:
            raise ValueError("token_count must be positive.")

        if self.start_char < 0 or self.end_char <= self.start_char:
            raise ValueError("Invalid source character range.")


def build_chunk_id(
    document_id: str,
    section_index: int,
    chunk_index: int,
    start_char: int,
    end_char: int,
    text: str,
) -> str:
    """Generate a deterministic UUID from document and chunk identity."""

    content_hash = sha256(text.encode("utf-8")).hexdigest()

    identity = (
        f"{document_id}:{section_index}:{chunk_index}:"
        f"{start_char}:{end_char}:{content_hash}"
    )

    return str(uuid5(NAMESPACE_URL, f"nexusrag:chunk:{identity}"))
