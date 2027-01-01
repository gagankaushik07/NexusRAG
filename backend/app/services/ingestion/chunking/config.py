"""Configuration for the NexusRAG intelligent chunking engine."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Immutable configuration for document chunking.

    min_tokens is a preferred minimum target, not a hard rejection
    threshold for short documents or final chunks.
    """

    tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    tokenizer_revision: str = "main"

    max_tokens: int = 128
    overlap_tokens: int = 20
    min_tokens: int = 40

    local_files_only: bool = False
    tokenizer_cache_dir: Path | None = None

    def __post_init__(self) -> None:
        if not self.tokenizer_name.strip():
            raise ValueError("tokenizer_name cannot be empty.")

        if not self.tokenizer_revision.strip():
            raise ValueError("tokenizer_revision cannot be empty.")

        numeric_values = {
            "max_tokens": self.max_tokens,
            "overlap_tokens": self.overlap_tokens,
            "min_tokens": self.min_tokens,
        }

        for name, value in numeric_values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

        if self.max_tokens < 1:
            raise ValueError("max_tokens must be greater than zero.")

        if self.min_tokens < 1:
            raise ValueError("min_tokens must be greater than zero.")

        if self.overlap_tokens < 0:
            raise ValueError("overlap_tokens cannot be negative.")

        if self.overlap_tokens >= self.max_tokens:
            raise ValueError(
                "overlap_tokens must be smaller than max_tokens."
            )

        if self.min_tokens > self.max_tokens:
            raise ValueError(
                "min_tokens cannot exceed max_tokens."
            )
