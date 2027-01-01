"""Typed data models for embedding generation."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class EmbeddingInput:
    """Text and source identity supplied to the embedding engine."""

    chunk_id: str
    document_id: str
    text: str

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("chunk_id cannot be empty.")

        if not self.document_id.strip():
            raise ValueError("document_id cannot be empty.")

        if not self.text.strip():
            raise ValueError("text cannot be empty.")


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """An embedding vector associated with its original document chunk."""

    chunk_id: str
    document_id: str
    vector: tuple[float, ...]
    model_name: str
    dimensions: int

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("chunk_id cannot be empty.")

        if not self.document_id.strip():
            raise ValueError("document_id cannot be empty.")

        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if isinstance(self.dimensions, bool) or not isinstance(
            self.dimensions, int
        ):
            raise TypeError("dimensions must be an integer.")

        if self.dimensions < 1:
            raise ValueError("dimensions must be positive.")

        if len(self.vector) != self.dimensions:
            raise ValueError(
                "Vector length must match the declared dimensions."
            )

        for value in self.vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Vector values must be numeric.")

            if not isfinite(value):
                raise ValueError("Vector values must be finite.")


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """A collection of embeddings generated in one batch."""

    embeddings: tuple[EmbeddedChunk, ...]
    model_name: str
    dimensions: int

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if isinstance(self.dimensions, bool) or not isinstance(
            self.dimensions, int
        ):
            raise TypeError("dimensions must be an integer.")

        if self.dimensions < 1:
            raise ValueError("dimensions must be positive.")

        chunk_ids = [item.chunk_id for item in self.embeddings]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Embedding batch contains duplicate chunk IDs.")

        for embedding in self.embeddings:
            if embedding.model_name != self.model_name:
                raise ValueError("Embedding model names do not match.")

            if embedding.dimensions != self.dimensions:
                raise ValueError("Embedding dimensions do not match.")
