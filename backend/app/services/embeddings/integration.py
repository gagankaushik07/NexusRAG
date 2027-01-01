"""Integration between intelligent document chunks and embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.services.embeddings.engine import EmbeddingEngine
from app.services.embeddings.models import (
    EmbeddedChunk,
    EmbeddingInput,
)
from app.services.embeddings.validator import VectorValidator
from app.services.ingestion.chunking.models import DocumentChunk


@dataclass(frozen=True, slots=True)
class EmbeddedDocumentChunk:
    """Preserve original chunk metadata alongside its embedding."""

    chunk: DocumentChunk
    embedding: EmbeddedChunk

    def __post_init__(self) -> None:
        if self.chunk.chunk_id != self.embedding.chunk_id:
            raise ValueError("Chunk and embedding IDs do not match.")

        if self.chunk.document_id != self.embedding.document_id:
            raise ValueError("Chunk and embedding document IDs do not match.")


class ChunkEmbeddingIntegrator:
    """Convert validated document chunks into validated embeddings."""

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        vector_validator: VectorValidator,
    ) -> None:
        self.embedding_engine = embedding_engine
        self.vector_validator = vector_validator

        if (
            embedding_engine.config.dimensions
            != vector_validator.expected_dimensions
        ):
            raise ValueError(
                "Embedding engine and vector validator dimensions differ."
            )

    def embed_chunks(
        self,
        chunks: Sequence[DocumentChunk],
    ) -> list[EmbeddedDocumentChunk]:
        """Generate and validate embeddings while preserving chunk metadata."""

        if not chunks:
            return []

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Duplicate document chunk IDs are not allowed.")

        document_ids = {chunk.document_id for chunk in chunks}

        if len(document_ids) != 1:
            raise ValueError(
                "All chunks must belong to the same document."
            )

        inputs = [
            EmbeddingInput(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                text=chunk.text,
            )
            for chunk in chunks
        ]

        embeddings = self.embedding_engine.embed(inputs)

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Embedding engine returned an unexpected number of results."
            )

        validated_embeddings = self.vector_validator.validate_batch(
            embeddings
        )

        embedding_by_id = {
            embedding.chunk_id: embedding
            for embedding in validated_embeddings
        }

        if set(embedding_by_id) != set(chunk_ids):
            raise ValueError(
                "Embedding results do not match the original chunk IDs."
            )

        return [
            EmbeddedDocumentChunk(
                chunk=chunk,
                embedding=embedding_by_id[chunk.chunk_id],
            )
            for chunk in chunks
        ]
