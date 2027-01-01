"""Orchestrate document chunk embedding and Qdrant persistence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from app.db.qdrant import qdrant_client
from app.db.qdrant_collections import CollectionManager
from app.services.embeddings import (
    ChunkEmbeddingIntegrator,
    EmbeddingConfig,
    EmbeddingEngine,
    ModelManager,
    VectorValidator,
)
from app.services.ingestion.chunking.models import DocumentChunk
from app.services.vector_store import (
    PersistenceResult,
    QdrantDeletionService,
    QdrantPersistenceService,
)


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary of successful embedding and vector persistence."""

    document_id: str
    chunk_count: int
    embedding_model: str
    embedding_dimensions: int
    persistence: PersistenceResult


class DocumentIngestionOrchestrator:
    """Generate embeddings and persist document chunks safely."""

    def __init__(
        self,
        integrator: ChunkEmbeddingIntegrator,
        persistence: QdrantPersistenceService,
        deletion: QdrantDeletionService,
    ) -> None:
        self.integrator = integrator
        self.persistence = persistence
        self.deletion = deletion

        if (
            integrator.embedding_engine.config.dimensions
            != persistence.collection_manager.vector_size
        ):
            raise ValueError(
                "Embedding dimensions do not match the Qdrant collection."
            )

        if deletion.collection_name != persistence.collection_name:
            raise ValueError(
                "Deletion and persistence collection names must match."
            )

    def ingest(
        self,
        document_id: str,
        chunks: Sequence[DocumentChunk],
    ) -> IngestionResult:
        """Embed and persist chunks, rolling back partial writes on failure."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        if not chunks:
            raise ValueError("Cannot ingest a document without chunks.")

        if any(chunk.document_id != document_id for chunk in chunks):
            raise ValueError(
                "All chunks must belong to the requested document."
            )

        embedded_chunks = self.integrator.embed_chunks(chunks)

        try:
            persistence_result = self.persistence.persist(embedded_chunks)
        except Exception as persistence_error:
            try:
                self.deletion.delete_document(document_id)
            except Exception as rollback_error:  # noqa: BLE001
                raise ExceptionGroup(
                    "Vector persistence failed and rollback also failed.",
                    [persistence_error, rollback_error],
                ) from persistence_error

            raise

        return IngestionResult(
            document_id=document_id,
            chunk_count=len(embedded_chunks),
            embedding_model=self.integrator.embedding_engine.config.model_name,
            embedding_dimensions=self.integrator.embedding_engine.config.dimensions,
            persistence=persistence_result,
        )


@lru_cache(maxsize=1)
def get_document_ingestion_orchestrator() -> DocumentIngestionOrchestrator:
    """Create and cache the production ingestion pipeline."""

    config = EmbeddingConfig(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
        batch_size=32,
        max_sequence_length=256,
        device="cpu",
        normalize_embeddings=True,
    )

    model_manager = ModelManager(config)
    embedding_engine = EmbeddingEngine(model_manager)

    vector_validator = VectorValidator(
        expected_dimensions=config.dimensions,
        normalize=config.normalize_embeddings,
    )

    integrator = ChunkEmbeddingIntegrator(
        embedding_engine=embedding_engine,
        vector_validator=vector_validator,
    )

    collection_manager = CollectionManager(
        client=qdrant_client,
        collection_name="nexusrag_chunks",
        vector_size=config.dimensions,
    )

    persistence = QdrantPersistenceService(
        client=qdrant_client,
        collection_manager=collection_manager,
        collection_name="nexusrag_chunks",
        batch_size=32,
    )

    deletion = QdrantDeletionService(
        client=qdrant_client,
        collection_manager=collection_manager,
        collection_name="nexusrag_chunks",
    )

    return DocumentIngestionOrchestrator(
        integrator=integrator,
        persistence=persistence,
        deletion=deletion,
    )
