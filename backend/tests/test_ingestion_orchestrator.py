"""Unit tests for safe document ingestion orchestration."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.services.ingestion.chunking.models import DocumentChunk
from app.services.ingestion.orchestrator import (
    DocumentIngestionOrchestrator,
)
from app.services.vector_store.persistence import PersistenceResult


@pytest.fixture
def chunk():
    return DocumentChunk(
        chunk_id="chunk-001",
        document_id="doc-001",
        chunk_index=0,
        source_section_index=1,
        page_number=1,
        text="This is a test document chunk.",
        token_count=7,
        start_char=0,
        end_char=31,
    )


@pytest.fixture
def services():
    config = SimpleNamespace(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
    )

    engine = SimpleNamespace(config=config)

    integrator = Mock()
    integrator.embedding_engine = engine
    integrator.embed_chunks.return_value = ["embedded-chunk"]

    collection_manager = SimpleNamespace(vector_size=384)

    persistence = Mock()
    persistence.collection_manager = collection_manager
    persistence.collection_name = "test_collection"
    persistence.persist.return_value = PersistenceResult(
        collection_name="test_collection",
        submitted_count=1,
        batch_count=1,
        point_ids=("point-001",),
        elapsed_seconds=0.01,
    )

    deletion = Mock()
    deletion.collection_name = "test_collection"

    orchestrator = DocumentIngestionOrchestrator(
        integrator=integrator,
        persistence=persistence,
        deletion=deletion,
    )

    return orchestrator, integrator, persistence, deletion


def test_successful_ingestion(chunk, services):
    orchestrator, integrator, persistence, deletion = services

    result = orchestrator.ingest("doc-001", [chunk])

    assert result.document_id == "doc-001"
    assert result.chunk_count == 1
    assert result.embedding_model == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert result.embedding_dimensions == 384
    assert result.persistence.submitted_count == 1

    integrator.embed_chunks.assert_called_once_with([chunk])
    persistence.persist.assert_called_once_with(["embedded-chunk"])
    deletion.delete_document.assert_not_called()


def test_empty_document_id_is_rejected(chunk, services):
    orchestrator, integrator, persistence, deletion = services

    with pytest.raises(ValueError, match="document_id"):
        orchestrator.ingest("   ", [chunk])

    integrator.embed_chunks.assert_not_called()
    persistence.persist.assert_not_called()
    deletion.delete_document.assert_not_called()


@pytest.mark.parametrize("document_id", ["", "   ", None])
def test_invalid_document_id_is_rejected(
    document_id, chunk, services
):
    orchestrator, integrator, persistence, deletion = services

    with pytest.raises(ValueError, match="document_id"):
        orchestrator.ingest(document_id, [chunk])

    integrator.embed_chunks.assert_not_called()
    persistence.persist.assert_not_called()
    deletion.delete_document.assert_not_called()


def test_empty_chunks_are_rejected(services):
    orchestrator, integrator, persistence, deletion = services

    with pytest.raises(ValueError, match="without chunks"):
        orchestrator.ingest("doc-001", [])

    integrator.embed_chunks.assert_not_called()
    persistence.persist.assert_not_called()
    deletion.delete_document.assert_not_called()


def test_chunks_from_another_document_are_rejected(
    chunk, services
):
    orchestrator, integrator, persistence, deletion = services

    with pytest.raises(ValueError, match="belong"):
        orchestrator.ingest("doc-002", [chunk])

    integrator.embed_chunks.assert_not_called()
    persistence.persist.assert_not_called()
    deletion.delete_document.assert_not_called()


def test_persistence_failure_triggers_document_rollback(
    chunk, services
):
    orchestrator, integrator, persistence, deletion = services

    persistence.persist.side_effect = RuntimeError(
        "Simulated Qdrant batch failure"
    )

    with pytest.raises(
        RuntimeError, match="Simulated Qdrant batch failure"
    ):
        orchestrator.ingest("doc-001", [chunk])

    integrator.embed_chunks.assert_called_once_with([chunk])
    persistence.persist.assert_called_once_with(["embedded-chunk"])
    deletion.delete_document.assert_called_once_with("doc-001")


def test_rollback_failure_preserves_both_errors(
    chunk, services
):
    orchestrator, _integrator, persistence, deletion = services

    persistence.persist.side_effect = RuntimeError(
        "Persistence failed"
    )
    deletion.delete_document.side_effect = RuntimeError(
        "Rollback failed"
    )

    with pytest.raises(ExceptionGroup) as exc_info:
        orchestrator.ingest("doc-001", [chunk])

    errors = exc_info.value.exceptions

    assert len(errors) == 2
    assert str(errors[0]) == "Persistence failed"
    assert str(errors[1]) == "Rollback failed"

    deletion.delete_document.assert_called_once_with("doc-001")


def test_embedding_failure_does_not_trigger_qdrant_rollback(
    chunk, services
):
    orchestrator, integrator, persistence, deletion = services

    integrator.embed_chunks.side_effect = RuntimeError(
        "Embedding failed"
    )

    with pytest.raises(RuntimeError, match="Embedding failed"):
        orchestrator.ingest("doc-001", [chunk])

    persistence.persist.assert_not_called()
    deletion.delete_document.assert_not_called()


def test_dimension_mismatch_is_rejected(
    services
):
    _, integrator, persistence, deletion = services

    persistence.collection_manager.vector_size = 768

    with pytest.raises(ValueError, match="dimensions"):
        DocumentIngestionOrchestrator(
            integrator=integrator,
            persistence=persistence,
            deletion=deletion,
        )
