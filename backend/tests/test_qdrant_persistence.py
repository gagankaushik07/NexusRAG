import httpx
import pytest
from qdrant_client import QdrantClient

from app.db.qdrant_collections import CollectionManager
from app.services.embeddings.integration import EmbeddedDocumentChunk
from app.services.embeddings.models import EmbeddedChunk
from app.services.ingestion.chunking.models import DocumentChunk
from app.services.vector_store.persistence import QdrantPersistenceService


@pytest.fixture
def client():
    instance = QdrantClient(":memory:")
    yield instance
    instance.close()


@pytest.fixture
def manager(client):
    return CollectionManager(
        client=client,
        collection_name="test_persistence",
        vector_size=384,
    )


@pytest.fixture
def service(client, manager):
    return QdrantPersistenceService(
        client=client,
        collection_manager=manager,
        collection_name="test_persistence",
        batch_size=32,
        max_retries=2,
        retry_delay_seconds=0,
    )


def make_embedded_item(index: int) -> EmbeddedDocumentChunk:
    chunk_id = f"chunk-{index:04d}"
    document_id = "document-persistence-test"

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=index,
        source_section_index=1,
        page_number=1,
        text=f"This is test document chunk number {index}.",
        token_count=10,
        start_char=index * 50,
        end_char=(index * 50) + 40,
    )

    embedding = EmbeddedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        vector=tuple([0.05] * 384),
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
    )

    return EmbeddedDocumentChunk(
        chunk=chunk,
        embedding=embedding,
    )


def test_empty_input_returns_zero_result(service, manager):
    result = service.persist([])

    assert result.submitted_count == 0
    assert result.batch_count == 0
    assert result.point_ids == ()
    assert manager.collection_exists() is False


def test_single_chunk_persistence(service):
    result = service.persist([make_embedded_item(0)])

    assert result.submitted_count == 1
    assert result.batch_count == 1
    assert len(result.point_ids) == 1
    assert service.count_points() == 1


def test_batch_splitting_100_chunks(service):
    items = [make_embedded_item(i) for i in range(100)]

    result = service.persist(items)

    assert result.submitted_count == 100
    assert result.batch_count == 4
    assert service.count_points() == 100


def test_batch_splitting_exact_multiple(service):
    items = [make_embedded_item(i) for i in range(64)]

    result = service.persist(items)

    assert result.batch_count == 2
    assert service.count_points() == 64


def test_persistence_is_idempotent(service):
    items = [make_embedded_item(i) for i in range(10)]

    first = service.persist(items)
    second = service.persist(items)

    assert first.point_ids == second.point_ids
    assert service.count_points() == 10


def test_payload_is_preserved(service, client):
    service.persist([make_embedded_item(0)])

    points, _ = client.scroll(
        collection_name="test_persistence",
        limit=10,
        with_payload=True,
        with_vectors=False,
    )

    assert len(points) == 1
    assert points[0].payload["document_id"] == "document-persistence-test"
    assert points[0].payload["chunk_id"] == "chunk-0000"
    assert "This is test document chunk number 0." in points[0].payload["text"]


def test_invalid_batch_size_is_rejected(client):
    with pytest.raises(ValueError):
        QdrantPersistenceService(client, batch_size=0)


def test_boolean_batch_size_is_rejected(client):
    with pytest.raises(TypeError):
        QdrantPersistenceService(client, batch_size=True)


def test_negative_retry_count_is_rejected(client):
    with pytest.raises(ValueError):
        QdrantPersistenceService(client, max_retries=-1)


def test_transient_failure_is_retried(service, client, monkeypatch):
    original_upsert = client.upsert
    calls = {"count": 0}

    def flaky_upsert(*args, **kwargs):
        calls["count"] += 1

        if calls["count"] == 1:
            raise httpx.ConnectError("Temporary connection failure")

        return original_upsert(*args, **kwargs)

    monkeypatch.setattr(client, "upsert", flaky_upsert)

    result = service.persist([make_embedded_item(0)])

    assert calls["count"] == 2
    assert result.submitted_count == 1
    assert service.count_points() == 1


def test_retry_limit_is_respected(service, client, monkeypatch):
    calls = {"count": 0}

    def failing_upsert(*args, **kwargs):
        calls["count"] += 1
        raise httpx.ConnectError("Connection unavailable")

    monkeypatch.setattr(client, "upsert", failing_upsert)

    with pytest.raises(httpx.ConnectError):
        service.persist([make_embedded_item(0)])

    assert calls["count"] == 3


def test_permanent_error_is_not_retried(service, client, monkeypatch):
    calls = {"count": 0}

    def permanent_failure(*args, **kwargs):
        calls["count"] += 1
        raise ValueError("Permanent validation error")

    monkeypatch.setattr(client, "upsert", permanent_failure)

    with pytest.raises(ValueError, match="Permanent validation error"):
        service.persist([make_embedded_item(0)])

    assert calls["count"] == 1


def test_wrong_vector_dimensions_are_rejected(client):
    manager = CollectionManager(
        client=client,
        collection_name="test_wrong_dimensions",
        vector_size=128,
    )

    service = QdrantPersistenceService(
        client=client,
        collection_manager=manager,
        collection_name="test_wrong_dimensions",
    )

    with pytest.raises(ValueError, match="dimensions"):
        service.persist([make_embedded_item(0)])

    assert manager.collection_exists() is False


def test_empty_collection_count(service):
    service.collection_manager.ensure_collection()

    assert service.count_points() == 0
