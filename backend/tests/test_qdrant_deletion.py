"""Tests for safe Qdrant vector deletion."""

from uuid import NAMESPACE_URL, uuid5

import pytest
from qdrant_client import QdrantClient, models

from app.db.qdrant_collections import CollectionManager
from app.services.vector_store.deletion import QdrantDeletionService

COLLECTION = "test_deletion"


@pytest.fixture
def deletion_service():
    client = QdrantClient(":memory:")

    manager = CollectionManager(
        client=client,
        collection_name=COLLECTION,
        vector_size=384,
    )
    manager.ensure_collection()

    service = QdrantDeletionService(
        client=client,
        collection_manager=manager,
        collection_name=COLLECTION,
    )

    yield service, client

    client.close()


def make_point_id(document_id, chunk_id):
    return str(uuid5(NAMESPACE_URL, f"test:{document_id}:{chunk_id}"))


def insert_points(client, document_id, chunk_ids):
    points = []

    for index, chunk_id in enumerate(chunk_ids):
        vector = [0.0] * 384
        vector[index] = 1.0

        points.append(
            models.PointStruct(
                id=make_point_id(document_id, chunk_id),
                vector=vector,
                payload={
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "text": f"Test chunk {chunk_id}",
                },
            )
        )

    client.upsert(
        collection_name=COLLECTION,
        points=points,
        wait=True,
    )


def count_document(client, document_id):
    result = client.count(
        collection_name=COLLECTION,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        ),
        exact=True,
    )
    return result.count


def test_delete_document_removes_all_its_chunks(deletion_service):
    service, client = deletion_service

    insert_points(client, "doc-a", ["a1", "a2", "a3"])
    insert_points(client, "doc-b", ["b1", "b2"])

    result = service.delete_document("doc-a")

    assert result.operation == "delete_document"
    assert count_document(client, "doc-a") == 0
    assert count_document(client, "doc-b") == 2


def test_delete_selected_chunks_only(deletion_service):
    service, client = deletion_service

    insert_points(client, "doc-a", ["a1", "a2", "a3"])

    result = service.delete_chunks("doc-a", ["a1", "a3"])

    assert result.requested_count == 2
    assert count_document(client, "doc-a") == 1


def test_selected_deletion_preserves_other_document(deletion_service):
    service, client = deletion_service

    insert_points(client, "doc-a", ["a1", "a2"])
    insert_points(client, "doc-b", ["a1", "a2"])

    service.delete_chunks("doc-a", ["a1"])

    assert count_document(client, "doc-a") == 1
    assert count_document(client, "doc-b") == 2


def test_empty_chunk_list_does_not_delete(deletion_service):
    service, client = deletion_service

    insert_points(client, "doc-a", ["a1"])

    result = service.delete_chunks("doc-a", [])

    assert result.requested_count == 0
    assert count_document(client, "doc-a") == 1


@pytest.mark.parametrize("document_id", ["", "   ", None])
def test_invalid_document_id(document_id, deletion_service):
    service, _ = deletion_service

    with pytest.raises(ValueError):
        service.delete_document(document_id)


@pytest.mark.parametrize(
    "chunk_ids",
    [["a1", ""], ["a1", "   "], ["a1", "a1"]],
)
def test_invalid_chunk_ids(chunk_ids, deletion_service):
    service, _ = deletion_service

    with pytest.raises(ValueError):
        service.delete_chunks("doc-a", chunk_ids)


def test_string_is_not_accepted_as_chunk_sequence(deletion_service):
    service, _ = deletion_service

    with pytest.raises(TypeError):
        service.delete_chunks("doc-a", "a1")


def test_delete_nonexistent_document_is_safe(deletion_service):
    service, client = deletion_service

    insert_points(client, "doc-b", ["b1"])

    service.delete_document("missing-document")

    assert count_document(client, "doc-b") == 1
