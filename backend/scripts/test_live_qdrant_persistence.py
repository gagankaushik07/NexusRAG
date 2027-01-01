from uuid import uuid4

from qdrant_client import models

from app.core.config import settings
from app.db.qdrant import qdrant_client
from app.db.qdrant_collections import CollectionManager
from app.db.qdrant_points import QdrantPointMapper
from app.services.embeddings.integration import EmbeddedDocumentChunk
from app.services.embeddings.models import EmbeddedChunk
from app.services.ingestion.chunking.models import DocumentChunk
from app.services.vector_store.persistence import QdrantPersistenceService

COLLECTION = settings.qdrant_collection
TEST_DOCUMENT_ID = f"live-test-{uuid4()}"
TEST_CHUNK_COUNT = 3

manager = CollectionManager(
    client=qdrant_client,
    collection_name=COLLECTION,
    vector_size=384,
)

service = QdrantPersistenceService(
    client=qdrant_client,
    collection_manager=manager,
    collection_name=COLLECTION,
    batch_size=2,
)

items = []

for index in range(TEST_CHUNK_COUNT):
    chunk_id = f"{TEST_DOCUMENT_ID}-chunk-{index}"

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        document_id=TEST_DOCUMENT_ID,
        chunk_index=index,
        source_section_index=1,
        page_number=1,
        token_count=10,
        start_char=index * 50,
        end_char=(index + 1) * 50,
        text=f"NexusRAG live Qdrant integration test chunk {index}.",
    )

    vector = [0.0] * 384
    vector[index] = 1.0

    embedding = EmbeddedChunk(
        chunk_id=chunk_id,
        document_id=TEST_DOCUMENT_ID,
        vector=tuple(vector),
        model_name="live-integration-test",
        dimensions=384,
    )

    items.append(
        EmbeddedDocumentChunk(
            chunk=chunk,
            embedding=embedding,
        )
    )

expected_ids = {
    QdrantPointMapper.point_id_for_chunk(
        item.chunk.document_id,
        item.chunk.chunk_id,
    )
    for item in items
}

print("Collection:", COLLECTION)
print("Temporary document:", TEST_DOCUMENT_ID)
print("Before:", service.count_points())

try:
    result = service.persist(items)

    print("\nPersistence result:")
    print("Submitted:", result.submitted_count)
    print("Batches:", result.batch_count)
    print("Elapsed:", round(result.elapsed_seconds, 4), "seconds")

    assert result.submitted_count == TEST_CHUNK_COUNT
    assert result.batch_count == 2

    stored = qdrant_client.retrieve(
        collection_name=COLLECTION,
        ids=list(expected_ids),
        with_payload=True,
        with_vectors=False,
    )

    assert len(stored) == TEST_CHUNK_COUNT
    assert {
        str(point.id) for point in stored
    } == expected_ids

    for point in stored:
        assert point.payload["document_id"] == TEST_DOCUMENT_ID
        assert point.payload["embedding_dimensions"] == 384

    print("\nVerification: PASSED")
    print("Retrieved points:", len(stored))
    print("Metadata validation: PASSED")

finally:
    qdrant_client.delete(
        collection_name=COLLECTION,
        points_selector=models.PointIdsList(
            points=list(expected_ids)
        ),
        wait=True,
    )

    remaining = qdrant_client.retrieve(
        collection_name=COLLECTION,
        ids=list(expected_ids),
        with_payload=False,
        with_vectors=False,
    )

    assert len(remaining) == 0

    print("\nCleanup: PASSED")
    print("Temporary points removed.")
    print("Final collection count:", service.count_points())
