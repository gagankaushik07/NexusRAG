"""Live verification of safe Qdrant document deletion."""

from uuid import uuid4

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.db.qdrant_collections import CollectionManager
from app.services.vector_store.deletion import QdrantDeletionService


def count_document(
    client: QdrantClient,
    collection_name: str,
    document_id: str,
) -> int:
    result = client.count(
        collection_name=collection_name,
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


def main() -> None:
    collection_name = settings.qdrant_collection
    document_id = f"live-deletion-test-{uuid4()}"

    client = QdrantClient(url=settings.qdrant_url, timeout=10)

    manager = CollectionManager(
        client=client,
        collection_name=collection_name,
        vector_size=384,
    )

    service = QdrantDeletionService(
        client=client,
        collection_manager=manager,
        collection_name=collection_name,
    )

    print("=" * 60)
    print("NEXUSRAG — LIVE QDRANT DELETION VERIFICATION")
    print("=" * 60)

    try:
        manager.validate_collection()

        before = count_document(client, collection_name, document_id)
        assert before == 0, "Temporary document ID unexpectedly exists."

        points = [
            models.PointStruct(
                id=str(uuid4()),
                vector=[1.0] + [0.0] * 383,
                payload={
                    "document_id": document_id,
                    "chunk_id": f"test-chunk-{index}",
                    "text": f"Temporary deletion test chunk {index}",
                },
            )
            for index in range(3)
        ]

        client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )

        inserted = count_document(client, collection_name, document_id)
        print(f"Temporary points inserted: {inserted}")
        assert inserted == 3, "Expected exactly 3 inserted points."

        result = service.delete_document(document_id)

        remaining = count_document(client, collection_name, document_id)

        print(f"Deletion operation: {result.operation}")
        print(f"Remaining points: {remaining}")

        assert remaining == 0, "Document deletion did not remove all points."

        print("\nLIVE DELETION VERIFICATION: PASSED")

    finally:
        # Safety cleanup: remove only this unique temporary document.
        client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

        final_count = count_document(
            client,
            collection_name,
            document_id,
        )

        print(f"Temporary-data cleanup: {final_count} points remaining")
        assert final_count == 0, "Temporary test data cleanup failed."

        client.close()


if __name__ == "__main__":
    main()
