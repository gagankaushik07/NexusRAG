"""Safe document and chunk deletion from Qdrant."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.db.qdrant_collections import CollectionManager


@dataclass(frozen=True, slots=True)
class DeletionResult:
    """Summary of a Qdrant deletion request."""

    collection_name: str
    document_id: str
    requested_count: int | None
    operation: str


class QdrantDeletionService:
    """Delete document vectors or selected chunks safely."""

    def __init__(
        self,
        client: QdrantClient,
        collection_manager: CollectionManager | None = None,
        collection_name: str = settings.qdrant_collection,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        self.client = client
        self.collection_name = collection_name

        self.collection_manager = collection_manager or CollectionManager(
            client=client,
            collection_name=collection_name,
            vector_size=384,
        )

        if self.collection_manager.collection_name != collection_name:
            raise ValueError(
                "Deletion and collection manager names must match."
            )

    def delete_document(self, document_id: str) -> DeletionResult:
        """Delete all vectors belonging to one document."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        self.collection_manager.validate_collection()

        self.client.delete(
            collection_name=self.collection_name,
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

        return DeletionResult(
            collection_name=self.collection_name,
            document_id=document_id,
            requested_count=None,
            operation="delete_document",
        )

    def delete_chunks(
        self,
        document_id: str,
        chunk_ids: Sequence[str],
    ) -> DeletionResult:
        """Delete selected chunks belonging to one document."""

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        if isinstance(chunk_ids, (str, bytes)):
            raise TypeError("chunk_ids must be a sequence of chunk IDs.")

        normalized_ids = tuple(chunk_ids)

        if not normalized_ids:
            return DeletionResult(
                collection_name=self.collection_name,
                document_id=document_id,
                requested_count=0,
                operation="delete_chunks",
            )

        if any(
            not isinstance(chunk_id, str) or not chunk_id.strip()
            for chunk_id in normalized_ids
        ):
            raise ValueError("chunk IDs cannot be empty.")

        if len(normalized_ids) != len(set(normalized_ids)):
            raise ValueError("Duplicate chunk IDs are not allowed.")

        self.collection_manager.validate_collection()

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        ),
                        models.FieldCondition(
                            key="chunk_id",
                            match=models.MatchAny(any=list(normalized_ids)),
                        ),
                    ]
                )
            ),
            wait=True,
        )

        return DeletionResult(
            collection_name=self.collection_name,
            document_id=document_id,
            requested_count=len(normalized_ids),
            operation="delete_chunks",
        )
