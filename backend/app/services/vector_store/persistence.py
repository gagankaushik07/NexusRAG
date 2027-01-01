"""Reliable batch persistence for NexusRAG Qdrant vectors."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app.core.config import settings
from app.db.qdrant_collections import CollectionManager
from app.db.qdrant_points import QdrantPointMapper
from app.services.embeddings.integration import EmbeddedDocumentChunk


@dataclass(frozen=True, slots=True)
class PersistenceResult:
    """Summary of a successful vector persistence operation."""

    collection_name: str
    submitted_count: int
    batch_count: int
    point_ids: tuple[str, ...]
    elapsed_seconds: float


class QdrantPersistenceService:
    """Persist embedded document chunks using bounded Qdrant upserts."""

    RETRYABLE_ERRORS = (
        httpx.TransportError,
        ResponseHandlingException,
        TimeoutError,
        ConnectionError,
    )

    def __init__(
        self,
        client: QdrantClient,
        collection_manager: CollectionManager | None = None,
        collection_name: str = settings.qdrant_collection,
        batch_size: int = 32,
        max_retries: int = 3,
        retry_delay_seconds: float = 0.5,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")

        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise TypeError("max_retries must be an integer.")

        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        if retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds cannot be negative.")

        self.client = client
        self.collection_name = collection_name
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds

        self.collection_manager = collection_manager or CollectionManager(
            client=client,
            collection_name=collection_name,
            vector_size=384,
        )

        if self.collection_manager.collection_name != collection_name:
            raise ValueError(
                "Persistence and collection manager names must match."
            )

    def _upsert_with_retry(self, points: list) -> None:
        """Upsert a batch, retrying only recognized transient failures."""

        for attempt in range(self.max_retries + 1):
            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True,
                )
                return

            except self.RETRYABLE_ERRORS:
                if attempt >= self.max_retries:
                    raise

                time.sleep(self.retry_delay_seconds * (2**attempt))

    def persist(
        self,
        embedded_chunks: Sequence[EmbeddedDocumentChunk],
    ) -> PersistenceResult:
        """Validate, map and persist embedded chunks in batches."""

        started_at = time.perf_counter()

        if not embedded_chunks:
            return PersistenceResult(
                collection_name=self.collection_name,
                submitted_count=0,
                batch_count=0,
                point_ids=(),
                elapsed_seconds=0.0,
            )

        points = QdrantPointMapper.to_points(list(embedded_chunks))

        # Validate vector dimensions before contacting Qdrant.
        for point in points:
            if len(point.vector) != self.collection_manager.vector_size:
                raise ValueError(
                    "Embedding dimensions do not match the collection."
                )

        # Ensure the correct collection exists without deleting existing data.
        self.collection_manager.ensure_collection()

        batch_count = 0

        for start in range(0, len(points), self.batch_size):
            batch = points[start : start + self.batch_size]
            self._upsert_with_retry(batch)
            batch_count += 1

        elapsed = time.perf_counter() - started_at

        return PersistenceResult(
            collection_name=self.collection_name,
            submitted_count=len(points),
            batch_count=batch_count,
            point_ids=tuple(str(point.id) for point in points),
            elapsed_seconds=elapsed,
        )

    def count_points(self, exact: bool = True) -> int:
        """Return the number of stored points in the collection."""

        self.collection_manager.validate_collection()

        result = self.client.count(
            collection_name=self.collection_name,
            exact=exact,
        )

        return result.count
