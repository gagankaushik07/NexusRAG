"""Semantic retrieval from the NexusRAG Qdrant collection."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from qdrant_client import QdrantClient, models

from app.db.qdrant_collections import CollectionManager
from app.services.embeddings.engine import EmbeddingEngine
from app.services.embeddings.models import EmbeddingInput


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """A retrieved document chunk and its similarity score."""

    point_id: str
    document_id: str
    chunk_id: str
    text: str
    score: float
    chunk_index: int | None
    page_number: int | None


class QdrantRetrievalService:
    """Generate query embeddings and retrieve relevant document chunks."""

    def __init__(
        self,
        client: QdrantClient,
        embedding_engine: EmbeddingEngine,
        collection_manager: CollectionManager,
        collection_name: str,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        if collection_manager.collection_name != collection_name:
            raise ValueError(
                "Retrieval and collection manager names must match."
            )

        if embedding_engine.config.dimensions != collection_manager.vector_size:
            raise ValueError(
                "Embedding and Qdrant vector dimensions must match."
            )

        self.client = client
        self.embedding_engine = embedding_engine
        self.collection_manager = collection_manager
        self.collection_name = collection_name

    def search(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievalResult]:
        """Search Qdrant for semantically similar document chunks."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer.")

        if limit < 1:
            raise ValueError("limit must be positive.")

        if document_id is not None and (
            not isinstance(document_id, str) or not document_id.strip()
        ):
            raise ValueError("document_id cannot be empty.")

        if score_threshold is not None:
            if isinstance(score_threshold, bool) or not isinstance(
                score_threshold, (int, float)
            ):
                raise TypeError("score_threshold must be numeric.")

            if not 0.0 <= score_threshold <= 1.0:
                raise ValueError(
                    "score_threshold must be between 0.0 and 1.0."
                )

        self.collection_manager.validate_collection()

        query_input = EmbeddingInput(
            chunk_id=f"query-{uuid4()}",
            document_id="__nexusrag_query__",
            text=query.strip(),
        )

        embeddings = self.embedding_engine.embed([query_input])

        if len(embeddings) != 1:
            raise RuntimeError(
                "Query embedding engine returned an unexpected result count."
            )

        query_vector = embeddings[0].vector

        if len(query_vector) != self.collection_manager.vector_size:
            raise ValueError(
                "Query embedding dimensions do not match Qdrant collection."
            )

        query_filter = None

        if document_id is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        results: list[RetrievalResult] = []

        for point in response.points:
            payload = point.payload or {}

            required_fields = ("document_id", "chunk_id", "text")

            if any(
                not isinstance(payload.get(field), str)
                for field in required_fields
            ):
                continue

            results.append(
                RetrievalResult(
                    point_id=str(point.id),
                    document_id=payload["document_id"],
                    chunk_id=payload["chunk_id"],
                    text=payload["text"],
                    score=float(point.score),
                    chunk_index=payload.get("chunk_index"),
                    page_number=payload.get("page_number"),
                )
            )

        return results
