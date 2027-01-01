"""Hybrid dense and BM25 retrieval using Qdrant Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from qdrant_client import QdrantClient, models

from app.db.qdrant_collections import CollectionManager
from app.services.embeddings.engine import EmbeddingEngine
from app.services.embeddings.models import EmbeddingInput


@dataclass(frozen=True, slots=True)
class HybridRetrievalResult:
    """A document chunk returned by hybrid retrieval."""

    point_id: str
    document_id: str
    chunk_id: str
    text: str
    score: float
    chunk_index: int | None
    page_number: int | None


class QdrantHybridRetrievalService:
    """Combine dense semantic retrieval and native BM25 using RRF."""

    def __init__(
        self,
        client: QdrantClient,
        embedding_engine: EmbeddingEngine,
        collection_manager: CollectionManager,
        collection_name: str,
        rrf_k: int = 2,
        prefetch_limit: int = 20,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        if collection_manager.collection_name != collection_name:
            raise ValueError(
                "Hybrid retrieval and collection manager names must match."
            )

        if embedding_engine.config.dimensions != collection_manager.vector_size:
            raise ValueError(
                "Embedding and Qdrant vector dimensions must match."
            )

        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int):
            raise TypeError("rrf_k must be an integer.")

        if rrf_k < 1:
            raise ValueError("rrf_k must be positive.")

        if isinstance(prefetch_limit, bool) or not isinstance(
            prefetch_limit, int
        ):
            raise TypeError("prefetch_limit must be an integer.")

        if prefetch_limit < 1:
            raise ValueError("prefetch_limit must be positive.")

        self.client = client
        self.embedding_engine = embedding_engine
        self.collection_manager = collection_manager
        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self.prefetch_limit = prefetch_limit

    def ensure_text_index(self) -> None:
        """Create the BM25 text index when it does not already exist."""

        self.collection_manager.validate_collection()

        info = self.client.get_collection(self.collection_name)
        payload_schema = info.payload_schema or {}

        existing_index = payload_schema.get("text")

        if existing_index is not None:
            index_params = getattr(existing_index, "params", None)
            index_type = getattr(index_params, "type", None)

            if index_type != models.TextIndexType.TEXT:
                raise RuntimeError(
                    "Existing 'text' payload index is not a text index."
                )

            return

        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="text",
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                lowercase=True,
                phrase_matching=True,
                scoring=models.TextScoringParams(
                    type=models.TextScoringType.BM25
                ),
            ),
            wait=True,
        )

    def search(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None,
    ) -> list[HybridRetrievalResult]:
        """Retrieve and fuse dense and BM25 search results."""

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
            prefetch=[
                models.Prefetch(
                    query=list(query_vector),
                    filter=query_filter,
                    limit=self.prefetch_limit,
                ),
                models.Prefetch(
                    query=models.TextQuery(
                        text=models.TextQueryInput(
                            query=query.strip(),
                            scoring=models.Bm25Scoring(
                                bm25=models.Bm25Params(
                                    k=1.2,
                                    b=0.75,
                                )
                            ),
                        )
                    ),
                    using="text",
                    filter=query_filter,
                    limit=self.prefetch_limit,
                ),
            ],
            query=models.RrfQuery(
                rrf=models.Rrf(k=self.rrf_k)
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        results: list[HybridRetrievalResult] = []

        for point in response.points:
            payload = point.payload or {}

            required_fields = ("document_id", "chunk_id", "text")

            if any(
                not isinstance(payload.get(field), str)
                for field in required_fields
            ):
                continue

            results.append(
                HybridRetrievalResult(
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
