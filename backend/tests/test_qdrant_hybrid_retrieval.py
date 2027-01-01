"""Tests for hybrid dense and BM25 retrieval from Qdrant."""

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from app.db.qdrant_collections import (
    CollectionConfigurationError,
    CollectionManager,
)
from app.services.embeddings import (
    EmbeddingConfig,
    EmbeddingEngine,
    EmbeddingInput,
    ModelManager,
)
from app.services.embeddings.integration import EmbeddedDocumentChunk
from app.services.embeddings.models import EmbeddedChunk
from app.services.ingestion.chunking.models import DocumentChunk
from app.services.vector_store.hybrid_retrieval import (
    QdrantHybridRetrievalService,
)
from app.services.vector_store.persistence import QdrantPersistenceService


class FakeModel:
    """Deterministic embedding model for hybrid retrieval tests."""

    def encode(self, texts, **kwargs):
        vectors = []

        for text in texts:
            vector = np.zeros(384, dtype=np.float32)

            if "python" in text.lower():
                vector[0] = 1.0
            elif "database" in text.lower():
                vector[1] = 1.0
            else:
                vector[2] = 1.0

            vectors.append(vector)

        return np.array(vectors)


class FakeManager(ModelManager):
    """Model manager using a deterministic fake model."""

    def __init__(self):
        super().__init__(EmbeddingConfig(device="cpu"))
        self.fake_model = FakeModel()

    def load(self):
        return self.fake_model


@pytest.fixture
def client():
    instance = QdrantClient(":memory:")
    yield instance
    instance.close()


@pytest.fixture
def manager(client):
    return CollectionManager(
        client=client,
        collection_name="test_hybrid",
        vector_size=384,
    )


@pytest.fixture
def engine():
    return EmbeddingEngine(FakeManager())


@pytest.fixture
def service(client, manager, engine):
    return QdrantHybridRetrievalService(
        client=client,
        embedding_engine=engine,
        collection_manager=manager,
        collection_name="test_hybrid",
    )


@pytest.fixture
def populated_service(client, manager, engine):
    """Create a collection with synthetic document chunks and BM25 index."""

    persistence = QdrantPersistenceService(
        client=client,
        collection_manager=manager,
        collection_name="test_hybrid",
    )

    inputs = [
        EmbeddingInput(
            chunk_id="chunk-python",
            document_id="document-1",
            text=(
                "Python programming language and software development. "
                "Python functions and programming concepts."
            ),
        ),
        EmbeddingInput(
            chunk_id="chunk-database",
            document_id="document-1",
            text=(
                "Database management, SQL queries and relational "
                "database transactions."
            ),
        ),
        EmbeddingInput(
            chunk_id="chunk-other",
            document_id="document-2",
            text=(
                "General information about unrelated topics and subjects."
            ),
        ),
    ]

    embedded = engine.embed(inputs)
    items = []

    for source, embedding in zip(inputs, embedded, strict=True):
        chunk = DocumentChunk(
            chunk_id=source.chunk_id,
            document_id=source.document_id,
            chunk_index=0,
            source_section_index=1,
            page_number=1,
            text=source.text,
            token_count=10,
            start_char=0,
            end_char=len(source.text),
        )

        items.append(
            EmbeddedDocumentChunk(
                chunk=chunk,
                embedding=EmbeddedChunk(
                    chunk_id=embedding.chunk_id,
                    document_id=embedding.document_id,
                    vector=embedding.vector,
                    model_name=embedding.model_name,
                    dimensions=embedding.dimensions,
                ),
            )
        )

    persistence.persist(items)

    hybrid_service = QdrantHybridRetrievalService(
        client=client,
        embedding_engine=engine,
        collection_manager=manager,
        collection_name="test_hybrid",
    )

    hybrid_service.ensure_text_index()

    return hybrid_service


# ---------------------------------------------------------
# Hybrid retrieval tests
# ---------------------------------------------------------


def test_hybrid_retrieval_returns_matching_result(populated_service):
    results = populated_service.search("Python programming")

    assert results
    assert results[0].chunk_id == "chunk-python"
    assert "Python" in results[0].text


def test_hybrid_retrieval_respects_result_limit(populated_service):
    results = populated_service.search("Python", limit=1)

    assert len(results) <= 1


def test_hybrid_retrieval_filters_by_document_id(populated_service):
    results = populated_service.search(
        "Python",
        document_id="document-1",
    )

    assert results
    assert all(
        result.document_id == "document-1"
        for result in results
    )


def test_hybrid_retrieval_does_not_return_other_documents(
    populated_service,
):
    results = populated_service.search(
        "Python",
        document_id="document-2",
    )

    assert all(
        result.document_id == "document-2"
        for result in results
    )


def test_hybrid_result_contains_expected_metadata(populated_service):
    results = populated_service.search("Python")

    assert results

    result = results[0]

    assert result.document_id == "document-1"
    assert result.chunk_id == "chunk-python"
    assert isinstance(result.point_id, str)
    assert isinstance(result.score, float)
    assert result.page_number == 1
    assert result.chunk_index == 0


def test_hybrid_results_are_ranked_by_rrf_score(populated_service):
    results = populated_service.search("Python programming")

    assert results
    assert all(
        results[index].score >= results[index + 1].score
        for index in range(len(results) - 1)
    )


# ---------------------------------------------------------
# BM25 text-index tests
# ---------------------------------------------------------


def test_text_index_is_created(service, manager):
    manager.ensure_collection()

    service.ensure_text_index()

    # Qdrant in-memory mode does not expose the created index
    # through payload_schema. Verify the operation through BM25.
    client = service.client

    client.upsert(
        collection_name=service.collection_name,
        points=[
            models.PointStruct(
                id=1,
                vector=[1.0] + [0.0] * 383,
                payload={
                    "text": "Python programming language",
                    "document_id": "doc-1",
                    "chunk_id": "chunk-1",
                },
            )
        ],
        wait=True,
    )

    response = client.query_points(
        collection_name=service.collection_name,
        query=models.TextQuery(
            text=models.TextQueryInput(
                query="Python programming",
                scoring=models.Bm25Scoring(
                    bm25=models.Bm25Params(k=1.2, b=0.75)
                ),
            )
        ),
        using="text",
        limit=1,
        with_payload=True,
    )

    assert len(response.points) == 1
    assert response.points[0].id == 1


def test_text_index_creation_is_idempotent(service, manager):
    manager.ensure_collection()

    service.ensure_text_index()
    service.ensure_text_index()

    # Both calls must complete without raising an exception.
    # Verify that the index remains usable after both calls.
    client = service.client

    client.upsert(
        collection_name=service.collection_name,
        points=[
            models.PointStruct(
                id=1,
                vector=[1.0] + [0.0] * 383,
                payload={
                    "text": "Python programming language",
                    "document_id": "doc-1",
                    "chunk_id": "chunk-1",
                },
            )
        ],
        wait=True,
    )

    response = client.query_points(
        collection_name=service.collection_name,
        query=models.TextQuery(
            text=models.TextQueryInput(
                query="Python programming",
                scoring=models.Bm25Scoring(
                    bm25=models.Bm25Params(k=1.2, b=0.75)
                ),
            )
        ),
        using="text",
        limit=1,
        with_payload=True,
    )

    assert len(response.points) == 1
    assert response.points[0].id == 1


# ---------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------


def test_empty_query_is_rejected(service):
    with pytest.raises(ValueError, match="query cannot be empty"):
        service.search(" ")


def test_invalid_limit_is_rejected(service):
    with pytest.raises(ValueError, match="limit must be positive"):
        service.search("Python", limit=0)


def test_boolean_limit_is_rejected(service):
    with pytest.raises(TypeError, match="limit must be an integer"):
        service.search("Python", limit=True)


def test_empty_document_id_is_rejected(service):
    with pytest.raises(ValueError, match="document_id cannot be empty"):
        service.search("Python", document_id=" ")


# ---------------------------------------------------------
# Constructor validation tests
# ---------------------------------------------------------


def test_invalid_rrf_k_is_rejected(client, manager, engine):
    with pytest.raises(ValueError, match="rrf_k must be positive"):
        QdrantHybridRetrievalService(
            client=client,
            embedding_engine=engine,
            collection_manager=manager,
            collection_name="test_hybrid",
            rrf_k=0,
        )


def test_boolean_rrf_k_is_rejected(client, manager, engine):
    with pytest.raises(TypeError, match="rrf_k must be an integer"):
        QdrantHybridRetrievalService(
            client=client,
            embedding_engine=engine,
            collection_manager=manager,
            collection_name="test_hybrid",
            rrf_k=True,
        )


def test_invalid_prefetch_limit_is_rejected(client, manager, engine):
    with pytest.raises(
        ValueError,
        match="prefetch_limit must be positive",
    ):
        QdrantHybridRetrievalService(
            client=client,
            embedding_engine=engine,
            collection_manager=manager,
            collection_name="test_hybrid",
            prefetch_limit=0,
        )


def test_boolean_prefetch_limit_is_rejected(client, manager, engine):
    with pytest.raises(
        TypeError,
        match="prefetch_limit must be an integer",
    ):
        QdrantHybridRetrievalService(
            client=client,
            embedding_engine=engine,
            collection_manager=manager,
            collection_name="test_hybrid",
            prefetch_limit=True,
        )


def test_collection_name_mismatch_is_rejected(client, engine):
    another_manager = CollectionManager(
        client=client,
        collection_name="another_collection",
        vector_size=384,
    )

    with pytest.raises(ValueError, match="names must match"):
        QdrantHybridRetrievalService(
            client=client,
            embedding_engine=engine,
            collection_manager=another_manager,
            collection_name="test_hybrid",
        )


def test_embedding_dimension_mismatch_is_rejected(client):
    wrong_manager = CollectionManager(
        client=client,
        collection_name="wrong_dimension",
        vector_size=128,
    )

    engine = EmbeddingEngine(FakeManager())

    with pytest.raises(ValueError, match="dimensions must match"):
        QdrantHybridRetrievalService(
            client=client,
            embedding_engine=engine,
            collection_manager=wrong_manager,
            collection_name="wrong_dimension",
        )


def test_collection_is_validated_before_search(service):
    with pytest.raises(CollectionConfigurationError):
        service.search("Python")


# ---------------------------------------------------------
# Result type and defaults
# ---------------------------------------------------------


def test_default_hybrid_configuration(service):
    assert service.rrf_k == 2
    assert service.prefetch_limit == 20
