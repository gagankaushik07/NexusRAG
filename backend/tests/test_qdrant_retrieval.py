"""Tests for semantic retrieval from Qdrant."""

import numpy as np
import pytest
from qdrant_client import QdrantClient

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
from app.services.vector_store.persistence import QdrantPersistenceService
from app.services.vector_store.retrieval import QdrantRetrievalService


class FakeModel:
    """Deterministic embedding model for retrieval tests."""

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
        collection_name="test_retrieval",
        vector_size=384,
    )


@pytest.fixture
def engine():
    return EmbeddingEngine(FakeManager())


@pytest.fixture
def service(client, manager, engine):
    return QdrantRetrievalService(
        client=client,
        embedding_engine=engine,
        collection_manager=manager,
        collection_name="test_retrieval",
    )


@pytest.fixture
def populated_service(client, manager, engine):
    """Create a test collection containing three synthetic chunks."""

    persistence = QdrantPersistenceService(
        client=client,
        collection_manager=manager,
        collection_name="test_retrieval",
    )

    inputs = [
        EmbeddingInput(
            chunk_id="chunk-python",
            document_id="document-1",
            text="Python programming language and software development.",
        ),
        EmbeddingInput(
            chunk_id="chunk-database",
            document_id="document-1",
            text="Database management and SQL query processing.",
        ),
        EmbeddingInput(
            chunk_id="chunk-other",
            document_id="document-2",
            text="General information about unrelated topics.",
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

    return QdrantRetrievalService(
        client=client,
        embedding_engine=engine,
        collection_manager=manager,
        collection_name="test_retrieval",
    )


# ---------------------------------------------------------
# Semantic retrieval tests
# ---------------------------------------------------------


def test_retrieval_returns_semantically_matching_result(populated_service):
    results = populated_service.search("Python programming")

    assert results
    assert results[0].chunk_id == "chunk-python"
    assert "Python" in results[0].text


def test_retrieval_respects_result_limit(populated_service):
    results = populated_service.search("Python", limit=1)

    assert len(results) == 1


def test_retrieval_filters_by_document_id(populated_service):
    results = populated_service.search(
        "Python",
        document_id="document-2",
    )

    assert results
    assert all(result.document_id == "document-2" for result in results)


def test_retrieval_respects_score_threshold(populated_service):
    results = populated_service.search(
        "Python",
        score_threshold=0.9,
    )

    assert results
    assert all(result.score >= 0.9 for result in results)


def test_retrieval_returns_empty_for_nonmatching_threshold(populated_service):
    results = populated_service.search(
        "Python",
        score_threshold=1.0,
    )

    assert all(result.score >= 1.0 for result in results)


def test_result_contains_expected_metadata(populated_service):
    results = populated_service.search("Python")

    result = results[0]

    assert result.document_id == "document-1"
    assert result.chunk_id == "chunk-python"
    assert isinstance(result.point_id, str)
    assert isinstance(result.score, float)
    assert result.page_number == 1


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


def test_invalid_score_threshold_is_rejected(service):
    with pytest.raises(ValueError, match="score_threshold"):
        service.search("Python", score_threshold=1.5)


def test_boolean_score_threshold_is_rejected(service):
    with pytest.raises(TypeError, match="score_threshold must be numeric"):
        service.search("Python", score_threshold=True)


# ---------------------------------------------------------
# Collection validation tests
# ---------------------------------------------------------


def test_collection_is_validated_before_search(service, manager):
    with pytest.raises(CollectionConfigurationError):
        service.search("Python")


def test_collection_name_mismatch_is_rejected(client, engine):
    manager = CollectionManager(
        client=client,
        collection_name="another_collection",
        vector_size=384,
    )

    with pytest.raises(ValueError, match="names must match"):
        QdrantRetrievalService(
            client=client,
            embedding_engine=engine,
            collection_manager=manager,
            collection_name="test_retrieval",
        )


def test_embedding_dimension_mismatch_is_rejected(client):
    manager = CollectionManager(
        client=client,
        collection_name="wrong_dimension",
        vector_size=128,
    )

    engine = EmbeddingEngine(FakeManager())

    with pytest.raises(ValueError, match="dimensions must match"):
        QdrantRetrievalService(
            client=client,
            embedding_engine=engine,
            collection_manager=manager,
            collection_name="wrong_dimension",
        )
