import pytest
from qdrant_client import QdrantClient, models

from app.db.qdrant_collections import (
    CollectionConfigurationError,
    CollectionManager,
)


@pytest.fixture
def client():
    instance = QdrantClient(":memory:")
    yield instance
    instance.close()


@pytest.fixture
def manager(client):
    return CollectionManager(
        client=client,
        collection_name="test_chunks",
        vector_size=384,
    )


def test_collection_does_not_exist_initially(manager):
    assert manager.collection_exists() is False


def test_ensure_collection_creates_collection(manager):
    info = manager.ensure_collection()

    assert manager.collection_exists() is True
    assert info.config.params.vectors.size == 384
    assert info.config.params.vectors.distance == models.Distance.COSINE


def test_ensure_collection_is_idempotent(manager):
    manager.ensure_collection()
    first_info = manager.get_collection_info()

    manager.ensure_collection()
    second_info = manager.get_collection_info()

    assert first_info.points_count == second_info.points_count
    assert manager.collection_exists()


def test_validate_collection_rejects_missing_collection(manager):
    with pytest.raises(CollectionConfigurationError):
        manager.validate_collection()


def test_validate_collection_rejects_wrong_dimensions(client):
    client.create_collection(
        collection_name="wrong_dimensions",
        vectors_config=models.VectorParams(
            size=128,
            distance=models.Distance.COSINE,
        ),
    )

    manager = CollectionManager(
        client=client,
        collection_name="wrong_dimensions",
        vector_size=384,
    )

    with pytest.raises(
        CollectionConfigurationError,
        match="Dimension mismatch",
    ):
        manager.validate_collection()


def test_validate_collection_rejects_wrong_distance(client):
    client.create_collection(
        collection_name="wrong_distance",
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.DOT,
        ),
    )

    manager = CollectionManager(
        client=client,
        collection_name="wrong_distance",
        vector_size=384,
    )

    with pytest.raises(
        CollectionConfigurationError,
        match="Distance mismatch",
    ):
        manager.validate_collection()


def test_get_collection_info_rejects_missing_collection(manager):
    with pytest.raises(CollectionConfigurationError):
        manager.get_collection_info()


def test_manager_rejects_invalid_vector_size(client):
    with pytest.raises(ValueError):
        CollectionManager(client, vector_size=0)


def test_manager_rejects_empty_collection_name(client):
    with pytest.raises(ValueError):
        CollectionManager(client, collection_name=" ")
