"""Tests for embedding configuration and foundational data models."""

import pytest

from app.services.embeddings import (
    EmbeddedChunk,
    EmbeddingBatch,
    EmbeddingConfig,
    EmbeddingInput,
)


def test_default_embedding_configuration():
    config = EmbeddingConfig()

    assert config.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.dimensions == 384
    assert config.batch_size == 32
    assert config.max_sequence_length == 256
    assert config.device == "auto"
    assert config.normalize_embeddings is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_name": ""},
        {"model_revision": ""},
        {"dimensions": 0},
        {"batch_size": 0},
        {"max_sequence_length": 0},
        {"device": "invalid"},
    ],
)
def test_invalid_embedding_configuration(kwargs):
    with pytest.raises(ValueError):
        EmbeddingConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dimensions": True},
        {"batch_size": 1.5},
        {"max_sequence_length": False},
    ],
)
def test_non_integer_configuration_raises_type_error(kwargs):
    with pytest.raises(TypeError):
        EmbeddingConfig(**kwargs)


def test_embedding_input_preserves_source_identity():
    item = EmbeddingInput(
        chunk_id="chunk-001",
        document_id="document-001",
        text="Retrieval augmented generation.",
    )

    assert item.chunk_id == "chunk-001"
    assert item.document_id == "document-001"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_id": ""},
        {"document_id": ""},
        {"text": ""},
    ],
)
def test_invalid_embedding_input(kwargs):
    values = {
        "chunk_id": "chunk-001",
        "document_id": "document-001",
        "text": "Example text.",
    }
    values.update(kwargs)

    with pytest.raises(ValueError):
        EmbeddingInput(**values)


def test_embedded_chunk_accepts_valid_vector():
    embedding = EmbeddedChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        vector=(0.1, 0.2, 0.3),
        model_name="test-model",
        dimensions=3,
    )

    assert len(embedding.vector) == 3
    assert embedding.dimensions == 3


def test_embedded_chunk_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="Vector length"):
        EmbeddedChunk(
            chunk_id="chunk-001",
            document_id="document-001",
            vector=(0.1, 0.2),
            model_name="test-model",
            dimensions=3,
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_embedded_chunk_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="finite"):
        EmbeddedChunk(
            chunk_id="chunk-001",
            document_id="document-001",
            vector=(value,),
            model_name="test-model",
            dimensions=1,
        )


def test_embedding_batch_accepts_valid_embeddings():
    embedding = EmbeddedChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        vector=(0.1, 0.2),
        model_name="test-model",
        dimensions=2,
    )

    batch = EmbeddingBatch(
        embeddings=(embedding,),
        model_name="test-model",
        dimensions=2,
    )

    assert len(batch.embeddings) == 1


def test_embedding_batch_rejects_duplicate_chunk_ids():
    embedding = EmbeddedChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        vector=(0.1, 0.2),
        model_name="test-model",
        dimensions=2,
    )

    with pytest.raises(ValueError, match="duplicate"):
        EmbeddingBatch(
            embeddings=(embedding, embedding),
            model_name="test-model",
            dimensions=2,
        )


def test_embedding_batch_rejects_model_mismatch():
    embedding = EmbeddedChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        vector=(0.1, 0.2),
        model_name="another-model",
        dimensions=2,
    )

    with pytest.raises(ValueError, match="model names"):
        EmbeddingBatch(
            embeddings=(embedding,),
            model_name="test-model",
            dimensions=2,
        )
