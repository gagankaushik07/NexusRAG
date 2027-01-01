"""Tests for the batch embedding engine."""

import numpy as np
import pytest

from app.services.embeddings import (
    EmbeddingConfig,
    EmbeddingEngine,
    EmbeddingInput,
    ModelManager,
)


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return np.ones((len(texts), 384), dtype=np.float32)


class FakeManager(ModelManager):
    def __init__(self, config):
        super().__init__(config)
        self.fake_model = FakeModel()

    def load(self):
        return self.fake_model


def make_inputs(count):
    return [
        EmbeddingInput(
            chunk_id=f"chunk-{i}",
            document_id="document-1",
            text=f"Example text {i}",
        )
        for i in range(count)
    ]


def test_empty_input_returns_empty_list():
    engine = EmbeddingEngine(
        FakeManager(EmbeddingConfig(device="cpu"))
    )

    assert engine.embed([]) == []


def test_generates_embeddings():
    engine = EmbeddingEngine(
        FakeManager(EmbeddingConfig(device="cpu"))
    )

    results = engine.embed(make_inputs(3))

    assert len(results) == 3
    assert results[0].dimensions == 384
    assert len(results[0].vector) == 384


def test_preserves_chunk_and_document_ids():
    engine = EmbeddingEngine(
        FakeManager(EmbeddingConfig(device="cpu"))
    )

    results = engine.embed(make_inputs(2))

    assert results[0].chunk_id == "chunk-0"
    assert results[0].document_id == "document-1"


def test_splits_inputs_into_batches():
    manager = FakeManager(
        EmbeddingConfig(device="cpu", batch_size=2)
    )
    engine = EmbeddingEngine(manager)

    results = engine.embed(make_inputs(5))

    assert len(results) == 5
    assert len(manager.fake_model.calls) == 3


def test_rejects_duplicate_chunk_ids():
    engine = EmbeddingEngine(
        FakeManager(EmbeddingConfig(device="cpu"))
    )

    inputs = make_inputs(2)
    inputs[1] = EmbeddingInput(
        chunk_id="chunk-0",
        document_id="document-1",
        text="Duplicate",
    )

    with pytest.raises(ValueError, match="Duplicate chunk IDs"):
        engine.embed(inputs)


def test_embedding_values_are_finite():
    engine = EmbeddingEngine(
        FakeManager(EmbeddingConfig(device="cpu"))
    )

    results = engine.embed(make_inputs(1))

    assert all(np.isfinite(value) for value in results[0].vector)


def test_model_receives_normalization_setting():
    manager = FakeManager(
        EmbeddingConfig(
            device="cpu",
            normalize_embeddings=True,
        )
    )
    engine = EmbeddingEngine(manager)

    engine.embed(make_inputs(1))

    assert (
        manager.fake_model.calls[0][1]["normalize_embeddings"]
        is True
    )


def test_model_receives_progress_disabled():
    manager = FakeManager(EmbeddingConfig(device="cpu"))
    engine = EmbeddingEngine(manager)

    engine.embed(make_inputs(1))

    assert (
        manager.fake_model.calls[0][1]["show_progress_bar"]
        is False
    )
