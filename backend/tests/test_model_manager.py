"""Tests for the embedding model manager."""

from types import SimpleNamespace

import pytest

from app.services.embeddings import (
    EmbeddingConfig,
    EmbeddingModelError,
    ModelManager,
)


class FakeModel:
    def __init__(self, dimensions=384):
        self.dimensions = dimensions
        self.max_seq_length = None

    def get_sentence_embedding_dimension(self):
        return self.dimensions


def install_fake_transformer(monkeypatch, dimensions=384):
    calls = []

    def fake_sentence_transformer(model_name, **kwargs):
        calls.append((model_name, kwargs))
        return FakeModel(dimensions)

    fake_module = SimpleNamespace(
        SentenceTransformer=fake_sentence_transformer
    )

    monkeypatch.setitem(
        __import__("sys").modules,
        "sentence_transformers",
        fake_module,
    )

    return calls


def test_manager_starts_without_loading_model():
    manager = ModelManager(EmbeddingConfig(device="cpu"))

    assert manager.is_loaded is False
    assert manager.model_info is None


def test_loads_model_successfully(monkeypatch):
    calls = install_fake_transformer(monkeypatch)
    manager = ModelManager(EmbeddingConfig(device="cpu"))

    model = manager.load()

    assert isinstance(model, FakeModel)
    assert manager.is_loaded is True
    assert model.max_seq_length == 256
    assert len(calls) == 1


def test_model_is_cached(monkeypatch):
    calls = install_fake_transformer(monkeypatch)
    manager = ModelManager(EmbeddingConfig(device="cpu"))

    first = manager.load()
    second = manager.load()

    assert first is second
    assert len(calls) == 1


def test_model_info_is_available_after_loading(monkeypatch):
    install_fake_transformer(monkeypatch)
    manager = ModelManager(EmbeddingConfig(device="cpu"))

    manager.load()

    assert manager.model_info is not None
    assert manager.model_info.dimensions == 384
    assert manager.model_info.device == "cpu"


def test_dimension_mismatch_raises_error(monkeypatch):
    install_fake_transformer(monkeypatch, dimensions=768)
    manager = ModelManager(EmbeddingConfig(device="cpu"))

    with pytest.raises(EmbeddingModelError, match="Expected 384"):
        manager.load()

    assert manager.is_loaded is False


def test_unload_releases_cached_model(monkeypatch):
    install_fake_transformer(monkeypatch)
    manager = ModelManager(EmbeddingConfig(device="cpu"))

    manager.load()
    manager.unload()

    assert manager.is_loaded is False
    assert manager.model_info is None


def test_model_loading_failure_is_wrapped(monkeypatch):
    def failing_loader(model_name, **kwargs):
        raise OSError("model files unavailable")

    fake_module = SimpleNamespace(
        SentenceTransformer=failing_loader
    )

    monkeypatch.setitem(
        __import__("sys").modules,
        "sentence_transformers",
        fake_module,
    )

    manager = ModelManager(EmbeddingConfig(device="cpu"))

    with pytest.raises(EmbeddingModelError, match="Could not load model"):
        manager.load()


def test_custom_sequence_length_is_applied(monkeypatch):
    install_fake_transformer(monkeypatch)

    config = EmbeddingConfig(
        device="cpu",
        max_sequence_length=128,
    )
    manager = ModelManager(config)

    model = manager.load()

    assert model.max_seq_length == 128
    assert manager.model_info.max_sequence_length == 128
