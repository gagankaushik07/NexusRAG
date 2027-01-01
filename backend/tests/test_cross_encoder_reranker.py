"""Tests for neural Cross-Encoder reranking."""

from dataclasses import dataclass

import numpy as np
import pytest

from app.services.reranking import (
    CrossEncoderReranker,
    RerankerConfig,
    RerankerModelError,
    RerankerModelManager,
    RerankingError,
)


@dataclass
class FakeCandidate:
    text: str
    chunk_id: str


class FakeModel:
    def __init__(self, scores=None):
        self.scores = (
            np.asarray(scores, dtype=np.float32)
            if scores is not None
            else np.asarray([], dtype=np.float32)
        )
        self.calls = []

    def predict(self, pairs, **kwargs):
        self.calls.append((pairs, kwargs))
        return self.scores


class FakeManager:
    def __init__(self, config, model):
        self.config = config
        self.fake_model = model
        self.load_calls = 0

    def load(self):
        self.load_calls += 1
        return self.fake_model


def make_candidates(count=3):
    return [
        FakeCandidate(
            text=f"Document passage {i}",
            chunk_id=f"chunk-{i}",
        )
        for i in range(count)
    ]


def make_reranker(scores):
    config = RerankerConfig(device="cpu")
    model = FakeModel(scores)
    manager = FakeManager(config, model)
    return CrossEncoderReranker(manager), manager, model


def test_default_configuration():
    config = RerankerConfig()

    assert config.model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert config.device == "cpu"
    assert config.batch_size == 8
    assert config.max_length == 512


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_name": ""},
        {"model_revision": ""},
        {"device": "invalid"},
        {"batch_size": 0},
        {"max_length": 0},
        {"local_files_only": "false"},
    ],
)
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises((ValueError, TypeError)):
        RerankerConfig(**kwargs)


def test_reranks_candidates_by_descending_score():
    reranker, manager, model = make_reranker([0.2, 0.9, 0.5])
    candidates = make_candidates()

    results = reranker.rerank(
        "What is retrieval augmented generation?",
        candidates,
    )

    assert [item.result.chunk_id for item in results] == [
        "chunk-1",
        "chunk-2",
        "chunk-0",
    ]
    assert [item.score for item in results] == pytest.approx(
        [0.9, 0.5, 0.2]
    )
    assert [item.original_rank for item in results] == [2, 3, 1]
    assert manager.load_calls == 1
    assert len(model.calls) == 1


def test_respects_top_k():
    reranker, _, _ = make_reranker([0.2, 0.9, 0.5])

    results = reranker.rerank(
        "Explain RAG",
        make_candidates(),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].result.chunk_id == "chunk-1"
    assert results[1].result.chunk_id == "chunk-2"


def test_empty_candidates_return_empty_without_loading_model():
    reranker, manager, model = make_reranker([])

    assert reranker.rerank("Explain RAG", []) == []
    assert manager.load_calls == 0
    assert model.calls == []


@pytest.mark.parametrize("query", ["", "   ", None])
def test_rejects_invalid_query(query):
    reranker, _, _ = make_reranker([0.5])

    with pytest.raises(ValueError, match="query cannot be empty"):
        reranker.rerank(query, make_candidates(1))


def test_rejects_non_list_candidates():
    reranker, _, _ = make_reranker([0.5])

    with pytest.raises(TypeError, match="candidates must be a list"):
        reranker.rerank("Explain RAG", tuple(make_candidates(1)))


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_rejects_invalid_top_k(top_k):
    reranker, _, _ = make_reranker([0.5])

    with pytest.raises((ValueError, TypeError)):
        reranker.rerank(
            "Explain RAG",
            make_candidates(1),
            top_k=top_k,
        )


def test_rejects_candidate_without_valid_text():
    reranker, _, _ = make_reranker([0.5])

    with pytest.raises(ValueError, match="invalid text"):
        reranker.rerank(
            "Explain RAG",
            [FakeCandidate(text=" ", chunk_id="chunk-1")],
        )


def test_rejects_unexpected_score_count():
    reranker, _, _ = make_reranker([0.5])

    with pytest.raises(
        RerankingError,
        match="unexpected score count",
    ):
        reranker.rerank("Explain RAG", make_candidates(2))


def test_rejects_non_finite_scores():
    reranker, _, _ = make_reranker([float("nan")])

    with pytest.raises(
        RerankingError,
        match="non-finite score",
    ):
        reranker.rerank("Explain RAG", make_candidates(1))


def test_wraps_inference_errors():
    class BrokenModel:
        def predict(self, pairs, **kwargs):
            raise RuntimeError("simulated inference failure")

    config = RerankerConfig(device="cpu")
    manager = FakeManager(config, BrokenModel())
    reranker = CrossEncoderReranker(manager)

    with pytest.raises(
        RerankingError,
        match="inference failed",
    ):
        reranker.rerank("Explain RAG", make_candidates(1))


def test_preserves_query_and_document_pairs():
    reranker, _, model = make_reranker([0.7, 0.4])
    candidates = make_candidates(2)

    reranker.rerank("What is RAG?", candidates)

    pairs = model.calls[0][0]

    assert pairs == [
        ("What is RAG?", "Document passage 0"),
        ("What is RAG?", "Document passage 1"),
    ]


def test_disables_progress_and_softmax():
    reranker, _, model = make_reranker([0.7])

    reranker.rerank("Explain RAG", make_candidates(1))

    kwargs = model.calls[0][1]

    assert kwargs["show_progress_bar"] is False
    assert kwargs["apply_softmax"] is False
    assert kwargs["convert_to_numpy"] is True


def test_model_manager_caches_loaded_model(monkeypatch):
    import sentence_transformers

    created = []

    class FakeCrossEncoder:
        def __init__(self, model_name, **kwargs):
            self.model_name = model_name
            self.kwargs = kwargs

    def fake_constructor(model_name, **kwargs):
        model = FakeCrossEncoder(model_name, **kwargs)
        created.append(model)
        return model

    monkeypatch.setattr(
        sentence_transformers,
        "CrossEncoder",
        fake_constructor,
    )

    manager = RerankerModelManager(RerankerConfig(device="cpu"))

    first = manager.load()
    second = manager.load()

    assert first is second
    assert len(created) == 1
    assert manager.is_loaded is True
    assert manager.model_info is not None


def test_model_manager_unloads_model(monkeypatch):
    import sentence_transformers

    class FakeCrossEncoder:
        def __init__(self, model_name, **kwargs):
            self.model_name = model_name

    monkeypatch.setattr(
        sentence_transformers,
        "CrossEncoder",
        FakeCrossEncoder,
    )

    manager = RerankerModelManager(RerankerConfig(device="cpu"))
    manager.load()

    manager.unload()

    assert manager.is_loaded is False
    assert manager.model_info is None


def test_model_manager_wraps_loading_errors(monkeypatch):
    import sentence_transformers

    def broken_constructor(model_name, **kwargs):
        raise RuntimeError("simulated model loading failure")

    monkeypatch.setattr(
        sentence_transformers,
        "CrossEncoder",
        broken_constructor,
    )

    manager = RerankerModelManager(RerankerConfig(device="cpu"))

    with pytest.raises(RerankerModelError, match="Could not load"):
        manager.load()

    assert manager.is_loaded is False
