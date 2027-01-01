"""Tests for NexusRAG retrieval evaluation metrics."""

import pytest

from app.services.evaluation.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


@pytest.fixture
def retrieved():
    return ["chunk-A", "chunk-C", "chunk-B", "chunk-D"]


@pytest.fixture
def relevant():
    return {"chunk-A", "chunk-B", "chunk-D"}


def test_precision_at_k(retrieved, relevant):
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_recall_at_k(retrieved, relevant):
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_mrr_first_result_relevant(retrieved, relevant):
    assert mean_reciprocal_rank(retrieved, relevant) == 1.0


def test_mrr_second_result_relevant():
    assert (
        mean_reciprocal_rank(
            ["chunk-X", "chunk-B"],
            {"chunk-B"},
        )
        == 0.5
    )


def test_mrr_no_relevant_result():
    assert (
        mean_reciprocal_rank(
            ["chunk-X", "chunk-Y"],
            {"chunk-A"},
        )
        == 0.0
    )


def test_ndcg_at_k():
    result = ndcg_at_k(
        ["chunk-A", "chunk-C", "chunk-B", "chunk-D"],
        {
            "chunk-A": 3,
            "chunk-B": 2,
            "chunk-D": 1,
        },
        4,
    )

    assert result == pytest.approx(0.9508013338940989)


def test_ndcg_ideal_ranking():
    result = ndcg_at_k(
        ["chunk-A", "chunk-B", "chunk-C"],
        {
            "chunk-A": 3,
            "chunk-B": 2,
            "chunk-C": 1,
        },
        3,
    )

    assert result == pytest.approx(1.0)


def test_precision_empty_results():
    assert precision_at_k([], {"chunk-A"}, 5) == 0.0


def test_recall_empty_results():
    assert recall_at_k([], {"chunk-A"}, 5) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        precision_at_k(["chunk-A"], {"chunk-A"}, k)


def test_empty_relevance_rejected():
    with pytest.raises(ValueError):
        recall_at_k(["chunk-A"], set(), 1)


def test_invalid_ndcg_relevance_rejected():
    with pytest.raises(ValueError):
        ndcg_at_k(
            ["chunk-A"],
            {"chunk-A": -1},
            1,
        )


def test_precision_at_k_does_not_reward_duplicate_chunks():
    assert precision_at_k(
        ["chunk-A", "chunk-A", "chunk-B"],
        {"chunk-A", "chunk-B"},
        3,
    ) == pytest.approx(2 / 3)


def test_recall_at_k_does_not_reward_duplicate_chunks():
    assert recall_at_k(
        ["chunk-A", "chunk-A", "chunk-B"],
        {"chunk-A", "chunk-B"},
        3,
    ) == pytest.approx(1.0)


def test_mrr_ignores_duplicate_chunk_positions():
    assert mean_reciprocal_rank(
        ["chunk-X", "chunk-X", "chunk-A"],
        {"chunk-A"},
    ) == pytest.approx(1 / 2)


def test_ndcg_at_k_does_not_reward_duplicate_chunks():
    result = ndcg_at_k(
        ["chunk-A", "chunk-A", "chunk-B"],
        {"chunk-A": 3, "chunk-B": 2},
        3,
    )

    expected = ((2**3 - 1) / 1 + (2**2 - 1) / 2) / ((2**3 - 1) / 1 + (2**2 - 1) / 2)

    assert result == pytest.approx(expected)
