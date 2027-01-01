"""Ranking metrics for NexusRAG retrieval evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")

    if k < 1:
        raise ValueError("k must be positive.")


def _validate_retrieved(retrieved: Sequence[str]) -> None:
    if isinstance(retrieved, (str, bytes)):
        raise TypeError("retrieved must be a sequence of chunk IDs.")

    if any(not isinstance(item, str) or not item.strip() for item in retrieved):
        raise ValueError("Retrieved chunk IDs must be non-empty strings.")


def _unique_in_order(retrieved: Sequence[str]) -> list[str]:
    """Remove duplicate IDs without changing their first ranking position."""
    return list(dict.fromkeys(retrieved))


def precision_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:
    """Calculate duplicate-safe Precision@K."""
    _validate_k(k)
    _validate_retrieved(retrieved)

    if not relevant:
        raise ValueError("relevant cannot be empty.")

    top_k = _unique_in_order(retrieved)[:k]

    return sum(item in relevant for item in top_k) / k


def recall_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:
    """Calculate duplicate-safe Recall@K."""
    _validate_k(k)
    _validate_retrieved(retrieved)

    if not relevant:
        raise ValueError("relevant cannot be empty.")

    top_k = _unique_in_order(retrieved)[:k]

    return sum(item in relevant for item in top_k) / len(relevant)


def mean_reciprocal_rank(
    retrieved: Sequence[str],
    relevant: set[str],
) -> float:
    """Calculate reciprocal rank of the first unique relevant result."""
    _validate_retrieved(retrieved)

    if not relevant:
        raise ValueError("relevant cannot be empty.")

    for rank, item in enumerate(_unique_in_order(retrieved), start=1):
        if item in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance: dict[str, int],
    k: int,
) -> float:
    """Calculate duplicate-safe Normalized Discounted Cumulative Gain@K."""
    _validate_k(k)
    _validate_retrieved(retrieved)

    if not relevance:
        raise ValueError("relevance cannot be empty.")

    if any(
        not isinstance(chunk_id, str) or not chunk_id.strip() for chunk_id in relevance
    ):
        raise ValueError("Relevance chunk IDs must be non-empty strings.")

    if any(
        isinstance(score, bool) or not isinstance(score, int) or score < 0
        for score in relevance.values()
    ):
        raise ValueError("Relevance scores must be non-negative integers.")

    if not any(relevance.values()):
        return 0.0

    def gain(score: int) -> float:
        return (2**score) - 1

    def discount(rank: int) -> float:
        return math.log2(rank + 1)

    unique_retrieved = _unique_in_order(retrieved)

    dcg = sum(
        gain(relevance.get(item, 0)) / discount(rank)
        for rank, item in enumerate(unique_retrieved[:k], start=1)
    )

    ideal_scores = sorted(relevance.values(), reverse=True)[:k]

    idcg = sum(
        gain(score) / discount(rank) for rank, score in enumerate(ideal_scores, start=1)
    )

    return dcg / idcg if idcg else 0.0
