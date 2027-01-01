"""Benchmark runner for NexusRAG retrieval services."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter

from app.services.evaluation.dataset import EvaluationQuery
from app.services.evaluation.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


@dataclass(frozen=True, slots=True)
class QueryEvaluation:
    """Evaluation results for one query."""

    query_id: str
    latency_ms: float
    precision: float
    recall: float
    mrr: float
    ndcg: float
    retrieved_count: int


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Aggregated retrieval benchmark results."""

    query_count: int
    k: int
    average_latency_ms: float
    precision_at_k: float
    recall_at_k: float
    mean_reciprocal_rank: float
    ndcg_at_k: float
    query_results: tuple[QueryEvaluation, ...]


def _extract_chunk_id(result: object) -> str:
    """Extract a chunk ID from direct or nested retrieval results."""

    candidate = getattr(result, "chunk_id", None)

    if candidate is None:
        nested = getattr(result, "result", None)
        candidate = getattr(nested, "chunk_id", None)

    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError(
            "Retrieval result must contain a non-empty chunk_id."
        )

    return candidate


class RetrievalBenchmarkRunner:
    """Evaluate a retrieval callable against labelled queries."""

    def __init__(self, k: int = 5) -> None:
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer.")

        if k < 1:
            raise ValueError("k must be positive.")

        self.k = k

    def evaluate(
        self,
        dataset: Sequence[EvaluationQuery],
        retrieve: Callable[[str, int], Sequence[object]],
    ) -> BenchmarkResult:
        """Run the benchmark against a retrieval implementation."""

        if not dataset:
            raise ValueError("Evaluation dataset cannot be empty.")

        if not callable(retrieve):
            raise TypeError("retrieve must be callable.")

        query_results: list[QueryEvaluation] = []

        for item in dataset:
            if not isinstance(item, EvaluationQuery):
                raise TypeError(
                    "Every dataset item must be an EvaluationQuery."
                )

            start = perf_counter()
            results = retrieve(item.query, self.k)
            latency_ms = (perf_counter() - start) * 1000

            if not isinstance(results, Sequence) or isinstance(
                results, (str, bytes)
            ):
                raise TypeError(
                    "Retrieval callable must return a sequence of results."
                )

            retrieved_ids = list(
                dict.fromkeys(
                    _extract_chunk_id(result)
                    for result in results
                )
            )

            relevant_ids = item.relevant_chunk_ids

            query_results.append(
                QueryEvaluation(
                    query_id=item.query_id,
                    latency_ms=latency_ms,
                    precision=precision_at_k(
                        retrieved_ids,
                        relevant_ids,
                        self.k,
                    ),
                    recall=recall_at_k(
                        retrieved_ids,
                        relevant_ids,
                        self.k,
                    ),
                    mrr=mean_reciprocal_rank(
                        retrieved_ids,
                        relevant_ids,
                    ),
                    ndcg=ndcg_at_k(
                        retrieved_ids,
                        dict(item.relevance),
                        self.k,
                    ),
                    retrieved_count=len(retrieved_ids),
                )
            )

        count = len(query_results)

        return BenchmarkResult(
            query_count=count,
            k=self.k,
            average_latency_ms=(
                sum(result.latency_ms for result in query_results) / count
            ),
            precision_at_k=(
                sum(result.precision for result in query_results) / count
            ),
            recall_at_k=(
                sum(result.recall for result in query_results) / count
            ),
            mean_reciprocal_rank=(
                sum(result.mrr for result in query_results) / count
            ),
            ndcg_at_k=(
                sum(result.ndcg for result in query_results) / count
            ),
            query_results=tuple(query_results),
        )
