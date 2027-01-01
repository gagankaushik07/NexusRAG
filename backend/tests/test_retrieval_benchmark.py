"""Tests for NexusRAG retrieval benchmark runner."""

from types import SimpleNamespace

import pytest

from app.services.evaluation.dataset import EvaluationQuery
from app.services.evaluation.runner import RetrievalBenchmarkRunner


@pytest.fixture
def dataset():
    return [
        EvaluationQuery(
            query_id="Q001",
            query="Python programming",
            relevance={
                "chunk-A": 3,
                "chunk-B": 2,
                "chunk-C": 0,
            },
        ),
        EvaluationQuery(
            query_id="Q002",
            query="Database management",
            relevance={
                "chunk-D": 3,
                "chunk-E": 2,
            },
        ),
    ]


def test_benchmark_runner_returns_aggregated_metrics(dataset):
    def retrieve(query, limit):
        if query == "Python programming":
            return [
                SimpleNamespace(chunk_id="chunk-A"),
                SimpleNamespace(chunk_id="chunk-C"),
            ]

        return [
            SimpleNamespace(chunk_id="chunk-D"),
            SimpleNamespace(chunk_id="chunk-E"),
        ]

    runner = RetrievalBenchmarkRunner(k=2)
    result = runner.evaluate(dataset, retrieve)

    assert result.query_count == 2
    assert result.k == 2
    assert result.precision_at_k == pytest.approx(0.75)
    assert result.recall_at_k == pytest.approx(0.75)
    assert result.mean_reciprocal_rank == pytest.approx(1.0)
    assert 0 <= result.ndcg_at_k <= 1
    assert result.average_latency_ms >= 0


def test_benchmark_runner_preserves_query_results(dataset):
    def retrieve(query, limit):
        return [SimpleNamespace(chunk_id="chunk-A")]

    result = RetrievalBenchmarkRunner(k=1).evaluate(dataset, retrieve)

    assert len(result.query_results) == 2
    assert result.query_results[0].query_id == "Q001"
    assert result.query_results[1].query_id == "Q002"


def test_benchmark_runner_rejects_empty_dataset():
    runner = RetrievalBenchmarkRunner(k=5)

    with pytest.raises(ValueError, match="dataset cannot be empty"):
        runner.evaluate([], lambda query, limit: [])


def test_benchmark_runner_rejects_non_callable():
    runner = RetrievalBenchmarkRunner(k=5)

    dataset = [
        EvaluationQuery(
            query_id="Q001",
            query="Python",
            relevance={"chunk-A": 3},
        )
    ]

    with pytest.raises(TypeError, match="retrieve must be callable"):
        runner.evaluate(dataset, None)


@pytest.mark.parametrize("k", [0, -1])
def test_benchmark_runner_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="k must be positive"):
        RetrievalBenchmarkRunner(k=k)


def test_benchmark_runner_rejects_boolean_k():
    with pytest.raises(TypeError, match="k must be an integer"):
        RetrievalBenchmarkRunner(k=True)


def test_benchmark_runner_handles_empty_retrieval(dataset):
    result = RetrievalBenchmarkRunner(k=3).evaluate(
        dataset,
        lambda query, limit: [],
    )

    assert result.precision_at_k == 0.0
    assert result.recall_at_k == 0.0
    assert result.mean_reciprocal_rank == 0.0
    assert result.ndcg_at_k == 0.0


def test_evaluation_query_copies_relevance_mapping():
    original = {"chunk-A": 3}

    item = EvaluationQuery(
        query_id="Q003",
        query="Machine learning",
        relevance=original,
    )

    original["chunk-A"] = 0
    original["chunk-B"] = 2

    assert item.relevance == {"chunk-A": 3}


def test_evaluation_query_relevance_is_read_only():
    item = EvaluationQuery(
        query_id="Q004",
        query="Information retrieval",
        relevance={"chunk-A": 3},
    )

    with pytest.raises(TypeError):
        item.relevance["chunk-B"] = 2


@pytest.mark.parametrize(
    "query_id, query, relevance",
    [
        ("", "Python", {"chunk-A": 3}),
        ("Q005", "", {"chunk-A": 3}),
        ("Q006", "Python", {}),
        ("Q007", "Python", {"chunk-A": -1}),
        ("Q008", "Python", {"chunk-A": True}),
        ("Q009", "Python", {"chunk-A": 0}),
    ],
)
def test_evaluation_query_rejects_invalid_data(
    query_id,
    query,
    relevance,
):
    with pytest.raises(ValueError):
        EvaluationQuery(
            query_id=query_id,
            query=query,
            relevance=relevance,
        )


def test_benchmark_runner_supports_nested_pipeline_results(dataset):
    def retrieve(query, limit):
        if query == "Python programming":
            chunk_ids = ["chunk-A", "chunk-C"]
        else:
            chunk_ids = ["chunk-D", "chunk-E"]

        return [
            SimpleNamespace(
                result=SimpleNamespace(chunk_id=chunk_id)
            )
            for chunk_id in chunk_ids
        ]

    result = RetrievalBenchmarkRunner(k=2).evaluate(dataset, retrieve)

    assert result.query_count == 2
    assert result.precision_at_k == pytest.approx(0.75)
    assert result.recall_at_k == pytest.approx(0.75)


def test_benchmark_runner_rejects_invalid_chunk_id(dataset):
    def retrieve(query, limit):
        return [SimpleNamespace(chunk_id="")]

    with pytest.raises(ValueError, match="non-empty chunk_id"):
        RetrievalBenchmarkRunner(k=2).evaluate(dataset, retrieve)


def test_benchmark_runner_rejects_invalid_result_sequence(dataset):
    def retrieve(query, limit):
        return "invalid retrieval result"

    with pytest.raises(TypeError, match="sequence of results"):
        RetrievalBenchmarkRunner(k=2).evaluate(dataset, retrieve)
