import pytest

from app.services.reranking.cross_encoder import RerankedResult
from app.services.retrieval_pipeline import (
    RetrievalPipeline,
    RetrievalPipelineConfig,
    RetrievalPipelineError,
)
from app.services.vector_store.hybrid_retrieval import HybridRetrievalResult


def make_candidate(index: int) -> HybridRetrievalResult:
    return HybridRetrievalResult(
        point_id=f"point-{index}",
        document_id="document-1",
        chunk_id=f"chunk-{index}",
        text=f"Research content for candidate {index}.",
        score=1.0 / index,
        chunk_index=index,
        page_number=index,
    )


class FakeHybridRetriever:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []

    def search(self, query, limit=5, document_id=None):
        self.calls.append(
            {
                "query": query,
                "limit": limit,
                "document_id": document_id,
            }
        )
        return self.candidates


class FakeReranker:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.calls = []

    def rerank(self, query, candidates, top_k=None):
        self.calls.append(
            {
                "query": query,
                "candidates": candidates,
                "top_k": top_k,
            }
        )

        if self.error is not None:
            raise self.error

        return self.results


@pytest.fixture
def candidates():
    return [make_candidate(index) for index in range(1, 4)]


@pytest.fixture
def pipeline_components(candidates):
    retriever = FakeHybridRetriever(candidates)

    reranker = FakeReranker(
        results=[
            RerankedResult(candidates[1], 8.5, 2),
            RerankedResult(candidates[0], 7.2, 1),
            RerankedResult(candidates[2], 3.1, 3),
        ]
    )

    pipeline = RetrievalPipeline(
        hybrid_retriever=retriever,
        reranker=reranker,
    )

    return pipeline, retriever, reranker


def test_successful_pipeline_execution(pipeline_components):
    pipeline, retriever, reranker = pipeline_components

    results = pipeline.search("  What is retrieval augmented generation?  ")

    assert len(results) == 3
    assert results[0].result.chunk_id == "chunk-2"
    assert results[0].rerank_score == 8.5
    assert results[0].original_rank == 2
    assert results[0].retrieval_score == 0.5

    assert retriever.calls[0]["query"] == ("What is retrieval augmented generation?")
    assert retriever.calls[0]["limit"] == 20
    assert reranker.calls[0]["top_k"] == 5


def test_pipeline_preserves_retrieval_and_rerank_scores(
    pipeline_components,
):
    pipeline, _, _ = pipeline_components

    results = pipeline.search("RAG evaluation")

    first = results[0]

    assert first.retrieval_score == first.result.score
    assert first.rerank_score == 8.5
    assert first.retrieval_score != first.rerank_score


def test_custom_top_k_is_forwarded(pipeline_components):
    pipeline, _, reranker = pipeline_components

    results = pipeline.search("RAG", top_k=2)

    assert len(results) == 3
    assert reranker.calls[0]["top_k"] == 2


def test_document_id_filter_is_forwarded(pipeline_components):
    pipeline, retriever, _ = pipeline_components

    pipeline.search("RAG", document_id="document-1")

    assert retriever.calls[0]["document_id"] == "document-1"


def test_empty_candidates_return_empty_list():
    retriever = FakeHybridRetriever([])
    reranker = FakeReranker()

    pipeline = RetrievalPipeline(retriever, reranker)

    assert pipeline.search("RAG") == []
    assert reranker.calls == []


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_invalid_query_is_rejected(pipeline_components, query):
    pipeline, _, _ = pipeline_components

    with pytest.raises(ValueError, match="query"):
        pipeline.search(query)


@pytest.mark.parametrize("document_id", ["", "   ", 123])
def test_invalid_document_id_is_rejected(
    pipeline_components,
    document_id,
):
    pipeline, _, _ = pipeline_components

    with pytest.raises(ValueError, match="document_id"):
        pipeline.search("RAG", document_id=document_id)


@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_is_rejected(pipeline_components, top_k):
    pipeline, _, _ = pipeline_components

    with pytest.raises(ValueError, match="top_k"):
        pipeline.search("RAG", top_k=top_k)


@pytest.mark.parametrize("top_k", [True, 1.5, "2"])
def test_non_integer_top_k_is_rejected(pipeline_components, top_k):
    pipeline, _, _ = pipeline_components

    with pytest.raises(TypeError, match="top_k"):
        pipeline.search("RAG", top_k=top_k)


def test_top_k_cannot_exceed_candidate_limit(pipeline_components):
    pipeline, _, _ = pipeline_components

    with pytest.raises(ValueError, match="candidate_limit"):
        pipeline.search("RAG", top_k=21)


def test_non_list_retriever_output_raises_pipeline_error():
    retriever = FakeHybridRetriever(())
    reranker = FakeReranker()
    pipeline = RetrievalPipeline(retriever, reranker)

    with pytest.raises(RetrievalPipelineError, match="must return a list"):
        pipeline.search("RAG")


def test_reranker_exception_is_wrapped():
    retriever = FakeHybridRetriever([make_candidate(1)])
    reranker = FakeReranker(error=RuntimeError("model unavailable"))
    pipeline = RetrievalPipeline(retriever, reranker)

    with pytest.raises(
        RetrievalPipelineError,
        match="model unavailable",
    ):
        pipeline.search("RAG")


@pytest.mark.parametrize(
    "retriever, reranker",
    [
        (None, FakeReranker()),
        (FakeHybridRetriever([]), None),
    ],
)
def test_missing_dependencies_are_rejected(retriever, reranker):
    with pytest.raises(ValueError):
        RetrievalPipeline(retriever, reranker)


def test_custom_pipeline_configuration_is_used(candidates):
    retriever = FakeHybridRetriever(candidates)
    reranker = FakeReranker(results=[RerankedResult(candidates[0], 5.0, 1)])

    config = RetrievalPipelineConfig(candidate_limit=10, top_k=3)

    pipeline = RetrievalPipeline(retriever, reranker, config)

    pipeline.search("RAG")

    assert retriever.calls[0]["limit"] == 10
    assert reranker.calls[0]["top_k"] == 3
