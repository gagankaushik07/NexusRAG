"""Integration tests for the knowledge retrieval API."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.main import app
from app.services.llm import GenerationResponse

client = TestClient(app)

DOCUMENT_ID = "01a373b3-57d7-4fba-bd0b-9f2cdd0afe20"


def make_pipeline(results=None, error=None):
    """Create a mocked retrieval pipeline."""

    pipeline = SimpleNamespace()
    pipeline.search = lambda *args, **kwargs: results or []

    if error:
        def failing_search(*args, **kwargs):
            raise error

        pipeline.search = failing_search

    return pipeline


def make_result():
    """Create a representative reranked retrieval result."""

    result = SimpleNamespace(
        document_id=DOCUMENT_ID,
        chunk_id="test-chunk-001",
        page_number=3,
        chunk_index=12,
        text="RAG retrieves relevant external knowledge to improve LLM answers.",
        score=0.25,
    )

    return SimpleNamespace(
        result=result,
        rerank_score=5.42,
        retrieval_score=0.25,
        original_rank=2,
    )


def make_llm():
    """Create a mocked asynchronous LLM provider."""

    llm = SimpleNamespace()
    llm.generate = AsyncMock(
        return_value=GenerationResponse(
            answer="RAG improves answers by retrieving external knowledge.",
            provider="gemini",
            model="gemini-test",
            input_tokens=100,
            output_tokens=20,
            latency_ms=125.5,
        )
    )
    return llm


def test_query_success_returns_answer_and_sources(monkeypatch):
    pipeline = make_pipeline([make_result()])
    llm = make_llm()

    monkeypatch.setattr(
        "app.api.v1.routes.query.get_retrieval_pipeline",
        lambda: pipeline,
    )
    monkeypatch.setattr(
        "app.api.v1.routes.query.get_llm_provider",
        lambda: llm,
    )

    response = client.post(
        "/api/v1/query/",
        json={
            "question": "How does RAG improve LLM answers?",
            "top_k": 5,
            "document_id": DOCUMENT_ID,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "RAG improves answers by retrieving external knowledge."
    )
    assert data["provider"] == "gemini"
    assert data["model"] == "gemini-test"
    assert data["total_results"] == 1
    assert data["retrieval_strategy"] == (
        "hybrid_dense_bm25_rrf_cross_encoder"
    )

    source = data["sources"][0]

    assert source["document_id"] == DOCUMENT_ID
    assert source["filename"] == "rag_survey_2312.10997.pdf"
    assert source["chunk_id"] == "test-chunk-001"
    assert source["page_number"] == 3
    assert source["chunk_index"] == 12
    assert source["score"] == 5.42
    assert source["retrieval_score"] == 0.25
    assert source["original_rank"] == 2

    llm.generate.assert_awaited_once()


def test_query_passes_request_parameters_to_pipeline(monkeypatch):
    captured = {}

    class FakePipeline:
        def search(self, question, document_id=None, top_k=None):
            captured["question"] = question
            captured["document_id"] = document_id
            captured["top_k"] = top_k
            return []

    monkeypatch.setattr(
        "app.api.v1.routes.query.get_retrieval_pipeline",
        lambda: FakePipeline(),
    )

    response = client.post(
        "/api/v1/query/",
        json={
            "question": "Explain retrieval augmentation",
            "top_k": 3,
            "document_id": DOCUMENT_ID,
        },
    )

    assert response.status_code == 200
    assert captured == {
        "question": "Explain retrieval augmentation",
        "document_id": DOCUMENT_ID,
        "top_k": 3,
    }


def test_query_with_no_results_skips_llm(monkeypatch):
    pipeline = make_pipeline([])
    llm = make_llm()

    monkeypatch.setattr(
        "app.api.v1.routes.query.get_retrieval_pipeline",
        lambda: pipeline,
    )
    monkeypatch.setattr(
        "app.api.v1.routes.query.get_llm_provider",
        lambda: llm,
    )

    response = client.post(
        "/api/v1/query/",
        json={"question": "Explain retrieval augmentation"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "No relevant document passages were found."
    assert data["total_results"] == 0
    assert data["sources"] == []
    assert data["provider"] is None

    llm.generate.assert_not_awaited()


def test_query_rejects_invalid_document_id():
    response = client.post(
        "/api/v1/query/",
        json={
            "question": "Explain retrieval augmentation",
            "document_id": "invalid-document-id",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid document ID."


def test_query_rejects_whitespace_question(monkeypatch):
    pipeline = make_pipeline()

    monkeypatch.setattr(
        "app.api.v1.routes.query.get_retrieval_pipeline",
        lambda: pipeline,
    )

    response = client.post(
        "/api/v1/query/",
        json={"question": "   "},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Question cannot contain only whitespace."
    )


def test_query_rejects_invalid_top_k():
    response = client.post(
        "/api/v1/query/",
        json={
            "question": "Explain retrieval augmentation",
            "top_k": 25,
        },
    )

    assert response.status_code == 422


def test_query_handles_retrieval_failure(monkeypatch):
    pipeline = make_pipeline(
        error=RuntimeError("Simulated retrieval failure")
    )

    monkeypatch.setattr(
        "app.api.v1.routes.query.get_retrieval_pipeline",
        lambda: pipeline,
    )

    response = client.post(
        "/api/v1/query/",
        json={"question": "Explain retrieval augmentation"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Knowledge retrieval failed."


def test_query_handles_llm_failure(monkeypatch):
    pipeline = make_pipeline([make_result()])

    llm = SimpleNamespace()
    llm.generate = AsyncMock(
        side_effect=RuntimeError("Simulated LLM failure")
    )

    monkeypatch.setattr(
        "app.api.v1.routes.query.get_retrieval_pipeline",
        lambda: pipeline,
    )
    monkeypatch.setattr(
        "app.api.v1.routes.query.get_llm_provider",
        lambda: llm,
    )

    response = client.post(
        "/api/v1/query/",
        json={"question": "Explain retrieval augmentation"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Knowledge retrieval failed."
    llm.generate.assert_awaited_once()
