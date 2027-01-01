from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.v1.routes import retrieval
from app.main import app

client = TestClient(app)


def make_pipeline():
    candidate = SimpleNamespace(
        document_id="doc-123",
        chunk_id="chunk-1",
        text="Retrieval-Augmented Generation combines retrieval and generation.",
        score=0.032,
        chunk_index=0,
        page_number=1,
    )

    reranked = SimpleNamespace(
        result=candidate,
        retrieval_score=0.032,
        rerank_score=4.25,
        original_rank=1,
    )

    pipeline = SimpleNamespace(
        config=SimpleNamespace(candidate_limit=20),
        inspect=lambda question, document_id, top_k: (
            [candidate],
            [reranked],
        ),
    )

    return pipeline


def test_retrieval_inspect_success(monkeypatch):
    monkeypatch.setattr(
        retrieval,
        "get_retrieval_pipeline",
        lambda: make_pipeline(),
    )

    response = client.post(
        "/api/v1/retrieval/inspect",
        json={
            "question": "How does RAG work?",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["retrieval_strategy"] == (
        "hybrid_dense_bm25_rrf_cross_encoder"
    )
    assert data["candidate_limit"] == 20
    assert data["candidate_count"] == 1
    assert data["reranked_count"] == 1
    assert data["candidates"][0]["hybrid_rank"] == 1
    assert data["results"][0]["final_rank"] == 1
    assert data["results"][0]["cross_encoder_score"] == 4.25


def test_retrieval_inspect_rejects_whitespace_question():
    response = client.post(
        "/api/v1/retrieval/inspect",
        json={"question": "   "},
    )

    assert response.status_code == 422


def test_retrieval_inspect_rejects_invalid_document_id():
    response = client.post(
        "/api/v1/retrieval/inspect",
        json={
            "question": "How does RAG work?",
            "document_id": "invalid-id",
        },
    )

    assert response.status_code == 400


def test_retrieval_inspect_handles_pipeline_failure(monkeypatch):
    def failing_pipeline():
        raise RuntimeError("Simulated retrieval failure")

    monkeypatch.setattr(
        retrieval,
        "get_retrieval_pipeline",
        failing_pipeline,
    )

    response = client.post(
        "/api/v1/retrieval/inspect",
        json={"question": "How does RAG work?"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Retrieval inspection failed."
