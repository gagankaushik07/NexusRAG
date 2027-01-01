"""Request and response schemas for retrieval diagnostics."""

from pydantic import BaseModel, Field


class RetrievalInspectRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = None


class RetrievalCandidate(BaseModel):
    document_id: str
    chunk_id: str
    text: str
    hybrid_rrf_score: float
    hybrid_rank: int
    chunk_index: int | None = None
    page_number: int | None = None


class RerankedCandidate(BaseModel):
    document_id: str
    chunk_id: str
    text: str
    hybrid_rrf_score: float
    cross_encoder_score: float
    original_hybrid_rank: int
    final_rank: int
    chunk_index: int | None = None
    page_number: int | None = None


class RetrievalInspectResponse(BaseModel):
    question: str
    document_id: str | None
    retrieval_strategy: str
    candidate_limit: int
    requested_top_k: int
    candidate_count: int
    reranked_count: int
    execution_time_ms: float
    candidates: list[RetrievalCandidate]
    results: list[RerankedCandidate]
