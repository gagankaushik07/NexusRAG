"""Request and response schemas for knowledge retrieval."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
        description="Question to search across indexed documents.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of passages to retrieve.",
    )
    document_id: str | None = Field(
        default=None,
        description="Optional document ID to restrict retrieval.",
    )


class RetrievedSource(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    page_number: int | None = None
    chunk_index: int | None = None
    text: str
    score: float
    retrieval_score: float | None = None
    original_rank: int | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str | None = None
    provider: str | None = None
    model: str | None = None
    generation_latency_ms: float | None = None
    retrieval_strategy: str
    total_results: int
    sources: list[RetrievedSource]
