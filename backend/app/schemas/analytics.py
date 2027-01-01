"""Analytics response schemas."""

from pydantic import BaseModel


class DailyActivity(BaseModel):
    date: str
    queries: int


class AnalyticsResponse(BaseModel):
    document_count: int
    total_chunks: int
    total_size_bytes: int
    total_characters: int
    total_sections: int
    file_type_distribution: dict[str, int]
    status_distribution: dict[str, int]
    graph_entity_count: int
    graph_relationship_count: int
    graph_documents_processed: int
    graph_chunks_processed: int
    query_count: int
    average_latency_ms: float
    retrieval_strategy_distribution: dict[str, int]
    daily_activity: list[DailyActivity]
