"""Knowledge graph API schemas."""

from pydantic import BaseModel, Field


class GraphExtractionRequest(BaseModel):
    document_id: str | None = None
    limit: int = Field(default=20, ge=1, le=100)
    reprocess: bool = False


class GraphExtractionResponse(BaseModel):
    processed_chunks: int
    skipped_chunks: int
    entity_count: int
    relationship_count: int
    remaining_chunks: int
    relationships_accepted: int = 0
    relationships_rejected: int = 0
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    message: str


class GraphEntity(BaseModel):
    id: str
    name: str
    type: str
    description: str = ""
    mentions: list[dict] = Field(default_factory=list)


class GraphRelationship(BaseModel):
    id: str
    source: str
    target: str
    relation: str
    evidence: list[dict] = Field(default_factory=list)


class KnowledgeGraphResponse(BaseModel):
    entities: list[GraphEntity]
    relationships: list[GraphRelationship]
    documents_processed: int
    chunks_processed: int
