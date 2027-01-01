"""Pydantic response schemas for documents and chunk retrieval."""

from pydantic import BaseModel, ConfigDict


class DocumentSectionSummary(BaseModel):
    section_index: int
    page_number: int | None = None
    character_count: int
    preview: str


class DocumentContentSection(BaseModel):
    section_index: int
    page_number: int | None = None
    text: str


class ChunkQualityIssue(BaseModel):
    code: str
    message: str
    chunk_index: int | None = None
    section_index: int | None = None


class ChunkQualitySummary(BaseModel):
    is_valid: bool
    total_chunks: int
    source_sections: int
    source_tokens: int
    covered_tokens: int
    overlap_tokens: int
    unique_chunk_ids: int
    minimum_tokens: int
    maximum_tokens: int
    average_tokens: float
    median_tokens: float
    pages_covered: list[int]
    chunks_per_page: dict[str, int]
    issues: list[ChunkQualityIssue]


class DocumentChunkContent(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    source_section_index: int
    page_number: int | None = None
    text: str
    token_count: int
    start_char: int
    end_char: int


class DocumentChunksResponse(BaseModel):
    document_id: str
    total_chunks: int
    offset: int
    limit: int
    chunks: list[DocumentChunkContent]


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    section_count: int
    total_characters: int
    status: str
    chunk_count: int
    chunk_quality: ChunkQualitySummary
    embedding_status: str | None = None
    vector_status: str | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    indexed_chunk_count: int | None = None
    vector_batch_count: int | None = None
    sections: list[DocumentSectionSummary]


class DocumentDetailResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    created_at: str
    section_count: int
    total_characters: int
    status: str
    sections: list[DocumentContentSection]
    chunk_count: int = 0
    chunk_quality: ChunkQualitySummary | None = None


class DocumentListItem(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    created_at: str
    section_count: int
    total_characters: int
    status: str
    chunk_count: int = 0
    embedding_status: str | None = None
    vector_status: str | None = None


class DocumentListResponse(BaseModel):
    total: int
    offset: int
    limit: int
    documents: list[DocumentListItem]
