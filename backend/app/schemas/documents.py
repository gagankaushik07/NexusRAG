from pydantic import BaseModel


class DocumentSectionSummary(BaseModel):
    section_index: int
    page_number: int | None = None
    character_count: int
    preview: str


class DocumentContentSection(BaseModel):
    section_index: int
    page_number: int | None = None
    text: str


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    section_count: int
    total_characters: int
    status: str
    sections: list[DocumentSectionSummary]


class DocumentDetailResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    created_at: str
    section_count: int
    total_characters: int
    status: str
    sections: list[DocumentContentSection]
