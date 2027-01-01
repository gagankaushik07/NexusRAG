import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.api.v1.routes import documents as document_routes
from app.core.config import settings
from app.main import app
from app.services.ingestion.chunking import (
    ChunkingConfig,
    IntelligentChunker,
    TokenizedText,
    validate_chunks,
)
from app.services.ingestion.parser import DocumentParseError, parse_document

client = TestClient(app)


def test_parse_text_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("NexusRAG document ingestion test.", encoding="utf-8")

    sections = parse_document(path)

    assert len(sections) == 1
    assert sections[0].page_number is None
    assert "document ingestion" in sections[0].text


def test_parse_markdown_file(tmp_path):
    path = tmp_path / "sample.md"
    path.write_text(
        "# NexusRAG\n\nMarkdown parsing test.",
        encoding="utf-8",
    )

    sections = parse_document(path)

    assert len(sections) == 1
    assert "# NexusRAG" in sections[0].text


def test_parse_pdf_preserves_page_numbers(tmp_path):
    path = tmp_path / "sample.pdf"

    document = pymupdf.open()

    first = document.new_page()
    first.insert_text((72, 72), "NexusRAG page one.")

    second = document.new_page()
    second.insert_text((72, 72), "NexusRAG page two.")

    document.save(path)
    document.close()

    sections = parse_document(path)

    assert len(sections) == 2
    assert sections[0].page_number == 1
    assert sections[1].page_number == 2
    assert "page one" in sections[0].text
    assert "page two" in sections[1].text


def test_parse_docx(tmp_path):
    path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("NexusRAG DOCX paragraph.")

    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Knowledge"
    table.rows[0].cells[1].text = "Retrieval"

    document.save(path)

    sections = parse_document(path)

    assert len(sections) == 1
    assert "NexusRAG DOCX paragraph" in sections[0].text
    assert "Knowledge | Retrieval" in sections[0].text


def test_reject_unsupported_extension(tmp_path):
    path = tmp_path / "sample.exe"
    path.write_bytes(b"not an allowed document")

    with pytest.raises(
        DocumentParseError,
        match="Unsupported document extension",
    ):
        parse_document(path)




def fake_ingestion_orchestrator():
    from types import SimpleNamespace

    class FakeDeletion:
        def delete_document(self, document_id):
            return None

    class FakeOrchestrator:
        deletion = FakeDeletion()

        def ingest(self, document_id, chunks):
            return SimpleNamespace(
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                embedding_dimensions=384,
                persistence=SimpleNamespace(
                    submitted_count=len(chunks),
                    batch_count=1 if chunks else 0,
                ),
            )

    return FakeOrchestrator()


def test_upload_and_retrieve_text_document(tmp_path, monkeypatch):
    monkeypatch.setattr(
        settings,
        "upload_dir",
        tmp_path / "uploads",
    )
    monkeypatch.setattr(
        settings,
        "processed_dir",
        tmp_path / "processed",
    )

    monkeypatch.setattr(
        document_routes,
        "process_document_chunks",
        offline_process_document_chunks,
    )


    monkeypatch.setattr(
        document_routes,
        "get_document_ingestion_orchestrator",
        fake_ingestion_orchestrator,
    )
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "research.txt",
                b"NexusRAG upload and extraction test.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201

    uploaded = response.json()

    assert uploaded["status"] == "indexed"
    assert uploaded["filename"] == "research.txt"
    assert uploaded["total_characters"] > 0

    detail = client.get(f"/api/v1/documents/{uploaded['document_id']}")

    assert detail.status_code == 200
    assert "NexusRAG upload" in detail.json()["sections"][0]["text"]


def test_upload_rejects_unsupported_file():
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "malware.exe",
                b"not an executable parser input",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 415


class OfflineWordTokenizer:
    """Offline tokenizer for API integration tests."""

    def encode(self, text):
        import re

        matches = list(re.finditer(r"\S+", text))

        return TokenizedText(
            input_ids=tuple(range(1, len(matches) + 1)),
            offsets=tuple(
                (match.start(), match.end())
                for match in matches
            ),
        )

    def count_tokens(self, text):
        return self.encode(text).token_count


def test_upload_persists_validated_chunks_and_quality_report(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "upload_dir",
        tmp_path / "uploads",
    )
    monkeypatch.setattr(
        settings,
        "processed_dir",
        tmp_path / "processed",
    )

    def fake_process_document_chunks(document_id, sections):
        config = ChunkingConfig(
            max_tokens=16,
            overlap_tokens=3,
            min_tokens=4,
        )
        tokenizer = OfflineWordTokenizer()

        chunks = IntelligentChunker(
            config,
            tokenizer=tokenizer,
        ).chunk_document(document_id, sections)

        report = validate_chunks(
            document_id,
            sections,
            chunks,
            tokenizer,
            config,
        )

        assert report.is_valid
        return chunks, report

    monkeypatch.setattr(
        document_routes,
        "process_document_chunks",
        fake_process_document_chunks,
    )


    monkeypatch.setattr(
        document_routes,
        "get_document_ingestion_orchestrator",
        fake_ingestion_orchestrator,
    )
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "chunked-research.txt",
                b"NexusRAG upload and extraction test.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201

    uploaded = response.json()
    document_id = uploaded["document_id"]

    assert uploaded["chunk_count"] == 1
    assert uploaded["chunk_quality"]["is_valid"] is True
    assert uploaded["chunk_quality"]["total_chunks"] == 1
    assert uploaded["status"] == "indexed"

    detail = client.get(f"/api/v1/documents/{document_id}")

    assert detail.status_code == 200
    assert detail.json()["chunk_count"] == 1
    assert detail.json()["chunk_quality"]["is_valid"] is True

    chunk_response = client.get(
        f"/api/v1/documents/{document_id}/chunks"
    )

    assert chunk_response.status_code == 200

    chunk_data = chunk_response.json()

    assert chunk_data["total_chunks"] == 1
    assert len(chunk_data["chunks"]) == 1
    assert chunk_data["chunks"][0]["document_id"] == document_id
    assert chunk_data["chunks"][0]["page_number"] is None
    assert (
        chunk_data["chunks"][0]["text"]
        == "NexusRAG upload and extraction test."
    )

    # Verify that data was persisted, not merely held in memory.
    metadata_path = settings.processed_dir / f"{document_id}.json"
    import json

    stored = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert stored["chunk_count"] == 1
    assert stored["chunking_status"] == "validated"
    assert len(stored["chunks"]) == 1
    assert stored["chunk_quality"]["is_valid"] is True


def offline_process_document_chunks(document_id, sections):
    """Run the real chunker with a deterministic offline tokenizer."""

    config = ChunkingConfig(
        max_tokens=16,
        overlap_tokens=3,
        min_tokens=4,
    )
    tokenizer = OfflineWordTokenizer()

    chunks = IntelligentChunker(
        config,
        tokenizer=tokenizer,
    ).chunk_document(document_id, sections)

    report = validate_chunks(
        document_id,
        sections,
        chunks,
        tokenizer,
        config,
    )

    assert report.is_valid
    return chunks, report


def test_parse_two_column_pdf_preserves_column_reading_order(tmp_path):
    path = tmp_path / "two-column.pdf"

    document = pymupdf.open()
    page = document.new_page(width=612, height=792)

    page.insert_text((50, 80), "LEFT COLUMN FIRST PARAGRAPH")
    page.insert_text((50, 120), "LEFT COLUMN SECOND PARAGRAPH")

    page.insert_text((320, 80), "RIGHT COLUMN FIRST PARAGRAPH")
    page.insert_text((320, 120), "RIGHT COLUMN SECOND PARAGRAPH")

    document.save(path)
    document.close()

    sections = parse_document(path)

    assert len(sections) == 1

    text = sections[0].text

    left_first = text.index("LEFT COLUMN FIRST PARAGRAPH")
    left_second = text.index("LEFT COLUMN SECOND PARAGRAPH")
    right_first = text.index("RIGHT COLUMN FIRST PARAGRAPH")
    right_second = text.index("RIGHT COLUMN SECOND PARAGRAPH")

    assert left_first < left_second < right_first < right_second
