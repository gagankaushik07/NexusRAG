import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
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

    assert uploaded["status"] == "parsed"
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
