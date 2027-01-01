"""Document upload, parsing, chunking and retrieval API."""

import json
import logging
import re
import uuid
import zipfile
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.schemas.documents import (
    ChunkQualitySummary,
    DocumentChunkContent,
    DocumentChunksResponse,
    DocumentContentSection,
    DocumentDetailResponse,
    DocumentListItem,
    DocumentListResponse,
    DocumentSectionSummary,
    DocumentUploadResponse,
)
from app.services.ingestion.chunking.models import DocumentChunk
from app.services.ingestion.chunking.pipeline import process_document_chunks
from app.services.ingestion.chunking.validators import ChunkQualityReport
from app.services.ingestion.orchestrator import (
    get_document_ingestion_orchestrator,
)
from app.services.ingestion.parser import (
    SUPPORTED_EXTENSIONS,
    DocumentParseError,
    ExtractedSection,
    parse_document,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


def safe_filename(filename: str) -> str:
    """Remove path components and unsafe filename characters."""

    filename = filename.replace("\\", "/")
    filename = PurePosixPath(filename).name
    filename = filename.replace("\x00", "")

    filename = re.sub(r"[^A-Za-z0-9._() -]", "_", filename)
    filename = filename.strip(" .")

    if not filename or len(filename) > 200:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    return filename


def validate_file_content(extension: str, content: bytes) -> None:
    """Perform basic format and content validation."""

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if extension == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=422,
                detail="The uploaded file does not have a valid PDF signature.",
            )

    elif extension == ".docx":
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                if "word/document.xml" not in archive.namelist():
                    raise HTTPException(
                        status_code=422,
                        detail="The uploaded DOCX file is invalid.",
                    )
        except zipfile.BadZipFile as exc:
            raise HTTPException(
                status_code=422,
                detail="The uploaded DOCX file is invalid.",
            ) from exc

    elif b"\x00" in content:
        raise HTTPException(
            status_code=422,
            detail="Binary content is not allowed for text files.",
        )


def save_extraction(
    document_id: str,
    filename: str,
    extension: str,
    content: bytes,
    stored_path: Path,
    sections: Sequence[ExtractedSection],
    chunks: Sequence[DocumentChunk],
    quality_report: ChunkQualityReport,
    ingestion_result,
) -> dict:
    """Persist parsed sections, validated chunks and quality metadata."""

    total_characters = sum(
        len(section.text) for section in sections
    )

    metadata = {
        "document_id": document_id,
        "filename": filename,
        "file_type": extension.lstrip("."),
        "file_size_bytes": len(content),
        "created_at": datetime.now(UTC).isoformat(),
        "section_count": len(sections),
        "total_characters": total_characters,
        "status": "indexed",
        "chunking_status": "validated",
        "embedding_status": "completed",
        "vector_status": "persisted",
        "embedding_model": ingestion_result.embedding_model,
        "embedding_dimensions": ingestion_result.embedding_dimensions,
        "indexed_chunk_count": ingestion_result.persistence.submitted_count,
        "vector_batch_count": ingestion_result.persistence.batch_count,
        "chunk_count": len(chunks),
        "stored_filename": stored_path.name,
        "sections": [
            {
                "section_index": section.section_index,
                "page_number": section.page_number,
                "text": section.text,
            }
            for section in sections
        ],
        "chunks": [
            asdict(chunk)
            for chunk in chunks
        ],
        "chunk_quality": quality_report.to_dict(),
    }

    settings.processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = settings.processed_dir / f"{document_id}.json"
    temporary_path = settings.processed_dir / f".{document_id}.tmp"

    try:
        temporary_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return metadata


def load_processed_document(document_id: str) -> dict:
    """Normalize an ID and load its processed metadata."""

    try:
        normalized_id = str(uuid.UUID(document_id))
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID.",
        ) from exc

    metadata_path = settings.processed_dir / f"{normalized_id}.json"

    if not metadata_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.exception("Could not read processed document %s", normalized_id)
        raise HTTPException(
            status_code=500,
            detail="Could not read processed document metadata.",
        ) from exc


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=201,
)
async def upload_document(file: Annotated[UploadFile, File()]):
    """Upload, parse, chunk, validate and persist a document."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    filename = safe_filename(file.filename)
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {extension or 'unknown'}",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024

    try:
        content = await file.read(max_bytes + 1)
    finally:
        await file.close()

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.max_upload_mb} MB limit.",
        )

    validate_file_content(extension, content)

    settings.upload_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    document_id = str(uuid.uuid4())
    stored_path = settings.upload_dir / f"{document_id}{extension}"
    metadata_path = settings.processed_dir / f"{document_id}.json"

    stored_path.write_bytes(content)

    ingestion_result = None
    orchestrator = None

    try:
        sections = await run_in_threadpool(
            parse_document,
            stored_path,
        )

        chunks, quality_report = await run_in_threadpool(
            process_document_chunks,
            document_id,
            sections,
        )

        # Embedding and Qdrant operations are synchronous/blocking.
        orchestrator = get_document_ingestion_orchestrator()

        ingestion_result = await run_in_threadpool(
            orchestrator.ingest,
            document_id,
            chunks,
        )

        # Metadata is committed only after successful vector persistence.
        metadata = await run_in_threadpool(
            save_extraction,
            document_id,
            filename,
            extension,
            content,
            stored_path,
            sections,
            chunks,
            quality_report,
            ingestion_result,
        )

    except DocumentParseError as exc:
        stored_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        # Compensate if vectors were persisted but metadata saving failed.
        if ingestion_result is not None and orchestrator is not None:
            try:
                await run_in_threadpool(
                    orchestrator.deletion.delete_document,
                    document_id,
                )
            except Exception:
                logger.exception(
                    "Vector rollback failed for document %s",
                    document_id,
                )

        stored_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)

        logger.exception("Document processing failed for %s", document_id)

        raise HTTPException(
            status_code=500,
            detail="Document processing failed.",
        ) from exc

    summaries = [
        DocumentSectionSummary(
            section_index=section.section_index,
            page_number=section.page_number,
            character_count=len(section.text),
            preview=section.text[:240],
        )
        for section in sections
    ]

    return DocumentUploadResponse(
        document_id=document_id,
        filename=metadata["filename"],
        file_type=metadata["file_type"],
        file_size_bytes=metadata["file_size_bytes"],
        section_count=metadata["section_count"],
        total_characters=metadata["total_characters"],
        status=metadata["status"],
        chunk_count=metadata["chunk_count"],
        chunk_quality=ChunkQualitySummary(**metadata["chunk_quality"]),
        sections=summaries,
        embedding_status=metadata.get("embedding_status"),
        vector_status=metadata.get("vector_status"),
        embedding_model=metadata.get("embedding_model"),
        embedding_dimensions=metadata.get("embedding_dimensions"),
        indexed_chunk_count=metadata.get("indexed_chunk_count"),
        vector_batch_count=metadata.get("vector_batch_count"),
    )


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunksResponse,
)
def get_document_chunks(
    document_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
):
    """Return a page of persisted chunks for a document."""

    metadata = load_processed_document(document_id)
    normalized_id = metadata["document_id"]
    records = metadata.get("chunks", [])

    page_records = records[offset:offset + limit]

    return DocumentChunksResponse(
        document_id=normalized_id,
        total_chunks=metadata.get("chunk_count", len(records)),
        offset=offset,
        limit=limit,
        chunks=[
            DocumentChunkContent(**record)
            for record in page_records
        ],
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
)
def get_document(document_id: str):
    """Retrieve original parsed content and chunk-quality metadata."""

    metadata = load_processed_document(document_id)

    return DocumentDetailResponse(
        document_id=metadata["document_id"],
        filename=metadata["filename"],
        file_type=metadata["file_type"],
        file_size_bytes=metadata["file_size_bytes"],
        created_at=metadata["created_at"],
        section_count=metadata["section_count"],
        total_characters=metadata["total_characters"],
        status=metadata["status"],
        sections=[
            DocumentContentSection(**section)
            for section in metadata["sections"]
        ],
        chunk_count=metadata.get("chunk_count", 0),
        chunk_quality=(
            ChunkQualitySummary(**metadata["chunk_quality"])
            if metadata.get("chunk_quality") is not None
            else None
        ),
    )


@router.get("/", response_model=DocumentListResponse)
def list_documents(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
):
    """Return paginated summaries of successfully processed documents."""

    processed_dir = settings.processed_dir
    if not processed_dir.is_dir():
        return DocumentListResponse(
            total=0,
            offset=offset,
            limit=limit,
            documents=[],
        )

    records = []

    for metadata_path in processed_dir.glob("*.json"):
        if metadata_path.name == "knowledge_graph.json":
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            records.append(metadata)
        except (OSError, json.JSONDecodeError):
            logger.warning(
                "Skipping unreadable document metadata: %s",
                metadata_path.name,
            )

    records.sort(
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )

    total = len(records)
    page = records[offset:offset + limit]

    return DocumentListResponse(
        total=total,
        offset=offset,
        limit=limit,
        documents=[
            DocumentListItem(
                document_id=item["document_id"],
                filename=item["filename"],
                file_type=item["file_type"],
                file_size_bytes=item["file_size_bytes"],
                created_at=item["created_at"],
                section_count=item["section_count"],
                total_characters=item["total_characters"],
                status=item["status"],
                chunk_count=item.get("chunk_count", 0),
                embedding_status=item.get("embedding_status"),
                vector_status=item.get("vector_status"),
            )
            for item in page
        ],
    )
