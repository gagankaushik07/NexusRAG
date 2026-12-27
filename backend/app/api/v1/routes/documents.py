import json
import re
import uuid
import zipfile
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.schemas.documents import (
    DocumentContentSection,
    DocumentDetailResponse,
    DocumentSectionSummary,
    DocumentUploadResponse,
)
from app.services.ingestion.parser import (
    SUPPORTED_EXTENSIONS,
    DocumentParseError,
    parse_document,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


def safe_filename(filename: str) -> str:
    # Treat Windows and Unix path separators as separators.
    filename = filename.replace("\\", "/")
    filename = PurePosixPath(filename).name
    filename = filename.replace("\x00", "")

    # Keep filenames readable but remove unsafe characters.
    filename = re.sub(r"[^A-Za-z0-9._() -]", "_", filename)
    filename = filename.strip(" .")

    if not filename or len(filename) > 200:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    return filename


def validate_file_content(extension: str, content: bytes) -> None:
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
    sections,
) -> dict:
    total_characters = sum(len(section.text) for section in sections)

    metadata = {
        "document_id": document_id,
        "filename": filename,
        "file_type": extension.lstrip("."),
        "file_size_bytes": len(content),
        "created_at": datetime.now(UTC).isoformat(),
        "section_count": len(sections),
        "total_characters": total_characters,
        "status": "parsed",
        "stored_filename": stored_path.name,
        "sections": [
            {
                "section_index": section.section_index,
                "page_number": section.page_number,
                "text": section.text,
            }
            for section in sections
        ],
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


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=201,
)
async def upload_document(file: Annotated[UploadFile, File()]):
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

    stored_path.write_bytes(content)

    try:
        sections = await run_in_threadpool(
            parse_document,
            stored_path,
        )

        metadata = await run_in_threadpool(
            save_extraction,
            document_id,
            filename,
            extension,
            content,
            stored_path,
            sections,
        )

    except DocumentParseError as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        stored_path.unlink(missing_ok=True)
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
        sections=summaries,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
)
def get_document(document_id: str):
    try:
        document_id = str(uuid.UUID(document_id))
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID.",
        ) from exc

    metadata_path = settings.processed_dir / f"{document_id}.json"

    if not metadata_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not read processed document metadata.",
        ) from exc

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
            DocumentContentSection(**section) for section in metadata["sections"]
        ],
    )
