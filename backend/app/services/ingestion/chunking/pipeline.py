"""Cached chunking and quality-validation orchestration."""

from collections.abc import Sequence
from functools import lru_cache

from app.services.ingestion.chunking.config import ChunkingConfig
from app.services.ingestion.chunking.engine import (
    ChunkingError,
    IntelligentChunker,
)
from app.services.ingestion.chunking.models import DocumentChunk
from app.services.ingestion.chunking.tokenizer import HuggingFaceTokenizer
from app.services.ingestion.chunking.validators import (
    ChunkQualityReport,
    validate_chunks,
)
from app.services.ingestion.parser import ExtractedSection


@lru_cache(maxsize=1)
def get_chunking_components():
    """Load and reuse the configured tokenizer and chunking engine."""

    config = ChunkingConfig()
    tokenizer = HuggingFaceTokenizer(config)
    chunker = IntelligentChunker(
        config,
        tokenizer=tokenizer,
    )

    return config, tokenizer, chunker


def process_document_chunks(
    document_id: str,
    sections: Sequence[ExtractedSection],
) -> tuple[list[DocumentChunk], ChunkQualityReport]:
    """Chunk a parsed document and validate the resulting records."""

    config, tokenizer, chunker = get_chunking_components()

    chunks = chunker.chunk_document(document_id, sections)

    report = validate_chunks(
        document_id,
        sections,
        chunks,
        tokenizer,
        config,
    )

    if not report.is_valid:
        first_issues = "; ".join(
            issue.message for issue in report.issues[:5]
        )
        raise ChunkingError(
            f"Generated chunks failed quality validation: {first_issues}"
        )

    return chunks, report
