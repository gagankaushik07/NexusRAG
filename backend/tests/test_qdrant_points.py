import pytest

from app.db.qdrant_points import QdrantPointMapper
from app.services.embeddings.integration import EmbeddedDocumentChunk
from app.services.embeddings.models import EmbeddedChunk
from app.services.ingestion.chunking.models import DocumentChunk


@pytest.fixture
def embedded_item():
    chunk = DocumentChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        chunk_index=0,
        source_section_index=1,
        page_number=1,
        text="Retrieval augmented generation combines retrieval and generation.",
        token_count=10,
        start_char=0,
        end_char=65,
    )

    embedding = EmbeddedChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        vector=tuple([0.05] * 384),
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
    )

    return EmbeddedDocumentChunk(
        chunk=chunk,
        embedding=embedding,
    )


def test_point_id_is_deterministic():
    first = QdrantPointMapper.point_id_for_chunk("doc-1", "chunk-1")
    second = QdrantPointMapper.point_id_for_chunk("doc-1", "chunk-1")

    assert first == second


def test_different_chunks_have_different_point_ids():
    first = QdrantPointMapper.point_id_for_chunk("doc-1", "chunk-1")
    second = QdrantPointMapper.point_id_for_chunk("doc-1", "chunk-2")

    assert first != second


def test_different_documents_have_different_point_ids():
    first = QdrantPointMapper.point_id_for_chunk("doc-1", "chunk-1")
    second = QdrantPointMapper.point_id_for_chunk("doc-2", "chunk-1")

    assert first != second


def test_point_id_is_valid_uuid():
    point_id = QdrantPointMapper.point_id_for_chunk("doc-1", "chunk-1")

    assert QdrantPointMapper.validate_point_id(point_id)


def test_invalid_point_id_is_rejected():
    assert not QdrantPointMapper.validate_point_id("invalid-id")


def test_empty_document_id_is_rejected():
    with pytest.raises(ValueError):
        QdrantPointMapper.point_id_for_chunk("", "chunk-1")


def test_empty_chunk_id_is_rejected():
    with pytest.raises(ValueError):
        QdrantPointMapper.point_id_for_chunk("doc-1", "")


def test_maps_embedded_chunk_to_qdrant_point(embedded_item):
    point = QdrantPointMapper.to_point(embedded_item)

    assert point.payload["document_id"] == "document-001"
    assert point.payload["chunk_id"] == "chunk-001"
    assert point.payload["chunk_index"] == 0
    assert point.payload["page_number"] == 1
    assert point.payload["text"].startswith("Retrieval augmented")
    assert len(point.vector) == 384


def test_payload_preserves_chunk_metadata(embedded_item):
    point = QdrantPointMapper.to_point(embedded_item)

    assert point.payload["source_section_index"] == 1
    assert point.payload["token_count"] == 10
    assert point.payload["start_char"] == 0
    assert point.payload["end_char"] == 65
    assert point.payload["schema_version"] == 1


def test_payload_preserves_embedding_metadata(embedded_item):
    point = QdrantPointMapper.to_point(embedded_item)

    assert (
        point.payload["embedding_model"]
        == "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert point.payload["embedding_dimensions"] == 384


def test_batch_mapping(embedded_item):
    points = QdrantPointMapper.to_points([embedded_item])

    assert len(points) == 1
    assert points[0].payload["chunk_id"] == "chunk-001"


def test_empty_batch_mapping():
    assert QdrantPointMapper.to_points([]) == []
