from uuid import NAMESPACE_URL, UUID, uuid5

from qdrant_client import models

from app.services.embeddings.integration import EmbeddedDocumentChunk


class QdrantPointMapper:
    """Maps embedded document chunks to deterministic Qdrant points."""

    SCHEMA_VERSION = 1
    ID_NAMESPACE = NAMESPACE_URL

    @classmethod
    def point_id_for_chunk(
        cls,
        document_id: str,
        chunk_id: str,
    ) -> str:
        if not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        if not chunk_id.strip():
            raise ValueError("chunk_id cannot be empty.")

        identity = f"nexusrag:{document_id}:{chunk_id}"
        return str(uuid5(cls.ID_NAMESPACE, identity))

    @classmethod
    def to_point(
        cls,
        item: EmbeddedDocumentChunk,
    ) -> models.PointStruct:
        chunk = item.chunk
        embedding = item.embedding

        if chunk.document_id != embedding.document_id:
            raise ValueError("Document IDs do not match.")

        if chunk.chunk_id != embedding.chunk_id:
            raise ValueError("Chunk IDs do not match.")

        if len(embedding.vector) != embedding.dimensions:
            raise ValueError("Embedding vector dimensions do not match.")

        point_id = cls.point_id_for_chunk(
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
        )

        payload = {
            "schema_version": cls.SCHEMA_VERSION,
            "document_id": chunk.document_id,
            "chunk_id": chunk.chunk_id,
            "chunk_index": chunk.chunk_index,
            "source_section_index": chunk.source_section_index,
            "page_number": chunk.page_number,
            "token_count": chunk.token_count,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "text": chunk.text,
            "embedding_model": embedding.model_name,
            "embedding_dimensions": embedding.dimensions,
        }

        return models.PointStruct(
            id=point_id,
            vector=list(embedding.vector),
            payload=payload,
        )

    @classmethod
    def to_points(
        cls,
        items: list[EmbeddedDocumentChunk],
    ) -> list[models.PointStruct]:
        points = [cls.to_point(item) for item in items]

        point_ids = [point.id for point in points]

        if len(point_ids) != len(set(point_ids)):
            raise ValueError("Duplicate Qdrant point IDs detected.")

        return points

    @classmethod
    def validate_point_id(cls, point_id: str) -> bool:
        try:
            UUID(point_id)
            return True
        except (ValueError, AttributeError, TypeError):
            return False
