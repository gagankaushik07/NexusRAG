from types import SimpleNamespace

import pytest

from app.services.embeddings.integration import (
    ChunkEmbeddingIntegrator,
    EmbeddedDocumentChunk,
)
from app.services.embeddings.models import EmbeddedChunk
from app.services.embeddings.validator import VectorValidator
from app.services.ingestion.chunking.models import DocumentChunk


class FakeEmbeddingEngine:
    def __init__(self, dimensions=3):
        self.config = SimpleNamespace(dimensions=dimensions)
        self.received_inputs = []

    def embed(self, inputs):
        self.received_inputs = inputs
        return [
            EmbeddedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                vector=(3.0, 4.0, 0.0),
                model_name="fake-model",
                dimensions=3,
            )
            for item in inputs
        ]


def make_chunk(chunk_id="chunk-1", document_id="doc-1", chunk_index=0):
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        source_section_index=1,
        page_number=2,
        text="Example document text for embedding.",
        token_count=7,
        start_char=0,
        end_char=37,
    )


def make_integrator(engine=None, validator=None):
    engine = engine or FakeEmbeddingEngine()
    validator = validator or VectorValidator(
        expected_dimensions=3,
        normalize=True,
    )
    return ChunkEmbeddingIntegrator(engine, validator)


def test_integrates_chunk_and_embedding():
    result = make_integrator().embed_chunks([make_chunk()])
    assert len(result) == 1
    assert isinstance(result[0], EmbeddedDocumentChunk)
    assert result[0].chunk.chunk_id == result[0].embedding.chunk_id


def test_preserves_original_chunk_metadata():
    chunk = make_chunk()
    result = make_integrator().embed_chunks([chunk])
    assert result[0].chunk == chunk
    assert result[0].chunk.page_number == 2
    assert result[0].chunk.source_section_index == 1
    assert result[0].chunk.start_char == 0
    assert result[0].chunk.end_char == 37


def test_passes_correct_text_to_embedding_engine():
    engine = FakeEmbeddingEngine()
    chunk = make_chunk()
    make_integrator(engine=engine).embed_chunks([chunk])
    assert engine.received_inputs[0].text == chunk.text


def test_validates_and_normalizes_embedding():
    result = make_integrator().embed_chunks([make_chunk()])
    assert result[0].embedding.vector == pytest.approx((0.6, 0.8, 0.0))


def test_handles_multiple_chunks():
    chunks = [
        make_chunk("chunk-1", chunk_index=0),
        make_chunk("chunk-2", chunk_index=1),
    ]
    result = make_integrator().embed_chunks(chunks)
    assert len(result) == 2
    assert [item.chunk.chunk_id for item in result] == [
        "chunk-1",
        "chunk-2",
    ]


def test_returns_empty_list_for_empty_input():
    assert make_integrator().embed_chunks([]) == []


def test_rejects_duplicate_chunk_ids():
    chunks = [make_chunk("duplicate"), make_chunk("duplicate")]
    with pytest.raises(ValueError, match="Duplicate"):
        make_integrator().embed_chunks(chunks)


def test_rejects_chunks_from_different_documents():
    chunks = [
        make_chunk("chunk-1", "doc-1"),
        make_chunk("chunk-2", "doc-2"),
    ]
    with pytest.raises(ValueError, match="same document"):
        make_integrator().embed_chunks(chunks)


def test_rejects_engine_validator_dimension_mismatch():
    engine = FakeEmbeddingEngine(dimensions=3)
    validator = VectorValidator(expected_dimensions=4)
    with pytest.raises(ValueError, match="dimensions differ"):
        make_integrator(engine=engine, validator=validator)


def test_embedded_document_chunk_rejects_mismatched_ids():
    chunk = make_chunk()
    embedding = EmbeddedChunk(
        chunk_id="different-id",
        document_id=chunk.document_id,
        vector=(1.0, 0.0, 0.0),
        model_name="fake-model",
        dimensions=3,
    )
    with pytest.raises(ValueError, match="IDs do not match"):
        EmbeddedDocumentChunk(chunk=chunk, embedding=embedding)
