"""Tests for evidence-grounded knowledge graph relationship validation."""

from app.services.knowledge_graph.service import (
    ChunkExtraction,
    ExtractionEntity,
    ExtractionRelationship,
    _relationship_validation_stats,
    _valid_evidence,
)


def test_evidence_accepts_whitespace_normalized_pdf_text():
    chunk = "Yunfan Gao\n\n authored the survey."
    assert _valid_evidence(
        chunk,
        "Yunfan Gao authored the survey.",
    )


def test_evidence_rejects_paraphrased_text():
    chunk = "Yunfan Gao authored the survey."
    assert not _valid_evidence(
        chunk,
        "Yunfan Gao wrote the survey.",
    )


def test_relationship_validation_reports_rejection_reasons():
    chunk = {
        "text": "Alice works for Example University.",
    }
    result = ChunkExtraction(
        chunk_id="chunk-1",
        entities=[
            ExtractionEntity(name="Alice", type="person"),
            ExtractionEntity(name="Example University", type="organization"),
        ],
        relationships=[
            ExtractionRelationship(
                source="Alice",
                target="Example University",
                relation="works_for",
                evidence="Alice works for Example University.",
            ),
            ExtractionRelationship(
                source="Unknown Person",
                target="Example University",
                relation="works_for",
                evidence="Alice works for Example University.",
            ),
            ExtractionRelationship(
                source="Alice",
                target="Unknown Organization",
                relation="works_for",
                evidence="Alice works for Example University.",
            ),
            ExtractionRelationship(
                source="Alice",
                target="Alice",
                relation="knows",
                evidence="Alice works for Example University.",
            ),
            ExtractionRelationship(
                source="Alice",
                target="Example University",
                relation="",
                evidence="Alice works for Example University.",
            ),
            ExtractionRelationship(
                source="Alice",
                target="Example University",
                relation="works_for",
                evidence="Alice founded Example University.",
            ),
        ],
    )

    stats = _relationship_validation_stats(chunk, result)

    assert stats == {
        "accepted": 1,
        "missing_source": 1,
        "missing_target": 1,
        "self_reference": 1,
        "empty_relation": 1,
        "invalid_evidence": 1,
    }
