"""Tests for vector validation and normalization."""

import math

import pytest

from app.services.embeddings import (
    EmbeddedChunk,
    VectorValidationError,
    VectorValidator,
)


def make_chunk(
    chunk_id="chunk-1",
    model_name="test-model",
    dimensions=384,
    vector=None,
):
    if vector is None:
        vector = (1.0,) * dimensions

    return EmbeddedChunk(
        chunk_id=chunk_id,
        document_id="document-1",
        vector=tuple(vector),
        model_name=model_name,
        dimensions=dimensions,
    )


def test_validates_correct_dimension():
    validator = VectorValidator(expected_dimensions=3)

    result = validator.validate((1.0, 2.0, 3.0))

    assert len(result) == 3


def test_normalizes_vector_to_unit_length():
    validator = VectorValidator(expected_dimensions=3)

    result = validator.validate((3.0, 4.0, 0.0))

    norm = math.sqrt(sum(value * value for value in result))

    assert norm == pytest.approx(1.0)


def test_preserves_vector_when_normalization_disabled():
    validator = VectorValidator(
        expected_dimensions=3,
        normalize=False,
    )

    assert validator.validate((3.0, 4.0, 0.0)) == (3.0, 4.0, 0.0)


def test_rejects_wrong_dimensions():
    validator = VectorValidator(expected_dimensions=3)

    with pytest.raises(VectorValidationError, match="Expected 3 dimensions"):
        validator.validate((1.0, 2.0))


@pytest.mark.parametrize(
    "vector",
    [
        (1.0, float("nan"), 2.0),
        (1.0, float("inf"), 2.0),
        (1.0, float("-inf"), 2.0),
    ],
)
def test_rejects_non_finite_values(vector):
    validator = VectorValidator(expected_dimensions=3)

    with pytest.raises(VectorValidationError, match="NaN or infinite"):
        validator.validate(vector)


def test_rejects_zero_vector():
    validator = VectorValidator(expected_dimensions=3)

    with pytest.raises(VectorValidationError, match="Zero or near-zero"):
        validator.validate((0.0, 0.0, 0.0))


def test_rejects_non_numeric_vector():
    validator = VectorValidator(expected_dimensions=3)

    with pytest.raises(VectorValidationError, match="non-numeric"):
        validator.validate((1.0, "invalid", 3.0))


def test_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        VectorValidator(expected_dimensions=0)

    with pytest.raises(TypeError):
        VectorValidator(normalize="yes")


def test_validates_embedded_chunk():
    validator = VectorValidator(expected_dimensions=384)

    result = validator.validate_chunk(make_chunk())

    assert result.chunk_id == "chunk-1"
    assert len(result.vector) == 384
    assert sum(value * value for value in result.vector) == pytest.approx(1.0)


def test_rejects_chunk_dimension_mismatch():
    validator = VectorValidator(expected_dimensions=384)

    with pytest.raises(VectorValidationError, match="declares"):
        validator.validate_chunk(make_chunk(dimensions=3))


def test_validates_batch():
    validator = VectorValidator(expected_dimensions=384)

    chunks = [
        make_chunk("chunk-1"),
        make_chunk("chunk-2"),
    ]

    result = validator.validate_batch(chunks)

    assert len(result) == 2


def test_rejects_duplicate_chunk_ids_in_batch():
    validator = VectorValidator(expected_dimensions=384)

    chunks = [
        make_chunk("chunk-1"),
        make_chunk("chunk-1"),
    ]

    with pytest.raises(VectorValidationError, match="Duplicate"):
        validator.validate_batch(chunks)


def test_rejects_mixed_models_in_batch():
    validator = VectorValidator(expected_dimensions=384)

    chunks = [
        make_chunk("chunk-1", model_name="model-a"),
        make_chunk("chunk-2", model_name="model-b"),
    ]

    with pytest.raises(VectorValidationError, match="same model"):
        validator.validate_batch(chunks)


def test_empty_batch_is_valid():
    validator = VectorValidator(expected_dimensions=384)

    assert validator.validate_batch([]) == []
