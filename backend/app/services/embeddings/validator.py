"""Validation and normalization utilities for embedding vectors."""

from __future__ import annotations

import math
from collections.abc import Sequence

from app.services.embeddings.models import EmbeddedChunk


class VectorValidationError(ValueError):
    """Raised when an embedding vector is invalid."""


class VectorValidator:
    """Validate and normalize embedding vectors."""

    def __init__(
        self,
        expected_dimensions: int = 384,
        normalize: bool = True,
        norm_tolerance: float = 1e-5,
    ) -> None:
        if (
            isinstance(expected_dimensions, bool)
            or not isinstance(expected_dimensions, int)
            or expected_dimensions <= 0
        ):
            raise ValueError("expected_dimensions must be a positive integer.")

        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a boolean.")

        if (
            isinstance(norm_tolerance, bool)
            or not isinstance(norm_tolerance, (int, float))
            or not math.isfinite(norm_tolerance)
            or norm_tolerance <= 0
        ):
            raise ValueError("norm_tolerance must be a positive finite number.")

        self.expected_dimensions = expected_dimensions
        self.normalize = normalize
        self.norm_tolerance = float(norm_tolerance)

    def validate(
        self,
        vector: Sequence[float],
    ) -> tuple[float, ...]:
        """Validate a vector and optionally L2-normalize it."""

        if isinstance(vector, (str, bytes)):
            raise VectorValidationError("Vector must be a numeric sequence.")

        try:
            values = tuple(float(value) for value in vector)
        except (TypeError, ValueError, OverflowError) as exc:
            raise VectorValidationError(
                "Vector contains non-numeric values."
            ) from exc

        if len(values) != self.expected_dimensions:
            raise VectorValidationError(
                f"Expected {self.expected_dimensions} dimensions, "
                f"received {len(values)}."
            )

        if not all(math.isfinite(value) for value in values):
            raise VectorValidationError(
                "Vector contains NaN or infinite values."
            )

        norm = math.sqrt(sum(value * value for value in values))

        if norm <= self.norm_tolerance:
            raise VectorValidationError("Zero or near-zero vectors are invalid.")

        if self.normalize:
            return tuple(value / norm for value in values)

        return values

    def validate_chunk(self, chunk: EmbeddedChunk) -> EmbeddedChunk:
        """Validate an embedded chunk and return a corrected copy."""

        if chunk.dimensions != self.expected_dimensions:
            raise VectorValidationError(
                f"Chunk declares {chunk.dimensions} dimensions; "
                f"expected {self.expected_dimensions}."
            )

        vector = self.validate(chunk.vector)

        return EmbeddedChunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            vector=vector,
            model_name=chunk.model_name,
            dimensions=self.expected_dimensions,
        )

    def validate_batch(
        self,
        chunks: Sequence[EmbeddedChunk],
    ) -> list[EmbeddedChunk]:
        """Validate a collection of embedded chunks."""

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise VectorValidationError(
                "Duplicate chunk IDs are not allowed."
            )

        if chunks:
            model_names = {chunk.model_name for chunk in chunks}

            if len(model_names) != 1:
                raise VectorValidationError(
                    "All vectors in a batch must use the same model."
                )

        return [self.validate_chunk(chunk) for chunk in chunks]
