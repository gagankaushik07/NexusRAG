"""Batch embedding generation engine."""

from __future__ import annotations

from app.services.embeddings.model_manager import (
    EmbeddingModelError,
    ModelManager,
)
from app.services.embeddings.models import (
    EmbeddedChunk,
    EmbeddingInput,
)


class EmbeddingEngine:
    """Generate vector embeddings for document chunks in batches."""

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self.config = model_manager.config

    def embed(
        self,
        inputs: list[EmbeddingInput],
    ) -> list[EmbeddedChunk]:
        """Generate embeddings for a collection of document chunks."""

        if not inputs:
            return []

        chunk_ids = [item.chunk_id for item in inputs]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Duplicate chunk IDs are not allowed.")

        model = self.model_manager.load()

        results: list[EmbeddedChunk] = []

        for start in range(0, len(inputs), self.config.batch_size):
            batch = inputs[start : start + self.config.batch_size]

            texts = [item.text for item in batch]

            try:
                vectors = model.encode(
                    texts,
                    batch_size=self.config.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=self.config.normalize_embeddings,
                )
            except Exception as exc:
                raise EmbeddingModelError(
                    f"Embedding batch failed: {exc}"
                ) from exc

            if len(vectors) != len(batch):
                raise EmbeddingModelError(
                    "Model returned an unexpected number of vectors."
                )

            for item, vector in zip(batch, vectors, strict=True):
                results.append(
                    EmbeddedChunk(
                        chunk_id=item.chunk_id,
                        document_id=item.document_id,
                        vector=tuple(float(value) for value in vector),
                        model_name=self.config.model_name,
                        dimensions=self.config.dimensions,
                    )
                )

        return results
