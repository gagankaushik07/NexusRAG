"""Lazy Sentence Transformer model loading and device management."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.services.embeddings.config import EmbeddingConfig


class EmbeddingModelError(RuntimeError):
    """Raised when an embedding model cannot be loaded or used."""


@dataclass(frozen=True, slots=True)
class ModelInfo:
    model_name: str
    device: str
    dimensions: int
    max_sequence_length: int


class ModelManager:
    """Loads and caches a Sentence Transformer model on demand."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._info: ModelInfo | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_info(self) -> ModelInfo | None:
        return self._info

    def resolve_device(self) -> str:
        """Resolve the requested execution device."""
        if self.config.device != "auto":
            return self.config.device

        try:
            import torch
        except ImportError:
            return "cpu"

        if torch.cuda.is_available():
            return "cuda"

        if (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return "mps"

        return "cpu"

    def load(self) -> Any:
        """Load the model once and reuse it."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelError(
                "sentence-transformers is not installed."
            ) from exc

        device = self.resolve_device()

        kwargs: dict[str, Any] = {
            "device": device,
            "revision": self.config.model_revision,
            "local_files_only": self.config.local_files_only,
        }

        if self.config.cache_dir is not None:
            kwargs["cache_folder"] = str(self.config.cache_dir)

        try:
            model = SentenceTransformer(
                self.config.model_name,
                **kwargs,
            )
            model.max_seq_length = self.config.max_sequence_length
            dimensions = model.get_sentence_embedding_dimension()

            if dimensions != self.config.dimensions:
                raise EmbeddingModelError(
                    f"Expected {self.config.dimensions} dimensions, "
                    f"received {dimensions}."
                )

        except EmbeddingModelError:
            raise
        except Exception as exc:
            raise EmbeddingModelError(
                f"Could not load model: {exc}"
            ) from exc

        self._model = model
        self._info = ModelInfo(
            model_name=self.config.model_name,
            device=device,
            dimensions=dimensions,
            max_sequence_length=self.config.max_sequence_length,
        )

        return self._model

    def unload(self) -> None:
        """Release the cached model."""
        self._model = None
        self._info = None
