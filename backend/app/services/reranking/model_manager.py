"""Lazy loading and lifecycle management for the Cross-Encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.services.reranking.config import RerankerConfig


class RerankerModelError(RuntimeError):
    """Raised when a Cross-Encoder cannot be loaded or used."""


@dataclass(frozen=True, slots=True)
class RerankerModelInfo:
    model_name: str
    device: str
    max_length: int


class RerankerModelManager:
    """Load and cache a Cross-Encoder model on demand."""

    def __init__(self, config: RerankerConfig) -> None:
        self.config = config
        self._model: Any | None = None
        self._info: RerankerModelInfo | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_info(self) -> RerankerModelInfo | None:
        return self._info

    def load(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(
                self.config.model_name,
                device=self.config.device,
                revision=self.config.model_revision,
                local_files_only=self.config.local_files_only,
                max_length=self.config.max_length,
            )
        except Exception as exc:
            raise RerankerModelError(
                f"Could not load Cross-Encoder model "
                f"{self.config.model_name}: {exc}"
            ) from exc

        self._model = model
        self._info = RerankerModelInfo(
            model_name=self.config.model_name,
            device=self.config.device,
            max_length=self.config.max_length,
        )

        return self._model

    def unload(self) -> None:
        self._model = None
        self._info = None
