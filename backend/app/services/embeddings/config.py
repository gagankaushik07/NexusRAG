"""Configuration for the NexusRAG embedding engine."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Immutable configuration for text embedding generation."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_revision: str = "main"

    dimensions: int = 384
    batch_size: int = 32
    max_sequence_length: int = 256

    device: str = "auto"
    normalize_embeddings: bool = True

    local_files_only: bool = False
    cache_dir: Path | None = None

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if not self.model_revision.strip():
            raise ValueError("model_revision cannot be empty.")

        numeric_values = {
            "dimensions": self.dimensions,
            "batch_size": self.batch_size,
            "max_sequence_length": self.max_sequence_length,
        }

        for name, value in numeric_values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value < 1:
                raise ValueError(f"{name} must be greater than zero.")

        supported_devices = {"auto", "cpu", "cuda", "mps"}

        if self.device not in supported_devices:
            raise ValueError(
                f"device must be one of {sorted(supported_devices)}."
            )

        if not isinstance(self.normalize_embeddings, bool):
            raise TypeError("normalize_embeddings must be a boolean.")

        if not isinstance(self.local_files_only, bool):
            raise TypeError("local_files_only must be a boolean.")
