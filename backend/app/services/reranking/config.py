"""Configuration for neural cross-encoder reranking."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RerankerConfig:
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    model_revision: str = "main"
    device: str = "cpu"
    batch_size: int = 8
    max_length: int = 512
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if not self.model_revision.strip():
            raise ValueError("model_revision cannot be empty.")

        if self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be cpu, cuda, or mps.")

        for name, value in {
            "batch_size": self.batch_size,
            "max_length": self.max_length,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")

        if not isinstance(self.local_files_only, bool):
            raise TypeError("local_files_only must be a boolean.")
