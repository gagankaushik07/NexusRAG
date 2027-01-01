"""Configuration for the NexusRAG retrieval orchestration pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetrievalPipelineConfig:
    """Immutable settings for hybrid retrieval and neural reranking."""

    candidate_limit: int = 20
    top_k: int = 5

    def __post_init__(self) -> None:
        for name, value in {
            "candidate_limit": self.candidate_limit,
            "top_k": self.top_k,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")

            if value < 1:
                raise ValueError(f"{name} must be positive.")

        if self.top_k > self.candidate_limit:
            raise ValueError("top_k cannot exceed candidate_limit.")
