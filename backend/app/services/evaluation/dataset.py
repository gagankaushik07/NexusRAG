"""Evaluation dataset models for NexusRAG."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class EvaluationQuery:
    """A query with human-labelled relevant chunk identifiers."""

    query_id: str
    query: str
    relevance: Mapping[str, int]

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("query_id cannot be empty.")

        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query cannot be empty.")

        if not isinstance(self.relevance, Mapping) or not self.relevance:
            raise ValueError("relevance cannot be empty.")

        if any(
            not isinstance(chunk_id, str) or not chunk_id.strip()
            for chunk_id in self.relevance
        ):
            raise ValueError("Relevance chunk IDs must be non-empty strings.")

        if any(
            isinstance(score, bool) or not isinstance(score, int) or score < 0
            for score in self.relevance.values()
        ):
            raise ValueError("Relevance scores must be non-negative integers.")

        if not any(self.relevance.values()):
            raise ValueError("At least one chunk must have positive relevance.")

        object.__setattr__(
            self,
            "relevance",
            MappingProxyType(dict(self.relevance)),
        )

    @property
    def relevant_chunk_ids(self) -> set[str]:
        """Return chunk IDs with positive relevance."""
        return {chunk_id for chunk_id, score in self.relevance.items() if score > 0}
