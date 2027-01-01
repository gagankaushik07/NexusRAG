"""Neural reranking of retrieved document chunks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, TypeVar

from app.services.reranking.model_manager import (
    RerankerModelError,
    RerankerModelManager,
)

T = TypeVar("T")


class RerankingError(RuntimeError):
    """Raised when neural reranking fails."""


@dataclass(frozen=True, slots=True)
class RerankedResult:
    """A retrieval result paired with its neural relevance score."""

    result: Any
    score: float
    original_rank: int


class CrossEncoderReranker:
    """Rerank existing retrieval candidates using a Cross-Encoder."""

    def __init__(self, model_manager: RerankerModelManager) -> None:
        self.model_manager = model_manager
        self.config = model_manager.config

    def rerank(
        self,
        query: str,
        candidates: list[T],
        top_k: int | None = None,
    ) -> list[RerankedResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")

        if not isinstance(candidates, list):
            raise TypeError("candidates must be a list.")

        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise TypeError("top_k must be an integer.")
            if top_k < 1:
                raise ValueError("top_k must be positive.")

        if not candidates:
            return []

        texts: list[str] = []

        for index, candidate in enumerate(candidates):
            text = getattr(candidate, "text", None)

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Candidate at index {index} has invalid text."
                )

            texts.append(text.strip())

        pairs = [(query.strip(), text) for text in texts]

        try:
            model = self.model_manager.load()
            scores = model.predict(
                pairs,
                batch_size=self.config.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                apply_softmax=False,
            )
        except RerankerModelError:
            raise
        except Exception as exc:
            raise RerankingError(
                f"Cross-Encoder inference failed: {exc}"
            ) from exc

        if len(scores) != len(candidates):
            raise RerankingError(
                "Cross-Encoder returned an unexpected score count."
            )

        ranked: list[RerankedResult] = []

        for index, (candidate, raw_score) in enumerate(
            zip(candidates, scores, strict=True)
        ):
            score_value = getattr(raw_score, "item", None)
            score = float(score_value() if callable(score_value) else raw_score)

            if not math.isfinite(score):
                raise RerankingError(
                    f"Cross-Encoder returned a non-finite score "
                    f"at index {index}."
                )

            ranked.append(
                RerankedResult(
                    result=candidate,
                    score=score,
                    original_rank=index + 1,
                )
            )

        ranked.sort(key=lambda item: item.score, reverse=True)

        return ranked[:top_k] if top_k is not None else ranked
