"""Orchestration of hybrid retrieval and neural reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.services.reranking.cross_encoder import (
    CrossEncoderReranker,
    RerankedResult,
)
from app.services.retrieval_pipeline.config import (
    RetrievalPipelineConfig,
)
from app.services.vector_store.hybrid_retrieval import (
    HybridRetrievalResult,
    QdrantHybridRetrievalService,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class RetrievalPipelineError(RuntimeError):
    """Raised when retrieval pipeline execution fails."""


@dataclass(frozen=True, slots=True)
class RetrievalPipelineResult:
    """A hybrid retrieval candidate with its neural reranking metadata."""

    result: HybridRetrievalResult
    rerank_score: float
    original_rank: int

    @property
    def retrieval_score(self) -> float:
        """Return the original hybrid retrieval score."""
        return self.result.score


class RetrievalPipeline:
    """Combine hybrid candidate retrieval with Cross-Encoder reranking."""

    def __init__(
        self,
        hybrid_retriever: QdrantHybridRetrievalService,
        reranker: CrossEncoderReranker,
        config: RetrievalPipelineConfig | None = None,
    ) -> None:
        if hybrid_retriever is None:
            raise ValueError("hybrid_retriever cannot be None.")

        if reranker is None:
            raise ValueError("reranker cannot be None.")

        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.config = config or RetrievalPipelineConfig()

    def search(
        self,
        query: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> list[RetrievalPipelineResult]:
        """Retrieve hybrid candidates and return neural-ranked results."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")

        if document_id is not None and (
            not isinstance(document_id, str) or not document_id.strip()
        ):
            raise ValueError("document_id must be a non-empty string or None.")

        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise TypeError("top_k must be an integer.")

            if top_k < 1:
                raise ValueError("top_k must be positive.")

            if top_k > self.config.candidate_limit:
                raise ValueError("top_k cannot exceed candidate_limit.")

        final_limit = top_k or self.config.top_k

        try:
            candidates = self.hybrid_retriever.search(
                query=query.strip(),
                limit=self.config.candidate_limit,
                document_id=document_id.strip() if document_id else None,
            )

            if not isinstance(candidates, list):
                raise RetrievalPipelineError("Hybrid retriever must return a list.")

            if not candidates:
                return []

            reranked: Sequence[RerankedResult] = self.reranker.rerank(
                query=query.strip(),
                candidates=candidates,
                top_k=final_limit,
            )

            results: list[RetrievalPipelineResult] = []

            for item in reranked:
                if not isinstance(item.result, HybridRetrievalResult):
                    raise RetrievalPipelineError(
                        "Reranker returned an unexpected candidate type."
                    )

                results.append(
                    RetrievalPipelineResult(
                        result=item.result,
                        rerank_score=item.score,
                        original_rank=item.original_rank,
                    )
                )

            return results

        except RetrievalPipelineError:
            raise
        except Exception as exc:
            raise RetrievalPipelineError(
                f"Retrieval pipeline execution failed: {exc}"
            ) from exc


    def inspect(
        self,
        query: str,
        document_id: str | None = None,
        top_k: int | None = None,
    ) -> tuple[list[HybridRetrievalResult], list[RetrievalPipelineResult]]:
        """Return hybrid candidates and their Cross-Encoder ranked results."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query cannot be empty.")

        if document_id is not None and (
            not isinstance(document_id, str) or not document_id.strip()
        ):
            raise ValueError("document_id must be a non-empty string or None.")

        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise TypeError("top_k must be an integer.")

            if top_k < 1:
                raise ValueError("top_k must be positive.")

            if top_k > self.config.candidate_limit:
                raise ValueError("top_k cannot exceed candidate_limit.")

        final_limit = top_k or self.config.top_k

        try:
            candidates = self.hybrid_retriever.search(
                query=query.strip(),
                limit=self.config.candidate_limit,
                document_id=document_id.strip() if document_id else None,
            )

            if not isinstance(candidates, list):
                raise RetrievalPipelineError(
                    "Hybrid retriever must return a list."
                )

            if not candidates:
                return [], []

            reranked: Sequence[RerankedResult] = self.reranker.rerank(
                query=query.strip(),
                candidates=candidates,
                top_k=final_limit,
            )

            results: list[RetrievalPipelineResult] = []

            for item in reranked:
                if not isinstance(item.result, HybridRetrievalResult):
                    raise RetrievalPipelineError(
                        "Reranker returned an unexpected candidate type."
                    )

                results.append(
                    RetrievalPipelineResult(
                        result=item.result,
                        rerank_score=item.score,
                        original_rank=item.original_rank,
                    )
                )

            return candidates, results

        except RetrievalPipelineError:
            raise
        except Exception as exc:
            raise RetrievalPipelineError(
                f"Retrieval inspection failed: {exc}"
            ) from exc
