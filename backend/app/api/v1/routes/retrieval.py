"""API endpoints for retrieval diagnostics."""

from __future__ import annotations

import time
from uuid import UUID

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from app.schemas.retrieval import (
    RerankedCandidate,
    RetrievalCandidate,
    RetrievalInspectRequest,
    RetrievalInspectResponse,
)
from app.services.retrieval_pipeline import RetrievalPipelineError
from app.services.retrieval_pipeline.service import (
    get_retrieval_pipeline,
)
from app.services.workspace_settings import resolve_top_k

router = APIRouter(prefix="/retrieval", tags=["Retrieval Diagnostics"])


@router.post("/inspect", response_model=RetrievalInspectResponse)
async def inspect_retrieval(
    request: RetrievalInspectRequest,
) -> RetrievalInspectResponse:
    """Inspect hybrid candidates and Cross-Encoder reranking."""

    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot contain only whitespace.",
        )

    if request.document_id is not None:
        try:
            UUID(request.document_id)
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid document ID.",
            ) from exc

    started = time.perf_counter()

    try:
        pipeline = get_retrieval_pipeline()
        top_k = resolve_top_k(
            request.top_k,
            "top_k" in request.model_fields_set,
        )

        candidates, reranked = await run_in_threadpool(
            pipeline.inspect,
            question,
            request.document_id,
            top_k,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RetrievalPipelineError as exc:
        raise HTTPException(
            status_code=500,
            detail="Retrieval inspection failed.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Retrieval inspection failed.",
        ) from exc

    elapsed_ms = (time.perf_counter() - started) * 1000

    candidate_items = [
        RetrievalCandidate(
            document_id=item.document_id,
            chunk_id=item.chunk_id,
            text=item.text,
            hybrid_rrf_score=item.score,
            hybrid_rank=index,
            chunk_index=item.chunk_index,
            page_number=item.page_number,
        )
        for index, item in enumerate(candidates, start=1)
    ]

    result_items = [
        RerankedCandidate(
            document_id=item.result.document_id,
            chunk_id=item.result.chunk_id,
            text=item.result.text,
            hybrid_rrf_score=item.retrieval_score,
            cross_encoder_score=item.rerank_score,
            original_hybrid_rank=item.original_rank,
            final_rank=index,
            chunk_index=item.result.chunk_index,
            page_number=item.result.page_number,
        )
        for index, item in enumerate(reranked, start=1)
    ]

    return RetrievalInspectResponse(
        question=question,
        document_id=request.document_id,
        retrieval_strategy="hybrid_dense_bm25_rrf_cross_encoder",
        candidate_limit=pipeline.config.candidate_limit,
        requested_top_k=top_k,
        candidate_count=len(candidate_items),
        reranked_count=len(result_items),
        execution_time_ms=round(elapsed_ms, 2),
        candidates=candidate_items,
        results=result_items,
    )
