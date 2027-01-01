"""Knowledge retrieval API."""

import json
import logging
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.schemas.query import (
    QueryRequest,
    QueryResponse,
    RetrievedSource,
)
from app.services.llm import GenerationRequest, get_llm_provider
from app.services.retrieval_pipeline.service import get_retrieval_pipeline
from app.services.workspace_settings import resolve_top_k

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Knowledge Retrieval"])


@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """Retrieve and rerank relevant document passages."""

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot contain only whitespace.",
        )

    document_id = request.document_id

    if document_id is not None:
        try:
            document_id = str(uuid.UUID(document_id))
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid document ID.",
            ) from exc

    try:
        pipeline = get_retrieval_pipeline()
        top_k = resolve_top_k(
            request.top_k,
            "top_k" in request.model_fields_set,
        )

        results = await run_in_threadpool(
            pipeline.search,
            question,
            document_id=document_id,
            top_k=top_k,
        )

        sources = []

        for item in results:
            result = item.result

            metadata_path = (
                settings.processed_dir / f"{result.document_id}.json"
            )

            filename = result.document_id

            if metadata_path.is_file():
                metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
                filename = metadata.get("filename", filename)

            sources.append(
                RetrievedSource(
                    document_id=result.document_id,
                    filename=filename,
                    chunk_id=result.chunk_id,
                    page_number=result.page_number,
                    chunk_index=result.chunk_index,
                    text=result.text,
                    score=item.rerank_score,
                    retrieval_score=item.retrieval_score,
                    original_rank=item.original_rank,
                )
            )

        answer = None
        provider_name = None
        model_name = None
        generation_latency_ms = None

        if sources:
            context = "\n\n".join(
                (
                    f"Source: {source.filename}\n"
                    f"Page: {source.page_number}\n"
                    f"Content: {source.text}"
                )
                for source in sources
            )

            llm = get_llm_provider()

            generation = await llm.generate(
                GenerationRequest(
                    question=question,
                    context=context,
                    temperature=settings.llm_temperature,
                )
            )

            answer = generation.answer
            provider_name = generation.provider
            model_name = generation.model
            generation_latency_ms = generation.latency_ms
        else:
            answer = "No relevant document passages were found."

        event = {
            "timestamp": datetime.now(UTC).isoformat(),
            "generation_latency_ms": generation_latency_ms,
            "retrieval_strategy": "hybrid_dense_bm25_rrf_cross_encoder",
            "total_results": len(sources),
            "provider": provider_name,
            "model": model_name,
        }
        event_path = settings.processed_dir / "query_events.jsonl"
        event_path.parent.mkdir(parents=True, exist_ok=True)
        with event_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")

        return QueryResponse(
            question=question,
            answer=answer,
            provider=provider_name,
            model=model_name,
            generation_latency_ms=generation_latency_ms,
            retrieval_strategy="hybrid_dense_bm25_rrf_cross_encoder",
            total_results=len(sources),
            sources=sources,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Knowledge retrieval failed.")
        raise HTTPException(
            status_code=500,
            detail="Knowledge retrieval failed.",
        ) from exc
