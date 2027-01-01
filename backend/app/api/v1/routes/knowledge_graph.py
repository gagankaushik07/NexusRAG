"""Knowledge graph API routes."""

from fastapi import APIRouter, HTTPException

from app.schemas.knowledge_graph import (
    GraphExtractionRequest,
    GraphExtractionResponse,
    KnowledgeGraphResponse,
)
from app.services.knowledge_graph.service import (
    extract_knowledge,
    get_knowledge_graph,
)

router = APIRouter(prefix="/knowledge-graph", tags=["Knowledge Graph"])


@router.get("/", response_model=KnowledgeGraphResponse)
async def read_knowledge_graph():
    """Return the currently extracted knowledge graph."""
    try:
        return get_knowledge_graph()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/extract", response_model=GraphExtractionResponse)
async def extract_knowledge_graph(request: GraphExtractionRequest):
    """Extract knowledge from the next batch of document chunks."""
    try:
        return await extract_knowledge(
            document_id=request.document_id,
            limit=request.limit,
            reprocess=request.reprocess,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
