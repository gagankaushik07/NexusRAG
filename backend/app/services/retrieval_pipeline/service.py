"""Shared factory for NexusRAG hybrid retrieval."""

from functools import lru_cache

from app.db.qdrant import qdrant_client
from app.services.ingestion.orchestrator import (
    get_document_ingestion_orchestrator,
)
from app.services.vector_store import QdrantHybridRetrievalService


@lru_cache(maxsize=1)
def get_hybrid_retrieval_service() -> QdrantHybridRetrievalService:
    """Create and cache the shared hybrid retrieval service."""

    ingestion = get_document_ingestion_orchestrator()

    return QdrantHybridRetrievalService(
        client=qdrant_client,
        embedding_engine=ingestion.integrator.embedding_engine,
        collection_manager=ingestion.persistence.collection_manager,
        collection_name=ingestion.persistence.collection_name,
        rrf_k=2,
        prefetch_limit=20,
    )


from app.services.reranking import (
    CrossEncoderReranker,
    RerankerConfig,
    RerankerModelManager,
)
from app.services.retrieval_pipeline import RetrievalPipeline, RetrievalPipelineConfig


@lru_cache(maxsize=1)
def get_retrieval_pipeline() -> RetrievalPipeline:
    manager = RerankerModelManager(RerankerConfig())
    return RetrievalPipeline(
        hybrid_retriever=get_hybrid_retrieval_service(),
        reranker=CrossEncoderReranker(manager),
        config=RetrievalPipelineConfig(candidate_limit=20, top_k=5),
    )
