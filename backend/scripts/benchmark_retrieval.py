"""Reproducible dense, hybrid and reranked retrieval benchmark."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.db.qdrant import qdrant_client
from app.db.qdrant_collections import CollectionManager
from app.services.embeddings import EmbeddingConfig, EmbeddingEngine, ModelManager
from app.services.evaluation.research_rag_benchmark import (
    RESEARCH_DOCUMENT_ID,
    get_research_rag_benchmark,
)
from app.services.evaluation.runner import RetrievalBenchmarkRunner
from app.services.reranking.config import RerankerConfig
from app.services.reranking.cross_encoder import CrossEncoderReranker
from app.services.reranking.model_manager import RerankerModelManager
from app.services.retrieval_pipeline.config import RetrievalPipelineConfig
from app.services.retrieval_pipeline.pipeline import RetrievalPipeline
from app.services.vector_store.hybrid_retrieval import (
    QdrantHybridRetrievalService,
)
from app.services.vector_store.retrieval import QdrantRetrievalService

K = 5
CANDIDATE_LIMIT = 20


def serialize_result(result):
    """Convert benchmark dataclasses into JSON-compatible dictionaries."""
    return asdict(result)


def main() -> None:
    torch.set_num_threads(4)

    print("=" * 72)
    print("NEXUSRAG — RETRIEVAL EVALUATION BENCHMARK")
    print("=" * 72)

    dataset = get_research_rag_benchmark()

    if len(dataset) != 5:
        raise RuntimeError("Expected exactly five benchmark queries.")

    collection_manager = CollectionManager(
        client=qdrant_client,
        collection_name=settings.qdrant_collection,
        vector_size=384,
    )

    collection_manager.validate_collection()

    count = qdrant_client.count(
        collection_name=settings.qdrant_collection,
        count_filter=None,
        exact=True,
    ).count

    print(f"Collection: {settings.qdrant_collection}")
    print(f"Collection points: {count}")
    print(f"Research document: {RESEARCH_DOCUMENT_ID}")
    print(f"Queries: {len(dataset)}")
    print(f"K: {K}")
    print("Device: CPU")

    embedding_manager = ModelManager(
        EmbeddingConfig(
            device="cpu",
            dimensions=384,
            batch_size=32,
            max_sequence_length=256,
            normalize_embeddings=True,
            local_files_only=True,
        )
    )

    embedding_engine = EmbeddingEngine(embedding_manager)

    dense = QdrantRetrievalService(
        client=qdrant_client,
        embedding_engine=embedding_engine,
        collection_manager=collection_manager,
        collection_name=settings.qdrant_collection,
    )

    hybrid = QdrantHybridRetrievalService(
        client=qdrant_client,
        embedding_engine=embedding_engine,
        collection_manager=collection_manager,
        collection_name=settings.qdrant_collection,
        rrf_k=2,
        prefetch_limit=CANDIDATE_LIMIT,
    )

    reranker_manager = RerankerModelManager(
        RerankerConfig(
            device="cpu",
            batch_size=8,
            max_length=512,
            local_files_only=True,
        )
    )

    reranker = CrossEncoderReranker(reranker_manager)

    pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
        config=RetrievalPipelineConfig(
            candidate_limit=CANDIDATE_LIMIT,
            top_k=K,
        ),
    )

    runner = RetrievalBenchmarkRunner(k=K)

    strategies = {
        "dense": lambda query, limit: dense.search(
            query=query,
            limit=limit,
            document_id=RESEARCH_DOCUMENT_ID,
        ),
        "hybrid": lambda query, limit: hybrid.search(
            query=query,
            limit=limit,
            document_id=RESEARCH_DOCUMENT_ID,
        ),
        "hybrid_reranked": lambda query, limit: pipeline.search(
            query=query,
            document_id=RESEARCH_DOCUMENT_ID,
            top_k=limit,
        ),
    }

    results = {}

    try:
        print("\\nWarming up retrieval strategies...")
        warmup_query = dataset[0].query

        for name, retrieve in strategies.items():
            print(f"  Warm-up: {name}")
            retrieve(warmup_query, K)

        print("\\nWarm-up completed. Starting measured benchmark...")

        for name, retrieve in strategies.items():
            print(f"\\nRunning strategy: {name}")

            start = perf_counter()
            benchmark = runner.evaluate(dataset, retrieve)
            total_seconds = perf_counter() - start

            results[name] = benchmark

            print(f"  Precision@{K}: {benchmark.precision_at_k:.4f}")
            print(f"  Recall@{K}:    {benchmark.recall_at_k:.4f}")
            print(f"  MRR:           {benchmark.mean_reciprocal_rank:.4f}")
            print(f"  NDCG@{K}:      {benchmark.ndcg_at_k:.4f}")
            print(f"  Avg latency:   {benchmark.average_latency_ms:.2f} ms")
            print(f"  Total time:    {total_seconds:.2f} seconds")

        print("\n" + "=" * 72)
        print("COMPARISON")
        print("=" * 72)

        for name, benchmark in results.items():
            print(
                f"{name:20} "
                f"P@5={benchmark.precision_at_k:.4f} "
                f"R@5={benchmark.recall_at_k:.4f} "
                f"MRR={benchmark.mean_reciprocal_rank:.4f} "
                f"NDCG@5={benchmark.ndcg_at_k:.4f} "
                f"Latency={benchmark.average_latency_ms:.2f}ms"
            )

        report = {
            "metadata": {
                "project": "NexusRAG",
                "created_at_utc": datetime.now(UTC).isoformat(),
                "collection": settings.qdrant_collection,
                "document_id": RESEARCH_DOCUMENT_ID,
                "query_count": len(dataset),
                "k": K,
                "candidate_limit": CANDIDATE_LIMIT,
                "embedding_model": embedding_manager.config.model_name,
                "embedding_dimensions": 384,
                "embedding_device": "cpu",
                "reranker_model": reranker_manager.config.model_name,
                "reranker_device": "cpu",
            },
            "results": {
                name: serialize_result(benchmark)
                for name, benchmark in results.items()
            },
        }

        report_dir = Path("reports")
        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / "retrieval_benchmark.json"
        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(f"\nJSON report saved: {report_path}")
        print("\nBENCHMARK COMPLETED")

    finally:
        reranker_manager.unload()
        embedding_manager.unload()


if __name__ == "__main__":
    main()
