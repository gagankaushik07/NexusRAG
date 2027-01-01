import time

from qdrant_client import QdrantClient

from app.core.config import settings
from app.db.qdrant_collections import CollectionManager
from app.services.embeddings.config import EmbeddingConfig
from app.services.embeddings.engine import EmbeddingEngine
from app.services.embeddings.model_manager import ModelManager
from app.services.vector_store.hybrid_retrieval import (
    QdrantHybridRetrievalService,
)
from app.services.vector_store.retrieval import QdrantRetrievalService

DOCUMENT_ID = "4181f58f-6ba0-428b-8f9f-cf244b6e9e6c"

QUESTIONS = [
    "What is Retrieval-Augmented Generation?",
    "What are the three stages of a RAG pipeline?",
    "What is the difference between Naive RAG and Advanced RAG?",
    "How is retrieval quality evaluated?",
    "What is hybrid retrieval?",
]


def main():
    client = QdrantClient(url=settings.qdrant_url)
    collection = settings.qdrant_collection

    initial_count = client.count(
        collection_name=collection,
        exact=True,
    ).count

    document_count = client.count(
        collection_name=collection,
        count_filter={
            "must": [
                {
                    "key": "document_id",
                    "match": {"value": DOCUMENT_ID},
                }
            ]
        },
        exact=True,
    ).count

    if document_count != 311:
        raise RuntimeError(
            f"Expected 311 document points, found {document_count}"
        )

    collection_manager = CollectionManager(
        client=client,
        collection_name=collection,
        vector_size=384,
    )

    embedding_config = EmbeddingConfig(device="cpu")
    model_manager = ModelManager(embedding_config)
    embedding_engine = EmbeddingEngine(model_manager)

    semantic = QdrantRetrievalService(
        client=client,
        embedding_engine=embedding_engine,
        collection_manager=collection_manager,
        collection_name=collection,
    )

    hybrid = QdrantHybridRetrievalService(
        client=client,
        embedding_engine=embedding_engine,
        collection_manager=collection_manager,
        collection_name=collection,
    )

    print("=" * 75)
    print("NEXUSRAG — REAL DOCUMENT RETRIEVAL EVALUATION")
    print("=" * 75)
    print(f"Collection points before test: {initial_count}")
    print(f"Research paper points: {document_count}")

    for question in QUESTIONS:
        print("\n" + "=" * 75)
        print("QUESTION:", question)
        print("=" * 75)

        for name, service in [
            ("SEMANTIC RETRIEVAL", semantic),
            ("HYBRID RETRIEVAL (DENSE + BM25 + RRF)", hybrid),
        ]:
            start = time.perf_counter()

            results = service.search(
                query=question,
                limit=3,
                document_id=DOCUMENT_ID,
            )

            elapsed = (time.perf_counter() - start) * 1000

            print(f"\n{name} | {elapsed:.2f} ms")
            print("-" * 65)

            if not results:
                print("No results returned.")
                continue

            for rank, result in enumerate(results, start=1):
                print(
                    f"\nRank: {rank}"
                    f" | Score: {result.score:.6f}"
                    f" | Chunk: {result.chunk_index}"
                    f" | Page: {result.page_number}"
                )
                print(f"Chunk ID: {result.chunk_id}")
                print("Text:", result.text[:700].replace("\n", " "))

                if result.document_id != DOCUMENT_ID:
                    raise RuntimeError(
                        "Document filter violation: foreign document returned"
                    )

    final_count = client.count(
        collection_name=collection,
        exact=True,
    ).count

    print("\n" + "=" * 75)
    print("DATA INTEGRITY CHECK")
    print("=" * 75)
    print(f"Points before: {initial_count}")
    print(f"Points after:  {final_count}")

    if initial_count != final_count:
        raise RuntimeError("Collection point count changed during test!")

    print("PASS: Qdrant point count remained unchanged.")
    print("PASS: All returned results belong to the target document.")

    client.close()


if __name__ == "__main__":
    main()
