"""Live hybrid retrieval integration test against Docker Qdrant."""

from uuid import uuid4

from app.core.config import settings
from app.db.qdrant import qdrant_client
from app.db.qdrant_collections import CollectionManager
from app.services.embeddings import (
    EmbeddingConfig,
    EmbeddingEngine,
    ModelManager,
)
from app.services.embeddings.integration import ChunkEmbeddingIntegrator
from app.services.embeddings.validator import VectorValidator
from app.services.ingestion.chunking.models import DocumentChunk
from app.services.vector_store.deletion import QdrantDeletionService
from app.services.vector_store.hybrid_retrieval import (
    QdrantHybridRetrievalService,
)
from app.services.vector_store.persistence import QdrantPersistenceService


def build_chunks(document_id: str, texts: list[str]) -> list[DocumentChunk]:
    """Build valid temporary document chunks."""

    chunks = []

    for index, text in enumerate(texts):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{document_id}-chunk-{index}",
                document_id=document_id,
                chunk_index=index,
                source_section_index=1,
                page_number=index + 1,
                text=text,
                token_count=len(text.split()),
                start_char=0,
                end_char=len(text),
            )
        )

    return chunks


def main() -> None:
    manager = CollectionManager(
        client=qdrant_client,
        collection_name=settings.qdrant_collection,
        vector_size=384,
    )

    manager.validate_collection()

    initial_count = qdrant_client.count(
        collection_name=settings.qdrant_collection,
        exact=True,
    ).count

    if initial_count != 0:
        raise RuntimeError(
            f"Expected an empty collection, found {initial_count} points. "
            "Refusing to run the isolated integration test."
        )

    document_python = f"hybrid-python-{uuid4()}"
    document_database = f"hybrid-database-{uuid4()}"

    temporary_document_ids = [
        document_python,
        document_database,
    ]

    model_manager = ModelManager(
        config=EmbeddingConfig(device="cpu")
    )

    embedding_engine = EmbeddingEngine(model_manager)

    integrator = ChunkEmbeddingIntegrator(
        embedding_engine=embedding_engine,
        vector_validator=VectorValidator(expected_dimensions=384),
    )

    persistence = QdrantPersistenceService(
        client=qdrant_client,
        collection_manager=manager,
        collection_name=settings.qdrant_collection,
        batch_size=2,
    )

    hybrid = QdrantHybridRetrievalService(
        client=qdrant_client,
        embedding_engine=embedding_engine,
        collection_manager=manager,
        collection_name=settings.qdrant_collection,
        rrf_k=2,
        prefetch_limit=20,
    )

    deletion = QdrantDeletionService(
        client=qdrant_client,
        collection_manager=manager,
        collection_name=settings.qdrant_collection,
    )

    python_texts = [
        (
            "Python is a programming language used for software development, "
            "machine learning, automation, and data engineering."
        ),
        (
            "Python functions, classes, modules, and data structures "
            "are fundamental programming concepts."
        ),
    ]

    database_texts = [
        (
            "Relational database management systems use SQL queries, "
            "tables, indexes, and transactions to manage structured data."
        ),
        (
            "Database normalization reduces redundancy and improves "
            "the consistency of relational database systems."
        ),
    ]

    try:
        print("=" * 65)
        print("NEXUSRAG LIVE HYBRID RETRIEVAL TEST")
        print("=" * 65)

        python_chunks = build_chunks(document_python, python_texts)
        database_chunks = build_chunks(document_database, database_texts)

        print("\n[1] Generating real MiniLM embeddings...")

        embedded_python = integrator.embed_chunks(python_chunks)
        embedded_database = integrator.embed_chunks(database_chunks)

        print("Python embeddings:", len(embedded_python))
        print("Database embeddings:", len(embedded_database))

        print("\n[2] Persisting temporary vectors to Docker Qdrant...")

        python_result = persistence.persist(embedded_python)
        database_result = persistence.persist(embedded_database)

        print("Python points:", python_result.submitted_count)
        print("Database points:", database_result.submitted_count)
        print("Total inserted:", persistence.count_points())

        assert python_result.submitted_count == 2
        assert database_result.submitted_count == 2
        assert persistence.count_points() == 4

        print("\n[3] Ensuring production BM25 text index...")
        hybrid.ensure_text_index()
        print("BM25 index ready.")

        print("\n[4] Testing hybrid Python retrieval...")

        python_results = hybrid.search(
            query="Python programming language and software development",
            limit=5,
        )

        for rank, result in enumerate(python_results, start=1):
            print(
                f"{rank}. document={result.document_id} "
                f"score={result.score:.6f} "
                f"text={result.text[:100]}"
            )

        assert python_results, "Python hybrid search returned no results."
        assert python_results[0].document_id == document_python, (
            "Expected Python document to rank first."
        )

        print("\n[5] Testing document-level filtering...")

        filtered_results = hybrid.search(
            query="Python programming language",
            limit=5,
            document_id=document_database,
        )

        print("Filtered results:", len(filtered_results))

        assert all(
            result.document_id == document_database
            for result in filtered_results
        ), "Document filter returned a result from another document."

        print("\n[6] Testing database retrieval...")

        database_results = hybrid.search(
            query="SQL relational database transactions",
            limit=5,
        )

        for rank, result in enumerate(database_results, start=1):
            print(
                f"{rank}. document={result.document_id} "
                f"score={result.score:.6f} "
                f"text={result.text[:100]}"
            )

        assert database_results, "Database hybrid search returned no results."
        assert database_results[0].document_id == document_database, (
            "Expected database document to rank first."
        )

        print("\n[7] Verifying metadata...")
        first_result = python_results[0]

        assert first_result.chunk_id
        assert first_result.document_id == document_python
        assert first_result.text
        assert isinstance(first_result.score, float)

        print("Result metadata: PASSED")

        print("\nLIVE HYBRID RETRIEVAL: PASSED")

    finally:
        print("\n[8] Cleaning up temporary test documents...")

        for document_id in temporary_document_ids:
            deletion.delete_document(document_id)

        remaining_count = persistence.count_points()

        print("Remaining collection points:", remaining_count)

        if remaining_count != initial_count:
            raise RuntimeError(
                "Cleanup verification failed: "
                f"expected {initial_count}, found {remaining_count}."
            )

        print("Temporary data cleanup: PASSED")


if __name__ == "__main__":
    main()
