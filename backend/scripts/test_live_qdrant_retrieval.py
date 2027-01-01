"""Live semantic retrieval integration test against Docker Qdrant."""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

# Make the backend project root importable when running from scripts/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qdrant_client import QdrantClient

from app.core.config import settings
from app.db.qdrant_collections import CollectionManager
from app.services.embeddings import (
    ChunkEmbeddingIntegrator,
    EmbeddingConfig,
    EmbeddingEngine,
    ModelManager,
    VectorValidator,
)
from app.services.ingestion.chunking.models import DocumentChunk
from app.services.vector_store import (
    QdrantDeletionService,
    QdrantPersistenceService,
    QdrantRetrievalService,
)


def make_chunk(
    document_id: str,
    index: int,
    text: str,
) -> DocumentChunk:
    """Create a valid temporary document chunk."""

    return DocumentChunk(
        chunk_id=f"{document_id}-chunk-{index}",
        document_id=document_id,
        chunk_index=index,
        source_section_index=index + 1,
        page_number=index + 1,
        text=text,
        token_count=len(text.split()),
        start_char=0,
        end_char=len(text),
    )


def main() -> None:
    document_id = f"live-retrieval-test-{uuid4()}"
    collection_name = settings.qdrant_collection

    client = QdrantClient(
        url=settings.qdrant_url,
        timeout=30,
    )

    deletion = QdrantDeletionService(
        client=client,
        collection_name=collection_name,
    )

    inserted = False

    try:
        collection_manager = CollectionManager(
            client=client,
            collection_name=collection_name,
            vector_size=384,
        )

        collection_manager.validate_collection()

        print("=" * 65)
        print("NEXUSRAG — LIVE SEMANTIC RETRIEVAL TEST")
        print("=" * 65)

        initial_count = client.count(
            collection_name=collection_name,
            exact=True,
        ).count

        print(f"\nInitial collection points: {initial_count}")

        config = EmbeddingConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            dimensions=384,
            batch_size=16,
            max_sequence_length=256,
            device="cpu",
            normalize_embeddings=True,
        )

        model_manager = ModelManager(config)
        embedding_engine = EmbeddingEngine(model_manager)

        validator = VectorValidator(
            expected_dimensions=384,
            normalize=True,
        )

        integrator = ChunkEmbeddingIntegrator(
            embedding_engine=embedding_engine,
            vector_validator=validator,
        )

        retrieval = QdrantRetrievalService(
            client=client,
            embedding_engine=embedding_engine,
            collection_manager=collection_manager,
            collection_name=collection_name,
        )

        chunks = [
            make_chunk(
                document_id,
                0,
                (
                    "Python is a programming language used for software "
                    "development, scripting, automation, and data science. "
                    "Python supports functions, lists, dictionaries, "
                    "classes, and reusable modules."
                ),
            ),
            make_chunk(
                document_id,
                1,
                (
                    "Relational database management systems store structured "
                    "information in tables. SQL supports queries, joins, "
                    "indexes, and database transactions."
                ),
            ),
            make_chunk(
                document_id,
                2,
                (
                    "Astronomy studies stars, planets, galaxies, and the "
                    "universe. Telescopes help researchers observe distant "
                    "celestial objects."
                ),
            ),
        ]

        print("\nGenerating real embeddings...")
        embedded_chunks = integrator.embed_chunks(chunks)

        assert len(embedded_chunks) == 3
        assert all(
            len(item.embedding.vector) == 384
            for item in embedded_chunks
        )

        print(f"Generated embeddings: {len(embedded_chunks)}")
        print("Embedding dimensions: 384")

        persistence = QdrantPersistenceService(
            client=client,
            collection_manager=collection_manager,
            collection_name=collection_name,
            batch_size=2,
        )

        print("\nPersisting temporary vectors...")
        persistence_result = persistence.persist(embedded_chunks)
        inserted = True

        assert persistence_result.submitted_count == 3
        assert persistence_result.batch_count == 2

        print(f"Inserted points: {persistence_result.submitted_count}")
        print(f"Upsert batches: {persistence_result.batch_count}")

        print("\nRunning semantic query...")
        results = retrieval.search(
            query="Python programming language and software development",
            limit=3,
            document_id=document_id,
        )

        assert results, "Semantic retrieval returned no results."

        print("\nRetrieved results:")

        for rank, result in enumerate(results, start=1):
            print(
                f"\n{rank}. chunk_index={result.chunk_index}"
                f"\n   score={result.score:.4f}"
                f"\n   text={result.text[:160]}..."
            )

        assert results[0].chunk_index == 0, (
            "Expected the Python passage to rank first."
        )

        assert all(
            result.document_id == document_id
            for result in results
        )

        print("\nRunning document-filter verification...")

        filtered = retrieval.search(
            query="SQL database tables and transactions",
            limit=5,
            document_id=document_id,
        )

        assert filtered
        assert all(
            result.document_id == document_id
            for result in filtered
        )

        print("Document filtering: PASSED")

        print("\nLIVE SEMANTIC RETRIEVAL: PASSED")

    finally:
        if inserted:
            print("\nCleaning temporary test vectors...")

            deletion.delete_document(document_id)

            remaining = client.count(
                collection_name=collection_name,
                exact=True,
            ).count

            print("Temporary document cleanup completed.")
            print(f"Collection points after cleanup: {remaining}")

        client.close()


if __name__ == "__main__":
    main()
