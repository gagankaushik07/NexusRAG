from typing import Any

from qdrant_client import QdrantClient, models

from app.core.config import settings


class CollectionConfigurationError(RuntimeError):
    """Raised when an existing Qdrant collection is incompatible."""


class CollectionManager:
    """Safely manages NexusRAG's Qdrant vector collection."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = settings.qdrant_collection,
        vector_size: int = 384,
    ) -> None:
        if not collection_name.strip():
            raise ValueError("Collection name cannot be empty.")

        if isinstance(vector_size, bool) or vector_size <= 0:
            raise ValueError("Vector size must be a positive integer.")

        self.client = client
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.distance = models.Distance.COSINE

    def collection_exists(self) -> bool:
        return self.client.collection_exists(self.collection_name)

    def ensure_collection(self) -> Any:
        """Create the collection if missing; never overwrite existing data."""

        if not self.collection_exists():
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=self.distance,
                ),
            )

        self.validate_collection()
        return self.get_collection_info()

    def validate_collection(self) -> None:
        """Verify the existing collection's vector configuration."""

        if not self.collection_exists():
            raise CollectionConfigurationError(
                f"Collection '{self.collection_name}' does not exist."
            )

        info = self.client.get_collection(self.collection_name)
        vectors = info.config.params.vectors

        if not isinstance(vectors, models.VectorParams):
            raise CollectionConfigurationError(
                "NexusRAG expects a single unnamed vector configuration."
            )

        if vectors.size != self.vector_size:
            raise CollectionConfigurationError(
                f"Dimension mismatch: expected {self.vector_size}, "
                f"found {vectors.size}."
            )

        if vectors.distance != self.distance:
            raise CollectionConfigurationError(
                f"Distance mismatch: expected {self.distance}, "
                f"found {vectors.distance}."
            )

    def get_collection_info(self) -> Any:
        """Return Qdrant's collection information."""

        if not self.collection_exists():
            raise CollectionConfigurationError(
                f"Collection '{self.collection_name}' does not exist."
            )

        return self.client.get_collection(self.collection_name)
