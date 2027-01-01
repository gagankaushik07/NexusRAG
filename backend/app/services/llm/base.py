"""Provider-independent interface for language models."""

from abc import ABC, abstractmethod

from app.services.llm.schemas import (
    GenerationRequest,
    GenerationResponse,
)


class LLMProvider(ABC):
    """Contract that every NexusRAG LLM provider must implement."""

    @abstractmethod
    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        """Generate a response from the supplied prompt and context."""
        raise NotImplementedError

    @abstractmethod
    async def health_check(self) -> bool:
        """Check whether the provider is available."""
        raise NotImplementedError
