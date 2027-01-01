"""Factory for selecting the configured LLM provider."""

from functools import lru_cache

from app.core.config import settings
from app.services.llm.base import LLMProvider


@lru_cache(maxsize=1)
def get_llm_provider() -> LLMProvider:
    """Return the configured language model provider."""

    provider = settings.llm_provider.strip().lower()

    if provider == "gemini":
        from app.services.llm.providers.gemini import GeminiProvider

        return GeminiProvider()

    raise ValueError(
        f"Unsupported LLM provider: {provider}"
    )
