"""Google Gemini implementation of the NexusRAG LLM interface."""

import logging
from time import perf_counter

from google import genai
from google.genai import types

from app.core.config import settings
from app.services.llm.base import LLMProvider
from app.services.llm.schemas import (
    GenerationRequest,
    GenerationResponse,
)

logger = logging.getLogger(__name__)


class GeminiProvider(LLMProvider):
    """Generate grounded responses using Google's Gemini API."""

    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")

        self.model = settings.gemini_model
        self.client = genai.Client(
            api_key=settings.gemini_api_key,
        )

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        """Generate an answer using the supplied document context."""

        prompt = (
            f"Question:\n{request.question}\n\n"
            f"Retrieved context:\n{request.context}"
        )

        config = types.GenerateContentConfig(
            system_instruction=request.system_instruction,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
        )

        start_time = perf_counter()

        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

        latency_ms = (perf_counter() - start_time) * 1000

        answer = response.text or ""

        if not answer.strip():
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        usage = response.usage_metadata

        return GenerationResponse(
            answer=answer.strip(),
            provider="gemini",
            model=self.model,
            input_tokens=(
                usage.prompt_token_count if usage else None
            ),
            output_tokens=(
                usage.candidates_token_count if usage else None
            ),
            finish_reason=(
                str(response.candidates[0].finish_reason)
                if response.candidates
                else None
            ),
            latency_ms=round(latency_ms, 2),
        )

    async def health_check(self) -> bool:
        """Check whether Gemini credentials are configured."""

        return bool(settings.gemini_api_key)
