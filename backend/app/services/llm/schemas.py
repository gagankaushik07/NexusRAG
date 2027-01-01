"""Standard request and response schemas for LLM providers."""

from pydantic import BaseModel, Field


class GenerationRequest(BaseModel):
    """Input for language model generation."""

    question: str = Field(min_length=1)
    context: str = Field(min_length=1)
    system_instruction: str = (
        "Answer the question using only the supplied context. "
        "If the context does not contain the answer, say so. "
        "Do not invent facts."
    )
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=2048, ge=1)


class GenerationResponse(BaseModel):
    """Standardized language model output."""

    answer: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    latency_ms: float | None = None
