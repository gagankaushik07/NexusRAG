"""Model-compatible tokenization adapter using Hugging Face Tokenizers."""

from typing import Any, Protocol

from app.services.ingestion.chunking.config import ChunkingConfig
from app.services.ingestion.chunking.models import TokenizedText


class TokenizerLoadError(RuntimeError):
    """Raised when the configured tokenizer cannot be loaded."""


class TokenizationError(RuntimeError):
    """Raised when text cannot be tokenized."""


class TokenizerAdapter(Protocol):
    """Interface that allows different tokenizer implementations."""

    def _disable_padding_and_truncation(self) -> None:
        """Return all content tokens without automatic padding or truncation."""

        no_padding = getattr(self._tokenizer, "no_padding", None)
        if callable(no_padding):
            no_padding()

        no_truncation = getattr(self._tokenizer, "no_truncation", None)
        if callable(no_truncation):
            no_truncation()

    def encode(self, text: str) -> TokenizedText:
        """Encode text without adding model-specific special tokens."""

    def count_tokens(self, text: str) -> int:
        """Return the number of content tokens."""


class HuggingFaceTokenizer:
    """Fast tokenizer adapter backed by the Rust tokenizers library."""

    def __init__(
        self,
        config: ChunkingConfig,
        *,
        tokenizer: Any | None = None,
    ) -> None:
        self.model_name = config.tokenizer_name
        self.revision = config.tokenizer_revision

        if tokenizer is not None:
            self._tokenizer = tokenizer
            self._disable_padding_and_truncation()
            return

        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise TokenizerLoadError(
                "Install tokenizers using: "
                "python -m pip install -r requirements.txt"
            ) from exc

        kwargs: dict[str, Any] = {
            "revision": config.tokenizer_revision,
            "local_files_only": config.local_files_only,
        }

        if config.tokenizer_cache_dir is not None:
            kwargs["cache_dir"] = str(config.tokenizer_cache_dir)

        try:
            from huggingface_hub import hf_hub_download

            tokenizer_path = hf_hub_download(
                repo_id=config.tokenizer_name,
                filename="tokenizer.json",
                revision=config.tokenizer_revision,
                cache_dir=kwargs.get("cache_dir"),
                local_files_only=config.local_files_only,
            )

            self._tokenizer = Tokenizer.from_file(tokenizer_path)
            self._disable_padding_and_truncation()

        except Exception as exc:
            raise TokenizerLoadError(
                f"Could not load tokenizer '{config.tokenizer_name}' "
                f"at revision '{config.tokenizer_revision}': {exc}"
            ) from exc

    def _disable_padding_and_truncation(self) -> None:
        """Disable automatic padding and truncation.

        Preserve all content tokens and their original character offsets.
        """

        no_padding = getattr(self._tokenizer, "no_padding", None)
        if callable(no_padding):
            no_padding()

        no_truncation = getattr(self._tokenizer, "no_truncation", None)
        if callable(no_truncation):
            no_truncation()


    def encode(self, text: str) -> TokenizedText:
        """Tokenize text and retain original character offsets."""

        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be a string.")

        if not text:
            return TokenizedText(input_ids=(), offsets=())

        try:
            encoding = self._tokenizer.encode(
                text,
                add_special_tokens=False,
            )

            return TokenizedText(
                input_ids=tuple(encoding.ids),
                offsets=tuple(
                    (int(start), int(end))
                    for start, end in encoding.offsets
                ),
            )
        except Exception as exc:
            raise TokenizationError(
                f"Could not tokenize text using '{self.model_name}'."
            ) from exc

    def count_tokens(self, text: str) -> int:
        """Count content tokens without model-specific special tokens."""

        return self.encode(text).token_count
