"""Tests for NexusRAG chunking configuration and tokenizer foundation."""

from types import SimpleNamespace

import pytest

from app.services.ingestion.chunking import (
    ChunkingConfig,
    DocumentChunk,
    HuggingFaceTokenizer,
    TokenizationError,
    TokenizedText,
    build_chunk_id,
)


def test_default_chunking_configuration():
    config = ChunkingConfig()

    assert config.max_tokens == 128
    assert config.overlap_tokens == 20
    assert config.min_tokens == 40
    assert config.tokenizer_name == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": 0},
        {"min_tokens": 0},
        {"overlap_tokens": -1},
        {"max_tokens": 20, "overlap_tokens": 20},
        {"max_tokens": 20, "min_tokens": 21},
    ],
)
def test_invalid_chunking_configuration(kwargs):
    with pytest.raises(ValueError):
        ChunkingConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": 12.5},
        {"max_tokens": True},
        {"overlap_tokens": False},
    ],
)
def test_non_integer_configuration_raises_type_error(kwargs):
    with pytest.raises(TypeError):
        ChunkingConfig(**kwargs)


def test_tokenized_text_count_and_offsets():
    result = TokenizedText(
        input_ids=(101, 202, 303),
        offsets=((0, 5), (6, 10), (11, 15)),
    )

    assert result.token_count == 3
    assert result.offsets[1] == (6, 10)


def test_tokenized_text_rejects_mismatched_offsets():
    with pytest.raises(ValueError, match="equal lengths"):
        TokenizedText(
            input_ids=(101, 202),
            offsets=((0, 5),),
        )


def test_tokenized_text_rejects_invalid_offset():
    with pytest.raises(ValueError, match="Invalid token"):
        TokenizedText(
            input_ids=(101,),
            offsets=((5, 2),),
        )


def test_document_chunk_preserves_source_metadata():
    chunk = DocumentChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        chunk_index=0,
        source_section_index=2,
        page_number=5,
        text="Retrieval augmented generation.",
        token_count=6,
        start_char=0,
        end_char=32,
    )

    assert chunk.page_number == 5
    assert chunk.source_section_index == 2
    assert chunk.chunk_index == 0


def test_document_chunk_supports_missing_page_number():
    chunk = DocumentChunk(
        chunk_id="chunk-002",
        document_id="document-001",
        chunk_index=1,
        source_section_index=1,
        page_number=None,
        text="DOCX paragraph.",
        token_count=4,
        start_char=10,
        end_char=26,
    )

    assert chunk.page_number is None


def test_document_chunk_rejects_empty_text():
    with pytest.raises(ValueError, match="cannot be empty"):
        DocumentChunk(
            chunk_id="chunk-001",
            document_id="document-001",
            chunk_index=0,
            source_section_index=1,
            page_number=None,
            text="   ",
            token_count=1,
            start_char=0,
            end_char=3,
        )


def test_chunk_id_is_deterministic():
    first = build_chunk_id(
        "document-001", 1, 0, 0, 25, "NexusRAG chunk test."
    )
    second = build_chunk_id(
        "document-001", 1, 0, 0, 25, "NexusRAG chunk test."
    )

    assert first == second


def test_chunk_id_changes_when_content_changes():
    first = build_chunk_id(
        "document-001", 1, 0, 0, 20, "First version."
    )
    second = build_chunk_id(
        "document-001", 1, 0, 0, 20, "Second version."
    )

    assert first != second


class FakeTokenizer:
    """Small deterministic tokenizer for offline unit tests."""

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False

        if not text:
            return SimpleNamespace(ids=[], offsets=[])

        return SimpleNamespace(
            ids=[101, 202],
            offsets=[(0, 5), (6, len(text))],
        )


class BrokenTokenizer:
    def encode(self, text, add_special_tokens=True):
        raise RuntimeError("Simulated tokenizer failure")


def test_tokenizer_adapter_encoding():
    tokenizer = HuggingFaceTokenizer(
        ChunkingConfig(),
        tokenizer=FakeTokenizer(),
    )

    result = tokenizer.encode("Hello world")

    assert result.input_ids == (101, 202)
    assert result.offsets == ((0, 5), (6, 11))
    assert tokenizer.count_tokens("Hello world") == 2


def test_tokenizer_adapter_handles_empty_text():
    tokenizer = HuggingFaceTokenizer(
        ChunkingConfig(),
        tokenizer=FakeTokenizer(),
    )

    result = tokenizer.encode("")

    assert result.token_count == 0
    assert result.input_ids == ()


def test_tokenizer_adapter_reports_encoding_errors():
    tokenizer = HuggingFaceTokenizer(
        ChunkingConfig(),
        tokenizer=BrokenTokenizer(),
    )

    with pytest.raises(TokenizationError):
        tokenizer.encode("NexusRAG")


class ConfigurableFakeTokenizer(FakeTokenizer):
    def __init__(self):
        self.padding_disabled = False
        self.truncation_disabled = False

    def no_padding(self):
        self.padding_disabled = True

    def no_truncation(self):
        self.truncation_disabled = True


def test_tokenizer_adapter_disables_padding_and_truncation():
    fake = ConfigurableFakeTokenizer()

    tokenizer = HuggingFaceTokenizer(
        ChunkingConfig(),
        tokenizer=fake,
    )

    assert fake.padding_disabled is True
    assert fake.truncation_disabled is True
    assert tokenizer.count_tokens("Hello world") == 2
