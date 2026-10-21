"""Unit and integration tests for the RAG engine module."""

import os
from pathlib import Path
from typing import Any, List
from unittest.mock import MagicMock, patch

import numpy as np
import pymupdf
import pytest

from src.chunker import TextChunk, chunk_text
from src.embedder import Embedder
from src.pdf_loader import PDFPage, load_pdf
from src.rag_engine import (
    DEFAULT_MODEL_NAME,
    DEFAULT_SYSTEM_PROMPT,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    RAGEngine,
    RAGEngineError,
    RAGResponse,
    RetrievedSource,
    format_context_passages,
    resolve_citations,
)
from src.vector_store import FAISSVectorStore, SearchResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_sources() -> List[RetrievedSource]:
    """Provides sample RetrievedSource objects with distinct metadata."""
    return [
        RetrievedSource(
            source_id="Source 1",
            source="neural_nets.pdf",
            page_number=2,
            chunk_id="neural_nets.pdf_p2_c0",
            text="Backpropagation calculates gradients of the loss function with respect to weights.",
            score=0.88,
            chunk_index=0,
        ),
        RetrievedSource(
            source_id="Source 2",
            source="transformers.pdf",
            page_number=5,
            chunk_id="transformers.pdf_p5_c1",
            text="Self-attention allows the model to weigh the relevance of different tokens in a sequence.",
            score=0.76,
            chunk_index=1,
        ),
    ]


@pytest.fixture
def mock_embedder() -> MagicMock:
    """Provides a mocked Embedder returning a fixed 384-dimensional unit vector."""
    embedder = MagicMock(spec=Embedder)
    embedder.dimension = 384
    embedder.embed_query.return_value = np.ones((1, 384), dtype=np.float32) / np.sqrt(384)
    return embedder


@pytest.fixture
def populated_vector_store() -> FAISSVectorStore:
    """Provides a FAISSVectorStore populated with 2 sample chunks."""
    store = FAISSVectorStore(dimension=3)
    chunks = [
        TextChunk(
            text="First passage detailing quantum entanglement.",
            source="quantum.pdf",
            page_number=1,
            chunk_id="quantum.pdf_p1_c0",
            chunk_index=0,
        ),
        TextChunk(
            text="Second passage discussing quantum error correction codes.",
            source="quantum.pdf",
            page_number=4,
            chunk_id="quantum.pdf_p4_c1",
            chunk_index=1,
        ),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.add_chunks(chunks, embeddings)
    return store


@pytest.fixture
def mock_ollama_client() -> MagicMock:
    """Provides a mocked Ollama client with a simulated chat response."""
    client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.message.content = (
        "Quantum entanglement links particles regardless of distance [Source 1]."
    )
    client.chat.return_value = mock_resp
    return client


# ---------------------------------------------------------------------------
# Prompt Construction & Formatting Tests
# ---------------------------------------------------------------------------


def test_format_context_passages(sample_sources: List[RetrievedSource]):
    """Test formatting retrieved passages with labels, filenames, and page numbers."""
    formatted = format_context_passages(sample_sources)

    assert "[Source 1]" in formatted
    assert "File: neural_nets.pdf, Page 2" in formatted
    assert "Backpropagation calculates gradients" in formatted
    assert "[Source 2]" in formatted
    assert "File: transformers.pdf, Page 5" in formatted
    assert "Self-attention allows" in formatted


def test_format_context_passages_empty():
    """Test formatting when no sources are retrieved."""
    formatted = format_context_passages([])
    assert formatted == "No relevant context passages available."


def test_construct_prompt_structure(
    populated_vector_store: FAISSVectorStore,
    sample_sources: List[RetrievedSource],
):
    """Test building a grounded prompt containing passages and question."""
    mock_emb = MagicMock(spec=Embedder)
    mock_emb.dimension = 3
    engine = RAGEngine(vector_store=populated_vector_store, embedder=mock_emb)

    question = "How does backpropagation work?"
    prompt = engine.construct_prompt(question, sample_sources)

    assert "Context Passages:" in prompt
    assert "[Source 1]" in prompt
    assert "[Source 2]" in prompt
    assert f"Question: {question}" in prompt
    assert "Answer:" in prompt
    # Ensure alias build_prompt produces identical output
    assert engine.build_prompt(question, sample_sources) == prompt


# ---------------------------------------------------------------------------
# Metadata Preservation & Retrieval Tests
# ---------------------------------------------------------------------------


def test_retrieve_preserves_all_chunk_metadata(populated_vector_store: FAISSVectorStore):
    """Ensure retrieved sources preserve filename, 1-based page, chunk ID, text, and score."""
    mock_emb = MagicMock(spec=Embedder)
    mock_emb.dimension = 3
    mock_emb.embed_query.return_value = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    engine = RAGEngine(
        vector_store=populated_vector_store,
        embedder=mock_emb,
        top_k=2,
    )

    sources = engine.retrieve("quantum entanglement")
    assert len(sources) == 2

    first = sources[0]
    assert first.source_id == "Source 1"
    assert first.source == "quantum.pdf"
    assert first.page_number == 1
    assert first.chunk_id == "quantum.pdf_p1_c0"
    assert "quantum entanglement" in first.text
    assert isinstance(first.score, float)
    assert first.score > 0.99  # Exact match on [1, 0, 0]

    second = sources[1]
    assert second.source_id == "Source 2"
    assert second.source == "quantum.pdf"
    assert second.page_number == 4
    assert second.chunk_id == "quantum.pdf_p4_c1"
    assert "error correction" in second.text


# ---------------------------------------------------------------------------
# Question Validation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("invalid_q", ["", "   ", "\n\t"])
def test_answer_empty_question_raises_value_error(
    populated_vector_store: FAISSVectorStore,
    mock_embedder: MagicMock,
    invalid_q: str,
):
    """Test that empty or whitespace-only questions raise ValueError."""
    mock_embedder.dimension = 3
    engine = RAGEngine(vector_store=populated_vector_store, embedder=mock_embedder)

    with pytest.raises(ValueError, match="cannot be empty"):
        engine.answer_question(invalid_q)


@pytest.mark.parametrize("invalid_type", [None, 123, ["question"], {"q": "text"}])
def test_answer_non_string_question_raises_type_error(
    populated_vector_store: FAISSVectorStore,
    mock_embedder: MagicMock,
    invalid_type: Any,
):
    """Test that non-string question input raises TypeError."""
    mock_embedder.dimension = 3
    engine = RAGEngine(vector_store=populated_vector_store, embedder=mock_embedder)

    with pytest.raises(TypeError, match="must be a string"):
        engine.answer_question(invalid_type)


# ---------------------------------------------------------------------------
# Empty Vector Store & Zero Passage Handling
# ---------------------------------------------------------------------------


def test_empty_vector_store_handling(mock_embedder: MagicMock, mock_ollama_client: MagicMock):
    """Test that an empty vector store gracefully returns without calling Ollama."""
    empty_store = FAISSVectorStore(dimension=384)
    engine = RAGEngine(
        vector_store=empty_store,
        embedder=mock_embedder,
        client=mock_ollama_client,
    )

    response = engine.answer_question("What is machine learning?")

    assert isinstance(response, RAGResponse)
    assert "no indexed passages" in response.answer.lower()
    assert len(response.sources) == 0
    assert len(response.cited_sources) == 0
    # Ollama must NOT have been called
    mock_ollama_client.chat.assert_not_called()


def test_no_retrieved_passages_handling(
    populated_vector_store: FAISSVectorStore,
    mock_embedder: MagicMock,
    mock_ollama_client: MagicMock,
):
    """Test handling when vector store search returns an empty list."""
    mock_embedder.dimension = 3
    engine = RAGEngine(
        vector_store=populated_vector_store,
        embedder=mock_embedder,
        client=mock_ollama_client,
    )

    # Force search to return empty list
    with patch.object(populated_vector_store, "search", return_value=[]):
        response = engine.answer_question("Unrelated question?")

    assert isinstance(response, RAGResponse)
    assert "no relevant document passages were found" in response.answer.lower()
    assert len(response.sources) == 0
    mock_ollama_client.chat.assert_not_called()


# ---------------------------------------------------------------------------
# Ollama Error Handling Tests
# ---------------------------------------------------------------------------


def test_ollama_unavailable_raises_connection_error(
    populated_vector_store: FAISSVectorStore,
):
    """Test that connection failure to Ollama raises a beginner-friendly OllamaConnectionError."""
    mock_emb = MagicMock(spec=Embedder)
    mock_emb.dimension = 3
    mock_emb.embed_query.return_value = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    broken_client = MagicMock()
    broken_client.chat.side_effect = ConnectionError("Connection refused to 127.0.0.1:11434")

    engine = RAGEngine(
        vector_store=populated_vector_store,
        embedder=mock_emb,
        client=broken_client,
    )

    with pytest.raises(OllamaConnectionError) as exc_info:
        engine.answer_question("What is quantum computing?")

    assert "Could not connect to the Ollama service" in str(exc_info.value)
    assert "ollama serve" in str(exc_info.value)


def test_ollama_model_not_found_raises_model_not_found_error(
    populated_vector_store: FAISSVectorStore,
):
    """Test that missing model in Ollama raises a beginner-friendly OllamaModelNotFoundError."""
    mock_emb = MagicMock(spec=Embedder)
    mock_emb.dimension = 3
    mock_emb.embed_query.return_value = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # Simulate ollama.ResponseError with 404
    class FakeResponseError(Exception):
        def __init__(self, message: str, status_code: int = 404):
            super().__init__(message)
            self.status_code = status_code

    broken_client = MagicMock()
    broken_client.chat.side_effect = FakeResponseError("model 'qwen3:4b' not found", status_code=404)

    engine = RAGEngine(
        vector_store=populated_vector_store,
        embedder=mock_emb,
        model_name="qwen3:4b",
        client=broken_client,
    )

    with pytest.raises(OllamaModelNotFoundError) as exc_info:
        engine.answer_question("What is quantum computing?")

    assert "was not found in your Ollama installation" in str(exc_info.value)
    assert "ollama pull qwen3:4b" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Citation Lineage & Anti-Fabrication Tests
# ---------------------------------------------------------------------------


def test_citation_protection_against_model_fabrication(sample_sources: List[RetrievedSource]):
    """Verify that citations resolve strictly against genuine retrieved sources.

    Hallucinated citations like [Source 99] or invented document names
    must never be accepted as valid citations.
    """
    model_answer = (
        "Neural networks use backprop to compute gradients [Source 1]. "
        "Also, according to imaginary_paper.pdf on page 100 [Source 99], AI is conscious [Source 2]."
    )

    cited = resolve_citations(model_answer, sample_sources)

    # Only Source 1 and Source 2 exist in sample_sources
    assert len(cited) == 2
    assert cited[0].source_id == "Source 1"
    assert cited[0].source == "neural_nets.pdf"
    assert cited[0].page_number == 2
    assert cited[1].source_id == "Source 2"
    assert cited[1].source == "transformers.pdf"
    assert cited[1].page_number == 5

    # Fabricated Source 99 and imaginary_paper.pdf are completely ignored
    source_ids = [c.source_id for c in cited]
    assert "Source 99" not in source_ids


def test_retrieved_context_passed_to_generation_component(
    populated_vector_store: FAISSVectorStore,
    mock_ollama_client: MagicMock,
):
    """Verify that retrieved context passages are correctly included in the LLM chat message."""
    mock_emb = MagicMock(spec=Embedder)
    mock_emb.dimension = 3
    mock_emb.embed_query.return_value = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    engine = RAGEngine(
        vector_store=populated_vector_store,
        embedder=mock_emb,
        client=mock_ollama_client,
        top_k=1,
    )

    question = "Explain quantum entanglement"
    response = engine.answer_question(question)

    mock_ollama_client.chat.assert_called_once()
    call_kwargs = mock_ollama_client.chat.call_args[1]

    assert call_kwargs["model"] == "qwen3:4b"
    assert call_kwargs["options"]["temperature"] == 0.0

    messages = call_kwargs["messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "STRICT GROUNDING RULES" in messages[0]["content"]

    assert messages[1]["role"] == "user"
    user_prompt = messages[1]["content"]
    assert "quantum.pdf" in user_prompt
    assert "Page 1" in user_prompt
    assert "quantum entanglement" in user_prompt
    assert question in user_prompt

    assert response.model == "qwen3:4b"
    assert len(response.sources) == 1
    assert response.sources[0].source == "quantum.pdf"


def test_rag_response_serialization_and_lookup(sample_sources: List[RetrievedSource]):
    """Test RAGResponse.to_dict and get_source_by_id."""
    resp = RAGResponse(
        question="What is backpropagation?",
        answer="Backprop calculates gradients [Source 1].",
        sources=sample_sources,
        model="qwen3:4b",
    )

    # get_source_by_id
    src1 = resp.get_source_by_id("Source 1")
    assert src1 is not None
    assert src1.source == "neural_nets.pdf"

    src_missing = resp.get_source_by_id("Source 999")
    assert src_missing is None

    # Serialization
    d = resp.to_dict()
    assert d["question"] == "What is backpropagation?"
    assert d["model"] == "qwen3:4b"
    assert len(d["sources"]) == 2
    assert len(d["cited_sources"]) == 1
    assert d["cited_sources"][0]["source_id"] == "Source 1"


# ---------------------------------------------------------------------------
# End-to-End Pipeline Test (PDF -> Chunks -> Embeddings -> FAISS -> RAG -> Output)
# ---------------------------------------------------------------------------


def test_minimal_end_to_end_rag_pipeline(tmp_path: Path):
    """End-to-end integration test demonstrating the full research assistant pipeline.

    PDF pages -> text chunks -> embeddings -> FAISS retrieval -> RAG engine -> answer & sources.
    Uses a temporary PDF and deterministic vector space (no live network/Ollama required).
    """
    # 1. Create a controlled 2-page test PDF
    pdf_path = tmp_path / "research_test.pdf"
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (50, 72),
        "Photosynthesis converts light energy into chemical energy in green plants.",
    )

    page2 = doc.new_page()
    page2.insert_text(
        (50, 72),
        "Cellular respiration breaks down glucose to release energy in the form of ATP.",
    )

    doc.save(str(pdf_path))
    doc.close()

    # 2. Extract pages using PDF loader
    pages = load_pdf(pdf_path)
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2

    # 3. Chunk text with metadata preservation
    chunks = chunk_text(pages, chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 2
    assert chunks[0].source == "research_test.pdf"
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2

    # 4. Create deterministic 2D embeddings
    # Page 1 vector: [1, 0]; Page 2 vector: [0, 1]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    # 5. Index into FAISSVectorStore
    store = FAISSVectorStore(dimension=2)
    store.add_chunks(chunks, embeddings)
    assert store.total_chunks == 2

    # 6. Mock Embedder and Ollama LLM client
    mock_emb = MagicMock(spec=Embedder)
    mock_emb.dimension = 2
    # Query targets photosynthesis (Page 1) -> vector [1, 0]
    mock_emb.embed_query.return_value = np.array([1.0, 0.0], dtype=np.float32)

    mock_llm = MagicMock()
    mock_llm.chat.return_value = MagicMock(
        message=MagicMock(
            content=(
                "Photosynthesis is the process that converts light energy into chemical energy "
                "stored in plants [Source 1]."
            )
        )
    )

    # 7. Initialize RAGEngine and ask question
    engine = RAGEngine(
        vector_store=store,
        embedder=mock_emb,
        model_name="qwen3:4b",
        client=mock_llm,
        top_k=1,
    )

    response = engine.answer_question("How do plants produce chemical energy?")

    # 8. Assertions on generated response and citations
    assert isinstance(response, RAGResponse)
    assert "Photosynthesis" in response.answer
    assert len(response.sources) == 1

    top_source = response.sources[0]
    assert top_source.source_id == "Source 1"
    assert top_source.source == "research_test.pdf"
    assert top_source.page_number == 1
    assert top_source.chunk_id == "research_test.pdf_p1_c0"
    assert "Photosynthesis converts light" in top_source.text
    assert top_source.score > 0.99

    # Citation resolution
    assert len(response.cited_sources) == 1
    assert response.cited_sources[0].source_id == "Source 1"
    assert response.cited_sources[0].page_number == 1


# ---------------------------------------------------------------------------
# Optional Live Ollama Test
# ---------------------------------------------------------------------------


def _is_live_ollama_available() -> bool:
    """Helper to detect whether Ollama is running and has qwen3:4b available."""
    try:
        import ollama
        client = ollama.Client()
        models_resp = client.list()
        # Handle models attribute
        models = getattr(models_resp, "models", [])
        for m in models:
            m_name = getattr(m, "model", "")
            if "qwen3:4b" in m_name or "qwen3" in m_name:
                return True
        return False
    except Exception:
        return False


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_OLLAMA_TESTS") != "1" or not _is_live_ollama_available(),
    reason="Optional live Ollama test. Set RUN_LIVE_OLLAMA_TESTS=1 to execute live LLM inference.",
)
def test_live_ollama_generation_integration():
    """Optional live integration test querying the actual local Ollama qwen3:4b model."""
    store = FAISSVectorStore(dimension=3)
    chunk = TextChunk(
        text="The speed of light in vacuum is approximately 299,792 kilometers per second.",
        source="physics.pdf",
        page_number=14,
        chunk_id="physics.pdf_p14_c0",
    )
    store.add_chunks([chunk], np.array([[1.0, 0.0, 0.0]], dtype=np.float32))

    mock_emb = MagicMock(spec=Embedder)
    mock_emb.dimension = 3
    mock_emb.embed_query.return_value = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    engine = RAGEngine(
        vector_store=store,
        embedder=mock_emb,
        model_name="qwen3:4b",
        top_k=1,
        generation_options={"num_predict": 64},
    )

    response = engine.answer_question("What is the speed of light in a vacuum?")

    assert isinstance(response, RAGResponse)
    assert len(response.sources) == 1
    assert response.sources[0].source == "physics.pdf"
    assert response.sources[0].page_number == 14
    assert len(response.answer) > 0
    assert "299" in response.answer or "speed of light" in response.answer.lower()
