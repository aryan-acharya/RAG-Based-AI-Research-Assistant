"""Comprehensive unit, integration, and API tests for RAG Query API (Milestone 5.6).

Covers:
- POST /api/query endpoint validation (question, top_k, types).
- Grounded answer generation using mocked and isolated dependencies.
- Citation integrity, provenance preservation, and anti-fabrication guarantees.
- Graceful handling of empty vector store (0 indexed documents).
- Graceful handling of zero relevant retrieved passages.
- Upstream and downstream error handling (Ollama offline 503, model missing 503,
  embedding failure 500, vector search failure 500, generation failure 500).
- QueryService unit-level behavior, validation, and lifecycle.
- Optional live Ollama integration test (under RUN_LIVE_OLLAMA_TESTS=1).
"""

import faiss
import numpy as np

import asyncio
import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence
from unittest.mock import MagicMock, patch

from fastapi import status
from httpx import ASGITransport, AsyncClient
import pytest

from backend.main import app
from backend.routers.query import get_query_service_instance
from backend.schemas import CitationItem, QueryRequest, QueryResponse
from backend.services.query import (
    InvalidQueryError,
    QueryOllamaConnectionError,
    QueryOllamaModelNotFoundError,
    QueryService,
    QueryServiceError,
    get_query_service,
    reset_query_service,
)
from backend.services.vector_store import (
    VectorStoreService,
    get_vector_store_service,
    reset_vector_store_service,
)
from src.chunker import TextChunk
from src.embedder import Embedder
from src.rag_engine import (
    DEFAULT_MODEL_NAME,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    RAGEngineError,
    RAGResponse,
    RetrievedSource,
)


# ---------------------------------------------------------------------------
# Test Mocks & Helpers
# ---------------------------------------------------------------------------


class MockEmbedder(Embedder):
    """Fast, deterministic mock embedder avoiding PyTorch cold-start during tests."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model_name = "mock-embedder"
        self.normalize = True

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.zeros((1, self.dimension), dtype=np.float32)
        vec[0, 0] = 1.0
        return vec

    def embed_chunks(self, chunks: Sequence[TextChunk], batch_size: int = 32) -> np.ndarray:
        mat = np.zeros((len(chunks), self.dimension), dtype=np.float32)
        for i in range(len(chunks)):
            sim = float(max(0.1, 1.0 - (i * 0.1)))
            rem = float(np.sqrt(max(0.0, 1.0 - sim * sim)))
            mat[i, 0] = sim
            if self.dimension > 1:
                mat[i, 1] = rem
        return mat


class MockOllamaClient:
    """Mock Ollama client simulating LLM chat responses with call tracking."""

    def __init__(self, response_text: str = "Grounded response referencing [Source 1].") -> None:
        self.response_text = response_text
        self.chat_calls: List[Dict[str, Any]] = []

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
    ) -> Any:
        self.chat_calls.append({"model": model, "messages": messages, "options": options})
        mock_msg = MagicMock()
        mock_msg.content = self.response_text
        mock_resp = MagicMock()
        mock_resp.message = mock_msg
        return mock_resp


def _create_sample_chunks(filename: str = "quantum.pdf", count: int = 2) -> List[TextChunk]:
    """Helper creating synthetic TextChunks with valid metadata lineage."""
    chunks = []
    for i in range(count):
        chunks.append(
            TextChunk(
                text=f"Passage {i + 1} content discussing quantum properties for {filename}.",
                source=filename,
                page_number=i + 1,
                chunk_id=f"{filename}_p{i + 1}_c0",
                chunk_index=0,
                char_start=i * 100,
                char_end=(i + 1) * 100,
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_services() -> Generator[None, None, None]:
    """Ensures service singletons are cleared before and after each test."""
    reset_vector_store_service(purge_disk=True)
    reset_query_service()
    app.dependency_overrides.clear()
    yield
    reset_vector_store_service(purge_disk=True)
    reset_query_service()
    app.dependency_overrides.clear()


@pytest.fixture
def isolated_vector_store(tmp_path: Path) -> VectorStoreService:
    """Creates an isolated VectorStoreService with a temporary index directory."""
    index_dir = tmp_path / "faiss_index"
    index_dir.mkdir(parents=True, exist_ok=True)
    return VectorStoreService(dimension=384, index_dir=index_dir)


@pytest.fixture
def populated_vector_store(isolated_vector_store: VectorStoreService) -> VectorStoreService:
    """Populates the isolated vector store with 2 indexed chunks."""
    chunks = _create_sample_chunks("quantum_paper.pdf", 2)
    mock_emb = MockEmbedder(dimension=384)
    embeddings = mock_emb.embed_chunks(chunks)
    isolated_vector_store.add_document("quantum_paper.pdf", chunks, embeddings)
    return isolated_vector_store


# ---------------------------------------------------------------------------
# 1. API Success Tests (POST /api/query)
# ---------------------------------------------------------------------------


def test_api_query_success_with_single_citation(populated_vector_store: VectorStoreService) -> None:
    """Test successful RAG query returning grounded answer with a single verified citation."""
    mock_client = MockOllamaClient(
        response_text="Quantum properties dictate superposition behavior according to [Source 1]."
    )
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
        model_name="qwen3:4b",
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "What is superposition?", "top_k": 2},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()

            assert data["question"] == "What is superposition?"
            assert "superposition behavior" in data["answer"]
            assert data["model"] == "qwen3:4b"
            assert data["total_citations"] == 1
            assert len(data["citations"]) == 1
            assert data["total_retrieved"] == 2
            assert len(data["retrieved_chunks"]) == 2

            # Check citation lineage details
            citation = data["citations"][0]
            assert citation["source_id"] == "Source 1"
            assert citation["document"] == "quantum_paper.pdf"
            assert citation["source"] == "quantum_paper.pdf"
            assert citation["page_number"] == 1
            assert citation["chunk_id"] == "quantum_paper.pdf_p1_c0"
            assert citation["score"] > 0.0

            # Verify Ollama client was invoked exactly once with context
            assert len(mock_client.chat_calls) == 1
            prompt_content = mock_client.chat_calls[0]["messages"][1]["content"]
            assert "[Source 1]" in prompt_content
            assert "quantum_paper.pdf" in prompt_content

    asyncio.run(_test())


def test_api_query_success_with_multiple_citations(populated_vector_store: VectorStoreService) -> None:
    """Test RAG query where LLM cites multiple distinct retrieved sources."""
    mock_client = MockOllamaClient(
        response_text="Superposition is discussed in [Source 1], while entanglement appears in [Source 2]."
    )
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "Compare superposition and entanglement."},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()

            assert data["total_citations"] == 2
            assert len(data["citations"]) == 2
            assert data["citations"][0]["source_id"] == "Source 1"
            assert data["citations"][0]["page_number"] == 1
            assert data["citations"][1]["source_id"] == "Source 2"
            assert data["citations"][1]["page_number"] == 2

    asyncio.run(_test())


def test_api_query_default_top_k(populated_vector_store: VectorStoreService) -> None:
    """Test that omitting top_k defaults to 5 without errors."""
    mock_client = MockOllamaClient(response_text="Answer without explicit citations.")
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "General question without top_k parameter."},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_retrieved"] == 2  # Only 2 chunks exist in the store

    asyncio.run(_test())


# ---------------------------------------------------------------------------
# 2. Citation Integrity & Anti-Fabrication Tests
# ---------------------------------------------------------------------------


def test_api_query_fabricated_citation_filtered_out(populated_vector_store: VectorStoreService) -> None:
    """Test that fabricated citation references (e.g., [Source 99] or imaginary files) are rejected."""
    mock_client = MockOllamaClient(
        response_text=(
            "According to [Source 1], qubit states superposition. "
            "However [Source 99] and [invented_paper.pdf, Page 42] claim something else."
        )
    )
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "Test fabricated citations filtering."},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()

            # Only Source 1 is genuine; Source 99 and invented_paper.pdf must not appear in citations
            assert data["total_citations"] == 1
            assert len(data["citations"]) == 1
            assert data["citations"][0]["source_id"] == "Source 1"
            assert data["citations"][0]["document"] == "quantum_paper.pdf"

    asyncio.run(_test())


def test_api_query_no_citations_when_llm_cites_nothing(populated_vector_store: VectorStoreService) -> None:
    """Test response when LLM answers without referencing any bracketed sources."""
    mock_client = MockOllamaClient(
        response_text="The provided text discusses general quantum behavior without specific citations."
    )
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "General question."},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_citations"] == 0
            assert data["citations"] == []
            assert data["total_retrieved"] == 2

    asyncio.run(_test())


# ---------------------------------------------------------------------------
# 3. Empty Vector Store & Retrieval Zero Matches Tests
# ---------------------------------------------------------------------------


def test_api_query_empty_vector_store(isolated_vector_store: VectorStoreService) -> None:
    """Test querying an empty vector store returns HTTP 200 with grounded message and 0 citations."""
    mock_client = MockOllamaClient()
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=isolated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "What is quantum computing?"},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()

            assert "contains no indexed passages" in data["answer"]
            assert data["total_citations"] == 0
            assert data["citations"] == []
            assert data["total_retrieved"] == 0
            assert data["retrieved_chunks"] == []
            # Ollama LLM should not be called when vector store is empty
            assert len(mock_client.chat_calls) == 0

    asyncio.run(_test())


def test_api_query_zero_matching_chunks_retrieved(populated_vector_store: VectorStoreService) -> None:
    """Test querying when similarity search returns an empty list."""
    mock_client = MockOllamaClient()
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
    )
    # Simulate vector store returning 0 results
    populated_vector_store._vector_store.search = MagicMock(return_value=[])
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "Unrelated topic with no matches."},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()

            assert "No relevant document passages were found" in data["answer"]
            assert data["total_citations"] == 0
            assert data["citations"] == []
            assert data["total_retrieved"] == 0
            assert len(mock_client.chat_calls) == 0

    asyncio.run(_test())


# ---------------------------------------------------------------------------
# 4. Input Validation Tests (Empty, Whitespace, Invalid top_k)
# ---------------------------------------------------------------------------


def test_api_query_empty_question_rejected() -> None:
    """Test that an empty question string is rejected with HTTP 400 or HTTP 422."""
    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/query", json={"question": ""})
            assert response.status_code in (status.HTTP_400_BAD_REQUEST, status.HTTP_422_UNPROCESSABLE_ENTITY)

    asyncio.run(_test())


def test_api_query_whitespace_question_rejected() -> None:
    """Test that a whitespace-only question is rejected with HTTP 400 or HTTP 422."""
    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/query", json={"question": "    \t \n  "})
            assert response.status_code in (status.HTTP_400_BAD_REQUEST, status.HTTP_422_UNPROCESSABLE_ENTITY)

    asyncio.run(_test())


def test_api_query_missing_question_field_rejected() -> None:
    """Test that missing question field returns HTTP 422 Unprocessable Entity."""
    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/query", json={"top_k": 5})
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    asyncio.run(_test())


@pytest.mark.parametrize("invalid_top_k", [0, -1, -10, 101, 1000])
def test_api_query_invalid_top_k_rejected(invalid_top_k: int) -> None:
    """Test that top_k values outside [1, 100] are rejected with HTTP 400 or HTTP 422."""
    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "Valid question?", "top_k": invalid_top_k},
            )
            assert response.status_code in (status.HTTP_400_BAD_REQUEST, status.HTTP_422_UNPROCESSABLE_ENTITY)

    asyncio.run(_test())


# ---------------------------------------------------------------------------
# 5. Upstream & Downstream Error Handling Tests
# ---------------------------------------------------------------------------


def test_api_query_ollama_unavailable_returns_503(populated_vector_store: VectorStoreService) -> None:
    """Test that OllamaConnectionError produces HTTP 503 Service Unavailable."""
    mock_client = MagicMock()
    mock_client.chat.side_effect = ConnectionError("Connection refused to 127.0.0.1:11434")
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "What is quantum error correction?"},
            )
            assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            data = response.json()
            assert "Could not connect to the Ollama" in data["detail"]

    asyncio.run(_test())


def test_api_query_ollama_model_not_found_returns_503(populated_vector_store: VectorStoreService) -> None:
    """Test that OllamaModelNotFoundError produces HTTP 503 Service Unavailable."""
    mock_client = MagicMock()
    # Simulate Ollama 404 model not found error
    error = Exception("model 'qwen3:4b' not found, try pulling it first")
    setattr(error, "status_code", 404)
    mock_client.chat.side_effect = error
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
        model_name="qwen3:4b",
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "What is quantum error correction?"},
            )
            assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            data = response.json()
            assert "is not installed in Ollama" in data["detail"]

    asyncio.run(_test())


def test_api_query_embedding_failure_returns_500(populated_vector_store: VectorStoreService) -> None:
    """Test that a failure in query embedding produces HTTP 500 without leaking stack traces."""
    failing_embedder = MagicMock()
    failing_embedder.embed_query.side_effect = RuntimeError("Embedding model weights corrupt")
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=failing_embedder,
        client=MockOllamaClient(),
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "Will embedding fail?"},
            )
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            data = response.json()
            assert "internal error" in data["detail"].lower()
            # Verify internal stack trace is not exposed
            assert "weights corrupt" not in data["detail"]

    asyncio.run(_test())


def test_api_query_vector_search_failure_returns_500(populated_vector_store: VectorStoreService) -> None:
    """Test that a vector search failure produces HTTP 500."""
    mock_embedder = MockEmbedder(dimension=384)
    # Simulate FAISS index failure
    populated_vector_store._vector_store.search = MagicMock(side_effect=RuntimeError("FAISS index segfault"))
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=MockOllamaClient(),
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "FAISS search failure test."},
            )
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            data = response.json()
            assert "internal error" in data["detail"].lower()
            assert "segfault" not in data["detail"]

    asyncio.run(_test())


def test_api_query_llm_generation_failure_returns_500(populated_vector_store: VectorStoreService) -> None:
    """Test that unexpected LLM generation errors produce HTTP 500."""
    mock_client = MagicMock()
    mock_client.chat.side_effect = RuntimeError("CUDA out of memory on server")
    mock_embedder = MockEmbedder(dimension=384)
    query_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=mock_embedder,
        client=mock_client,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "Trigger generation failure."},
            )
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            data = response.json()
            assert "internal error" in data["detail"].lower()
            assert "CUDA" not in data["detail"]

    asyncio.run(_test())


# ---------------------------------------------------------------------------
# 6. Service-Level Unit Tests (QueryService)
# ---------------------------------------------------------------------------


def test_query_service_initialization_validation() -> None:
    """Test validation rules during QueryService instantiation."""
    with pytest.raises(ValueError, match="model_name must be a non-empty string"):
        QueryService(model_name="   ")

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        QueryService(top_k=0)

    with pytest.raises(ValueError, match="temperature must be a non-negative number"):
        QueryService(temperature=-0.5)


def test_query_service_direct_empty_question_raises_invalid_query_error(
    populated_vector_store: VectorStoreService,
) -> None:
    """Test that QueryService.query() directly raises InvalidQueryError on bad inputs."""
    service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=MockEmbedder(),
        client=MockOllamaClient(),
    )
    with pytest.raises(InvalidQueryError, match="cannot be empty"):
        service.query("   ")

    with pytest.raises(InvalidQueryError, match="must be a string"):
        service.query(123)  # type: ignore

    with pytest.raises(InvalidQueryError, match="top_k must be a positive integer"):
        service.query("Valid question?", top_k=0)


def test_query_service_singleton_lifecycle() -> None:
    """Test get_query_service and reset_query_service singleton management."""
    reset_query_service()
    s1 = get_query_service()
    s2 = get_query_service()
    assert s1 is s2

    reset_query_service()
    s3 = get_query_service()
    assert s3 is not s1
    reset_query_service()


# ---------------------------------------------------------------------------
# 7. Live Ollama Integration Test (Optional)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_OLLAMA_TESTS") != "1",
    reason="Live Ollama tests skipped unless RUN_LIVE_OLLAMA_TESTS=1 is set.",
)
def test_live_ollama_query_api_integration(populated_vector_store: VectorStoreService) -> None:
    """End-to-end integration test querying live local Ollama service."""
    reset_query_service()
    live_service = QueryService(
        vector_store_service=populated_vector_store,
        embedder=MockEmbedder(),
        model_name="qwen3:4b",
    )
    app.dependency_overrides[get_query_service_instance] = lambda: live_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/query",
                json={"question": "What is quantum superposition?", "top_k": 2},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert len(data["answer"]) > 0
            assert data["total_retrieved"] == 2

    asyncio.run(_test())
