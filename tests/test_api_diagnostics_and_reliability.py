"""Tests for diagnostics, timeout handling, citation hardening, CORS, and stage telemetry."""

import asyncio
from pathlib import Path
from typing import Any, Dict, Generator, List
from unittest.mock import MagicMock, patch

from fastapi import status
from httpx import ASGITransport, AsyncClient
import numpy as np
import pytest

from backend.main import app, get_allowed_cors_origins
from backend.routers.query import get_query_service_instance, get_vector_store_instance
from backend.services.query import (
    QueryOllamaTimeoutError,
    QueryService,
    reset_query_service,
)
from backend.services.vector_store import VectorStoreService, reset_vector_store_service
from src.chunker import TextChunk
from src.embedder import Embedder
from src.rag_engine import (
    OllamaTimeoutError,
    RAGEngine,
    RAGEngineError,
    RetrievedSource,
    resolve_citations,
)


class _DummyEmbedder(Embedder):
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model_name = "dummy-embedder"
        self.normalize = True

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.zeros((1, self.dimension), dtype=np.float32)
        vec[0, 0] = 1.0
        return vec


@pytest.fixture(autouse=True)
def _clean_overrides() -> Generator[None, None, None]:
    reset_vector_store_service(purge_disk=True)
    reset_query_service()
    app.dependency_overrides.clear()
    yield
    reset_vector_store_service(purge_disk=True)
    reset_query_service()
    app.dependency_overrides.clear()


def test_resolve_citations_ignores_table_figure_and_page_brackets() -> None:
    """Non-source bracketed labels like [Table 1], [Figure 2], [Page 3] must not trigger citations."""
    sources = [
        RetrievedSource(
            source_id="Source 1",
            source="paper.pdf",
            page_number=1,
            chunk_id="paper.pdf_p1_c0",
            text="Text 1",
            score=0.9,
        ),
        RetrievedSource(
            source_id="Source 2",
            source="paper.pdf",
            page_number=2,
            chunk_id="paper.pdf_p2_c0",
            text="Text 2",
            score=0.8,
        ),
        RetrievedSource(
            source_id="Source 3",
            source="paper.pdf",
            page_number=3,
            chunk_id="paper.pdf_p3_c0",
            text="Text 3",
            score=0.7,
        ),
    ]
    answer = "As shown in [Table 1] and [Figure 2] on [Page 3], recall improved [Source 2]."
    cited = resolve_citations(answer, sources)
    assert [c.source_id for c in cited] == ["Source 2"]


def test_resolve_citations_supports_multiple_and_numeric_brackets() -> None:
    """Supports [Source 1, 2], [Source 1, Source 3], and [2]."""
    sources = [
        RetrievedSource("Source 1", "a.pdf", 1, "a_p1_c0", "t1", 0.9),
        RetrievedSource("Source 2", "a.pdf", 2, "a_p2_c0", "t2", 0.8),
        RetrievedSource("Source 3", "a.pdf", 3, "a_p3_c0", "t3", 0.7),
    ]
    cited = resolve_citations("Evidence from [Source 1, 3] and [2] as well as [Source 99].", sources)
    assert [c.source_id for c in cited] == ["Source 1", "Source 2", "Source 3"]


def test_rag_engine_timeout_raises_ollama_timeout_error() -> None:
    """RAGEngine translates TimeoutError from Ollama client into OllamaTimeoutError."""
    store = FAISSVectorStore_helper()
    emb = _DummyEmbedder(dimension=3)
    broken_client = MagicMock()
    broken_client.chat.side_effect = TimeoutError("Read operation timed out")

    engine = RAGEngine(
        vector_store=store,
        embedder=emb,
        client=broken_client,
        timeout=5.0,
    )
    with pytest.raises(OllamaTimeoutError, match="timed out"):
        engine.answer_question("What is RAG?")


def FAISSVectorStore_helper():
    from src.vector_store import FAISSVectorStore

    store = FAISSVectorStore(dimension=3)
    store.add_chunks(
        [TextChunk(text="RAG uses retrieval.", source="paper.pdf", page_number=1, chunk_id="paper.pdf_p1_c0")],
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )
    return store


def test_rag_engine_thinking_truncation_raises_when_default_budget_exhausted() -> None:
    """If content is empty and thinking is non-empty under default budget, raise RAGEngineError instead of leaking thoughts."""
    store = FAISSVectorStore_helper()
    emb = _DummyEmbedder(dimension=3)
    client = MagicMock()
    client.chat.return_value = MagicMock(
        message=MagicMock(content="", thinking="Internal reasoning monologue...")
    )
    engine = RAGEngine(vector_store=store, embedder=emb, client=client)
    with pytest.raises(RAGEngineError, match="token limit"):
        engine.answer_question("Summarize")


def test_api_query_returns_504_on_ollama_timeout(tmp_path: Path) -> None:
    """POST /api/query returns HTTP 504 Gateway Timeout on QueryOllamaTimeoutError."""
    svc = VectorStoreService(dimension=384, index_dir=tmp_path / "idx")
    chunk = TextChunk(text="Sample text", source="doc.pdf", page_number=1, chunk_id="doc.pdf_p1_c0")
    vec = np.zeros((1, 384), dtype=np.float32)
    vec[0, 0] = 1.0
    svc.add_document("doc.pdf", [chunk], vec)

    timeout_client = MagicMock()
    timeout_client.chat.side_effect = TimeoutError("timed out")
    query_service = QueryService(
        vector_store_service=svc,
        embedder=_DummyEmbedder(384),
        client=timeout_client,
        timeout=10.0,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/api/query", json={"question": "What is this?", "top_k": 1})
            assert resp.status_code == status.HTTP_504_GATEWAY_TIMEOUT
            assert "timed out" in resp.json()["detail"].lower()

    asyncio.run(_test())


def test_api_query_includes_stage_timings_and_request_id(tmp_path: Path) -> None:
    """POST /api/query includes request_id, processing_time_ms, and stage timings_ms."""
    svc = VectorStoreService(dimension=384, index_dir=tmp_path / "idx")
    chunk = TextChunk(text="Sample text", source="doc.pdf", page_number=1, chunk_id="doc.pdf_p1_c0")
    vec = np.zeros((1, 384), dtype=np.float32)
    vec[0, 0] = 1.0
    svc.add_document("doc.pdf", [chunk], vec)

    ok_client = MagicMock()
    ok_client.chat.return_value = MagicMock(
        message=MagicMock(content="Verified answer [Source 1].", thinking=""),
        total_duration=500_000_000,
        load_duration=10_000_000,
        prompt_eval_duration=100_000_000,
        eval_duration=350_000_000,
        prompt_eval_count=120,
        eval_count=20,
    )
    query_service = QueryService(
        vector_store_service=svc,
        embedder=_DummyEmbedder(384),
        client=ok_client,
    )
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/api/query", json={"question": "Summarize", "top_k": 1})
            assert resp.status_code == status.HTTP_200_OK
            data = resp.json()
            assert data["request_id"]
            assert isinstance(data["processing_time_ms"], float)
            assert "embedding_ms" in data["timings_ms"]
            assert "retrieval_ms" in data["timings_ms"]
            assert "ollama_roundtrip_ms" in data["timings_ms"]
            assert "citation_ms" in data["timings_ms"]
            assert "serialization_ms" in data["timings_ms"]

    asyncio.run(_test())


def test_api_diagnostics_endpoint(tmp_path: Path) -> None:
    """GET /api/diagnostics reports backend, vector store, and mocked Ollama diagnostics."""
    svc = VectorStoreService(dimension=384, index_dir=tmp_path / "idx")
    query_service = QueryService(vector_store_service=svc, embedder=_DummyEmbedder(384))
    app.dependency_overrides[get_vector_store_instance] = lambda: svc
    app.dependency_overrides[get_query_service_instance] = lambda: query_service

    mock_diag: Dict[str, Any] = {
        "ollama_host": "http://localhost:11434",
        "configured_model": "qwen3:4b",
        "ollama_reachable": True,
        "model_installed": True,
        "available_models": ["qwen3:4b"],
        "generation_tested": False,
        "generation_ok": None,
        "generation_latency_ms": None,
        "check_latency_ms": 12.5,
        "error": None,
    }

    async def _test() -> None:
        with patch.object(query_service, "get_diagnostics", return_value=mock_diag):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                resp = await client.get("/api/diagnostics")
                assert resp.status_code == status.HTTP_200_OK
                data = resp.json()
                assert data["backend_status"] == "healthy"
                assert data["chunk_size"] == 500
                assert data["chunk_overlap"] == 100
                assert data["ollama"]["ollama_reachable"] is True
                assert data["ollama"]["model_installed"] is True

    asyncio.run(_test())


def test_cors_origins_never_returns_wildcard(monkeypatch: pytest.MonkeyPatch) -> None:
    """CORS configuration strips wildcard '*' to stay safe with allow_credentials=True."""
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*, http://localhost:3000")
    origins = get_allowed_cors_origins()
    assert "*" not in origins
    assert origins == ["http://localhost:3000"]


def test_query_question_max_length_rejected() -> None:
    """Questions exceeding 2000 characters are rejected with 422."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/api/query", json={"question": "x" * 2001, "top_k": 3})
            assert resp.status_code == 422

    asyncio.run(_test())

