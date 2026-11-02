"""Automated tests for the Document Indexing and Semantic Search API (Milestone 5.5.2)."""

import asyncio
from pathlib import Path
from typing import Generator, List, Sequence
from unittest.mock import patch

from fastapi import status
from httpx import ASGITransport, AsyncClient
import numpy as np
import pymupdf
import pytest

from backend.main import app
from backend.routers.documents import get_embedder, get_uploads_dir, get_vector_store
from backend.services import (
    VectorStoreService,
    get_vector_store_service,
)
from backend.services.vector_store import reset_vector_store_service
from src.chunker import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP


class MockEmbedder:
    """Mock Embedder to avoid downloading SentenceTransformer weights during tests."""

    def __init__(
        self,
        dimension: int = 384,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.dimension = dimension
        self.model_name = model_name
        self.embed_query_called = False

    def embed_chunks(self, chunks: Sequence[object], batch_size: int = 32) -> np.ndarray:
        count = len(chunks)
        if count == 0:
            return np.empty((0, self.dimension), dtype=np.float32)
        rng = np.random.default_rng(seed=42)
        raw = rng.standard_normal((count, self.dimension)).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        return raw / norms

    def embed_query(self, query: str) -> np.ndarray:
        self.embed_query_called = True
        rng = np.random.default_rng(seed=abs(hash(query)) % (2**31))
        raw = rng.standard_normal((1, self.dimension)).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        return raw / norms


def _create_sample_pdf_file(file_path: Path, pages_text: List[str]) -> Path:
    """Helper to create a valid PDF file with specific text per page."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text.strip():
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text)
    doc.save(str(file_path))
    doc.close()
    return file_path


@pytest.fixture
def mock_embedder() -> MockEmbedder:
    """Provides a fresh MockEmbedder instance."""
    return MockEmbedder()


@pytest.fixture
def isolated_uploads_dir(tmp_path: Path, mock_embedder: MockEmbedder) -> Generator[Path, None, None]:
    """Provides an isolated uploads directory, clean vector store singleton, and mock embedder."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    reset_vector_store_service()
    app.dependency_overrides[get_uploads_dir] = lambda: uploads_dir
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_vector_store] = lambda: get_vector_store_service()

    yield uploads_dir

    app.dependency_overrides.clear()
    reset_vector_store_service()


# ============================================================================
# 1. Indexing Tests (POST /api/documents/{filename}/index)
# ============================================================================


def test_index_valid_document_success(isolated_uploads_dir: Path) -> None:
    """Test successfully indexing a valid multi-page PDF into the vector store."""
    p1 = "Attention is all you need for sequence modeling and deep representation learning."
    p2 = "Empirical validation demonstrates competitive performance on benchmark datasets."
    pdf_path = isolated_uploads_dir / "paper.pdf"
    _create_sample_pdf_file(pdf_path, [p1, p2])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/paper.pdf/index")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["filename"] == "paper.pdf"
            assert data["status"] == "indexed"
            assert data["total_pages"] == 2
            assert data["total_chunks"] >= 2
            assert data["embedding_dimension"] == 384
            assert "Successfully indexed 'paper.pdf'" in data["message"]

            # Confirm vector store status reflects this document
            service = get_vector_store_service()
            assert service.is_document_indexed("paper.pdf") is True
            assert service.total_documents == 1
            assert service.total_chunks == data["total_chunks"]

    asyncio.run(_test())


def test_index_document_not_found(isolated_uploads_dir: Path) -> None:
    """Test indexing a nonexistent PDF returns HTTP 404."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/nonexistent.pdf/index")
            assert response.status_code == status.HTTP_404_NOT_FOUND
            assert "Document 'nonexistent.pdf' not found" in response.json()["detail"]

    asyncio.run(_test())


def test_index_invalid_filename(isolated_uploads_dir: Path) -> None:
    """Test that path traversal attempts or non-PDF filenames return HTTP 400."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Path traversal
            response1 = await client.post("/api/documents/..escape.pdf/index")
            assert response1.status_code == status.HTTP_400_BAD_REQUEST
            assert "path traversal" in response1.json()["detail"]

            # Non-PDF file
            response2 = await client.post("/api/documents/paper.txt/index")
            assert response2.status_code == status.HTTP_400_BAD_REQUEST
            assert "only PDF files" in response2.json()["detail"]

    asyncio.run(_test())


def test_index_duplicate_indexing_rejected(isolated_uploads_dir: Path) -> None:
    """Test that attempting to index the same document a second time returns HTTP 409 Conflict."""
    pdf_path = isolated_uploads_dir / "duplicate_test.pdf"
    _create_sample_pdf_file(pdf_path, ["Unique content for duplication test."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # First indexing: 200 OK
            res1 = await client.post("/api/documents/duplicate_test.pdf/index")
            assert res1.status_code == status.HTTP_200_OK

            # Second indexing: 409 Conflict
            res2 = await client.post("/api/documents/duplicate_test.pdf/index")
            assert res2.status_code == status.HTTP_409_CONFLICT
            assert "already been indexed" in res2.json()["detail"]

    asyncio.run(_test())


def test_index_empty_pdf_rejected(isolated_uploads_dir: Path) -> None:
    """Test that a 0-byte empty PDF file is rejected with HTTP 400."""
    empty_pdf = isolated_uploads_dir / "zero_bytes.pdf"
    empty_pdf.write_bytes(b"")

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/zero_bytes.pdf/index")
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "Failed to extract text" in response.json()["detail"]

    asyncio.run(_test())


def test_index_unextractable_pdf_rejected(isolated_uploads_dir: Path) -> None:
    """Test that a PDF with blank pages (0 text) is rejected with HTTP 400."""
    blank_pdf = isolated_uploads_dir / "scanned.pdf"
    _create_sample_pdf_file(blank_pdf, ["", "   "])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/scanned.pdf/index")
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "contains no extractable text" in response.json()["detail"]

    asyncio.run(_test())


def test_index_custom_chunk_parameters(isolated_uploads_dir: Path) -> None:
    """Test indexing with custom chunk_size, chunk_overlap, and batch_size."""
    text = "Machine learning architectures are trained on large-scale text corpora. " * 8
    pdf_path = isolated_uploads_dir / "custom.pdf"
    _create_sample_pdf_file(pdf_path, [text])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/custom.pdf/index?chunk_size=300&chunk_overlap=50&batch_size=16"
            )
            assert response.status_code == status.HTTP_200_OK
            assert response.json()["status"] == "indexed"

    asyncio.run(_test())


def test_index_invalid_chunk_parameters(isolated_uploads_dir: Path) -> None:
    """Test that invalid chunk parameters (chunk_overlap >= chunk_size) return HTTP 400."""
    pdf_path = isolated_uploads_dir / "valid.pdf"
    _create_sample_pdf_file(pdf_path, ["Valid content for test."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/valid.pdf/index?chunk_size=200&chunk_overlap=200"
            )
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "strictly less than chunk_size" in response.json()["detail"]

    asyncio.run(_test())


def test_index_embedding_generation_failure(isolated_uploads_dir: Path) -> None:
    """Test that embedding generation failure triggers HTTP 500 without corrupting vector store."""
    pdf_path = isolated_uploads_dir / "fail_embed.pdf"
    _create_sample_pdf_file(pdf_path, ["Some content."])

    class FailingEmbedder(MockEmbedder):
        def embed_chunks(self, chunks: Sequence[object], batch_size: int = 32) -> np.ndarray:
            raise RuntimeError("Simulated embedding forward pass failure")

    app.dependency_overrides[get_embedder] = lambda: FailingEmbedder()

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/fail_embed.pdf/index")
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "unexpected internal error" in response.json()["detail"]

            # Confirm vector store was NOT modified
            service = get_vector_store_service()
            assert service.is_document_indexed("fail_embed.pdf") is False
            assert service.total_documents == 0

    asyncio.run(_test())


def test_index_vector_store_insertion_failure(isolated_uploads_dir: Path) -> None:
    """Test that vector store insertion failure returns HTTP 500 and triggers rollback."""
    pdf_path = isolated_uploads_dir / "fail_insert.pdf"
    _create_sample_pdf_file(pdf_path, ["Content to index."])

    service = get_vector_store_service()

    def faulty_add_document(*args, **kwargs):
        raise RuntimeError("Simulated FAISS insertion crash")

    with patch.object(service, "add_document", side_effect=faulty_add_document):
        async def _test() -> None:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                response = await client.post("/api/documents/fail_insert.pdf/index")
                assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
                assert "unexpected internal error" in response.json()["detail"]

        asyncio.run(_test())


def test_index_multiple_documents_sequential(isolated_uploads_dir: Path) -> None:
    """Test sequentially indexing multiple distinct documents updates counts properly."""
    pdf1 = isolated_uploads_dir / "doc_1.pdf"
    pdf2 = isolated_uploads_dir / "doc_2.pdf"
    _create_sample_pdf_file(pdf1, ["Document 1 page 1 text."])
    _create_sample_pdf_file(pdf2, ["Document 2 page 1 text.", "Document 2 page 2 text."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            res1 = await client.post("/api/documents/doc_1.pdf/index")
            assert res1.status_code == status.HTTP_200_OK

            res2 = await client.post("/api/documents/doc_2.pdf/index")
            assert res2.status_code == status.HTTP_200_OK

            # Verify index status reflects both documents
            status_res = await client.get("/api/documents/index/status")
            assert status_res.status_code == status.HTTP_200_OK
            data = status_res.json()
            assert data["total_documents"] == 2
            assert "doc_1.pdf" in data["indexed_documents"]
            assert "doc_2.pdf" in data["indexed_documents"]
            assert data["total_chunks"] == data["document_chunk_counts"]["doc_1.pdf"] + data["document_chunk_counts"]["doc_2.pdf"]

    asyncio.run(_test())


def test_index_concurrent_duplicate_requests(isolated_uploads_dir: Path) -> None:
    """Test concurrent duplicate indexing requests: exactly one succeeds (200) and one receives 409."""
    pdf_path = isolated_uploads_dir / "race.pdf"
    _create_sample_pdf_file(pdf_path, ["Text for race condition test."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            res1, res2 = await asyncio.gather(
                client.post("/api/documents/race.pdf/index"),
                client.post("/api/documents/race.pdf/index"),
            )

            codes = sorted([res1.status_code, res2.status_code])
            assert codes == [status.HTTP_200_OK, status.HTTP_409_CONFLICT]

            service = get_vector_store_service()
            assert service.total_documents == 1

    asyncio.run(_test())


# ============================================================================
# 2. Index Status Tests (GET /api/documents/index/status)
# ============================================================================


def test_get_indexing_status_empty(isolated_uploads_dir: Path) -> None:
    """Test that GET /api/documents/index/status returns empty statistics on a clean index."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/api/documents/index/status")
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_documents"] == 0
            assert data["total_chunks"] == 0
            assert data["embedding_dimension"] == 384
            assert data["indexed_documents"] == []
            assert data["document_chunk_counts"] == {}

    asyncio.run(_test())


def test_get_indexing_status_populated(isolated_uploads_dir: Path) -> None:
    """Test that index status correctly reports counts and filenames after indexing."""
    pdf_path = isolated_uploads_dir / "status_doc.pdf"
    _create_sample_pdf_file(pdf_path, ["Some academic text for chunking and indexing."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/status_doc.pdf/index")

            response = await client.get("/api/documents/index/status")
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_documents"] == 1
            assert data["total_chunks"] >= 1
            assert data["indexed_documents"] == ["status_doc.pdf"]
            assert data["document_chunk_counts"]["status_doc.pdf"] == data["total_chunks"]

    asyncio.run(_test())


# ============================================================================
# 3. Semantic Search Tests (POST /api/documents/search)
# ============================================================================


def test_search_empty_index_returns_empty_list(
    isolated_uploads_dir: Path, mock_embedder: MockEmbedder
) -> None:
    """Test searching an empty vector store returns HTTP 200 with an empty results list without embedding."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/search",
                json={"query": "quantum computing", "top_k": 5},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["query"] == "quantum computing"
            assert data["top_k"] == 5
            assert data["total_results"] == 0
            assert data["results"] == []
            # Verify embed_query was not invoked for an empty store
            assert mock_embedder.embed_query_called is False

    asyncio.run(_test())


def test_search_success_with_results(isolated_uploads_dir: Path) -> None:
    """Test semantic search against an indexed document returns matching chunks."""
    pdf_path = isolated_uploads_dir / "ai_paper.pdf"
    _create_sample_pdf_file(pdf_path, [
        "Deep convolutional neural networks are effective for computer vision tasks.",
        "Recurrent architectures and transformers process sequential natural language data."
    ])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Index the document first
            index_res = await client.post("/api/documents/ai_paper.pdf/index")
            assert index_res.status_code == status.HTTP_200_OK

            # Search
            search_res = await client.post(
                "/api/documents/search",
                json={"query": "neural network architectures", "top_k": 2},
            )
            assert search_res.status_code == status.HTTP_200_OK
            data = search_res.json()
            assert data["query"] == "neural network architectures"
            assert data["top_k"] == 2
            assert data["total_results"] == 2
            assert len(data["results"]) == 2

            first = data["results"][0]
            assert first["source"] == "ai_paper.pdf"
            assert "chunk_id" in first
            assert "page_number" in first
            assert "chunk_index" in first
            assert "text" in first
            assert isinstance(first["score"], float)

    asyncio.run(_test())


def test_search_empty_query_rejected(isolated_uploads_dir: Path) -> None:
    """Test that an empty query string is rejected with HTTP 400 or HTTP 422."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/search",
                json={"query": "", "top_k": 5},
            )
            assert response.status_code in (status.HTTP_400_BAD_REQUEST, 422)

    asyncio.run(_test())


def test_search_whitespace_query_rejected(isolated_uploads_dir: Path) -> None:
    """Test that a whitespace-only query string is rejected with HTTP 400 or HTTP 422."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/search",
                json={"query": "     ", "top_k": 5},
            )
            assert response.status_code in (status.HTTP_400_BAD_REQUEST, 422)

    asyncio.run(_test())


def test_search_invalid_top_k_rejected(isolated_uploads_dir: Path) -> None:
    """Test that top_k <= 0 or top_k > 100 is rejected with HTTP 400 or HTTP 422."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # top_k = 0
            res1 = await client.post(
                "/api/documents/search",
                json={"query": "test query", "top_k": 0},
            )
            assert res1.status_code in (status.HTTP_400_BAD_REQUEST, 422)

            # top_k = -1
            res2 = await client.post(
                "/api/documents/search",
                json={"query": "test query", "top_k": -1},
            )
            assert res2.status_code in (status.HTTP_400_BAD_REQUEST, 422)

            # top_k = 101 (> 100 max)
            res3 = await client.post(
                "/api/documents/search",
                json={"query": "test query", "top_k": 101},
            )
            assert res3.status_code in (status.HTTP_400_BAD_REQUEST, 422)

    asyncio.run(_test())


def test_search_metadata_lineage(isolated_uploads_dir: Path) -> None:
    """Test that retrieved chunks accurately preserve metadata (chunk_id, page, source, offsets)."""
    pdf_path = isolated_uploads_dir / "lineage.pdf"
    _create_sample_pdf_file(pdf_path, [
        "First page content with precise line metadata.",
        "Second page content with distinct passage tokens."
    ])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/lineage.pdf/index")

            response = await client.post(
                "/api/documents/search",
                json={"query": "passage tokens", "top_k": 2},
            )
            assert response.status_code == status.HTTP_200_OK
            results = response.json()["results"]
            assert len(results) > 0

            for item in results:
                assert item["source"] == "lineage.pdf"
                assert item["chunk_id"].startswith("lineage.pdf_p")
                assert item["page_number"] in (1, 2)
                assert isinstance(item["chunk_index"], int)
                assert len(item["text"]) > 0
                assert isinstance(item["score"], float)

    asyncio.run(_test())


def test_search_descending_similarity_ordering(isolated_uploads_dir: Path) -> None:
    """Test that search results are ordered by descending similarity score."""
    pdf_path = isolated_uploads_dir / "ordering.pdf"
    _create_sample_pdf_file(pdf_path, [
        "Alpha beta gamma delta epsilon.",
        "Zeta eta theta iota kappa lambda.",
        "Mu nu xi omicron pi rho sigma."
    ])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/ordering.pdf/index")

            response = await client.post(
                "/api/documents/search",
                json={"query": "Greek alphabet tokens", "top_k": 3},
            )
            assert response.status_code == status.HTTP_200_OK
            results = response.json()["results"]
            assert len(results) >= 2

            scores = [r["score"] for r in results]
            # Verify monotonic descending order
            assert scores == sorted(scores, reverse=True)

    asyncio.run(_test())


def test_search_top_k_greater_than_available_chunks(isolated_uploads_dir: Path) -> None:
    """Test requesting top_k larger than available chunks returns all available chunks without error."""
    pdf_path = isolated_uploads_dir / "small.pdf"
    _create_sample_pdf_file(pdf_path, ["Single short page."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/small.pdf/index")

            # Request 50 chunks when only 1 chunk exists
            response = await client.post(
                "/api/documents/search",
                json={"query": "short page", "top_k": 50},
            )
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_results"] == 1
            assert len(data["results"]) == 1
            assert data["results"][0]["source"] == "small.pdf"

    asyncio.run(_test())


def test_search_embedding_generation_failure(isolated_uploads_dir: Path) -> None:
    """Test that failure during query embedding generation returns generic HTTP 500."""
    pdf_path = isolated_uploads_dir / "query_fail.pdf"
    _create_sample_pdf_file(pdf_path, ["Content to search against."])

    class FailingQueryEmbedder(MockEmbedder):
        def embed_query(self, query: str) -> np.ndarray:
            raise RuntimeError("Simulated query embedding failure")

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/query_fail.pdf/index")

            app.dependency_overrides[get_embedder] = lambda: FailingQueryEmbedder()

            response = await client.post(
                "/api/documents/search",
                json={"query": "some query", "top_k": 5},
            )
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "unexpected internal error" in response.json()["detail"]

    asyncio.run(_test())

