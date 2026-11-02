"""Tests for the document embedding API endpoint (POST /api/documents/{filename}/embed)."""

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
from backend.routers.documents import get_embedder, get_uploads_dir
from src.chunker import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP


class MockEmbedder:
    """Mock Embedder to avoid downloading or loading actual SentenceTransformer weights during tests."""

    def __init__(
        self,
        dimension: int = 384,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.dimension = dimension
        self.model_name = model_name

    def embed_chunks(self, chunks: Sequence[object], batch_size: int = 32) -> np.ndarray:
        count = len(chunks)
        if count == 0:
            return np.empty((0, self.dimension), dtype=np.float32)
        rng = np.random.default_rng(seed=42)
        raw = rng.standard_normal((count, self.dimension)).astype(np.float32)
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
def isolated_uploads_dir(tmp_path: Path) -> Generator[Path, None, None]:
    """Provides an isolated uploads directory and a default mock embedder."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    app.dependency_overrides[get_uploads_dir] = lambda: uploads_dir
    app.dependency_overrides[get_embedder] = lambda: MockEmbedder()

    yield uploads_dir

    app.dependency_overrides.clear()


def test_embed_valid_document_success(isolated_uploads_dir: Path) -> None:
    """Test successful embedding generation for a valid multi-page PDF."""
    p1 = "Attention is all you need for sequence modeling and deep representation learning."
    p2 = "Empirical validation demonstrates competitive performance on benchmark datasets."
    pdf_path = isolated_uploads_dir / "paper.pdf"
    _create_sample_pdf_file(pdf_path, [p1, p2])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/paper.pdf/embed")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["filename"] == "paper.pdf"
            assert data["status"] == "embedded"
            assert data["total_pages"] == 2
            assert data["total_chunks"] >= 2
            assert data["embedding_dimension"] == 384
            assert data["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
            assert data["batch_size"] == 32
            assert "Successfully generated" in data["message"]
            # Ensure raw vectors are NOT exposed
            assert "embeddings" not in data
            assert "vectors" not in data

    asyncio.run(_test())


def test_embed_custom_parameters_success(isolated_uploads_dir: Path) -> None:
    """Test embedding generation with custom chunk size, overlap, and batch size."""
    text = "Machine learning architectures are trained on large-scale text corpora. " * 8
    pdf_path = isolated_uploads_dir / "custom.pdf"
    _create_sample_pdf_file(pdf_path, [text])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/custom.pdf/embed?chunk_size=150&chunk_overlap=30&batch_size=16"
            )

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_chunks"] > 3
            assert data["batch_size"] == 16
            assert data["embedding_dimension"] == 384

    asyncio.run(_test())


def test_embed_missing_document_returns_404(isolated_uploads_dir: Path) -> None:
    """Test that requesting embedding for a non-existent PDF returns HTTP 404."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/non_existent.pdf/embed")
            assert response.status_code == status.HTTP_404_NOT_FOUND
            assert "not found" in response.json()["detail"]

    asyncio.run(_test())


def test_embed_invalid_filename_path_traversal(isolated_uploads_dir: Path) -> None:
    """Test that path traversal sequences in filename are rejected with HTTP 400."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/..%5Cescape.pdf/embed")
            assert response.status_code in (status.HTTP_400_BAD_REQUEST, status.HTTP_404_NOT_FOUND)

            response2 = await client.post("/api/documents/..escape.pdf/embed")
            assert response2.status_code == status.HTTP_400_BAD_REQUEST
            assert "path traversal" in response2.json()["detail"]

    asyncio.run(_test())


def test_embed_invalid_chunk_parameters(isolated_uploads_dir: Path) -> None:
    """Test that invalid chunk parameters (chunk_overlap >= chunk_size) return HTTP 400."""
    pdf_path = isolated_uploads_dir / "valid.pdf"
    _create_sample_pdf_file(pdf_path, ["Valid content."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/valid.pdf/embed?chunk_size=200&chunk_overlap=200"
            )
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "strictly less than chunk_size" in response.json()["detail"]

    asyncio.run(_test())


def test_embed_invalid_batch_size(isolated_uploads_dir: Path) -> None:
    """Test that batch_size <= 0 returns HTTP 400 or HTTP 422."""
    pdf_path = isolated_uploads_dir / "valid.pdf"
    _create_sample_pdf_file(pdf_path, ["Valid content."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/valid.pdf/embed?batch_size=0"
            )
            assert response.status_code in (status.HTTP_400_BAD_REQUEST, 422)

    asyncio.run(_test())


def test_embed_empty_or_unextractable_pdf(isolated_uploads_dir: Path) -> None:
    """Test that a PDF with 0 extractable characters is rejected with HTTP 400."""
    empty_pdf = isolated_uploads_dir / "scanned.pdf"
    _create_sample_pdf_file(empty_pdf, ["", "   "])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/scanned.pdf/embed")
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "contains no extractable text" in response.json()["detail"]

    asyncio.run(_test())


def test_embed_dimension_mismatch_detected(isolated_uploads_dir: Path) -> None:
    """Test that embedding dimension mismatch triggers a generic HTTP 500 error."""
    pdf_path = isolated_uploads_dir / "dim_test.pdf"
    _create_sample_pdf_file(pdf_path, ["Sample text content."])

    class MismatchedDimEmbedder(MockEmbedder):
        def embed_chunks(self, chunks: Sequence[object], batch_size: int = 32) -> np.ndarray:
            # Returns 512 dimensions instead of expected 384
            return np.ones((len(chunks), 512), dtype=np.float32)

    app.dependency_overrides[get_embedder] = lambda: MismatchedDimEmbedder(dimension=384)

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/dim_test.pdf/embed")
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "unexpected vector dimension" in response.json()["detail"]

    asyncio.run(_test())


def test_embed_row_count_mismatch_detected(isolated_uploads_dir: Path) -> None:
    """Test that embedding row count mismatch triggers a generic HTTP 500 error."""
    pdf_path = isolated_uploads_dir / "row_test.pdf"
    _create_sample_pdf_file(pdf_path, ["Sample text content."])

    class MismatchedRowEmbedder(MockEmbedder):
        def embed_chunks(self, chunks: Sequence[object], batch_size: int = 32) -> np.ndarray:
            # Returns fewer rows than chunks
            return np.ones((len(chunks) + 5, 384), dtype=np.float32)

    app.dependency_overrides[get_embedder] = lambda: MismatchedRowEmbedder(dimension=384)

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/row_test.pdf/embed")
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "does not match chunk count" in response.json()["detail"]

    asyncio.run(_test())


def test_embed_nan_or_infinity_values_detected(isolated_uploads_dir: Path) -> None:
    """Test that non-finite values (NaN or Inf) in the embedding matrix trigger HTTP 500."""
    pdf_path = isolated_uploads_dir / "nan_test.pdf"
    _create_sample_pdf_file(pdf_path, ["Sample text content."])

    class NanEmbedder(MockEmbedder):
        def embed_chunks(self, chunks: Sequence[object], batch_size: int = 32) -> np.ndarray:
            arr = np.ones((len(chunks), 384), dtype=np.float32)
            arr[0, 0] = np.nan
            return arr

    app.dependency_overrides[get_embedder] = lambda: NanEmbedder(dimension=384)

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/nan_test.pdf/embed")
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "non-finite numerical values" in response.json()["detail"]

    asyncio.run(_test())


def test_embed_unexpected_internal_error_masked(isolated_uploads_dir: Path) -> None:
    """Test that unexpected internal errors from embedder return a generic HTTP 500."""
    pdf_path = isolated_uploads_dir / "error_test.pdf"
    _create_sample_pdf_file(pdf_path, ["Sample text content."])

    class ErrorEmbedder(MockEmbedder):
        def embed_chunks(self, chunks: Sequence[object], batch_size: int = 32) -> np.ndarray:
            raise RuntimeError("Database password leaked at /etc/secret.key")

    app.dependency_overrides[get_embedder] = lambda: ErrorEmbedder()

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/error_test.pdf/embed")
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            detail = response.json()["detail"]
            assert detail == "An unexpected internal error occurred while generating document embeddings."
            assert "secret" not in detail
            assert "password" not in detail

    asyncio.run(_test())


def test_existing_document_endpoints_continue_working(isolated_uploads_dir: Path) -> None:
    """Test that upload, list, process, and delete endpoints continue working uninterrupted."""
    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Health check
            res_health = await client.get("/health")
            assert res_health.status_code == status.HTTP_200_OK

            # 2. Upload valid PDF
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), "Grounded academic research.")
            pdf_bytes = doc.tobytes()
            doc.close()

            files = {"file": ("test_flow.pdf", pdf_bytes, "application/pdf")}
            res_up = await client.post("/api/documents/upload", files=files)
            assert res_up.status_code == status.HTTP_201_CREATED

            # 3. List documents
            res_list = await client.get("/api/documents")
            assert res_list.status_code == status.HTTP_200_OK
            assert res_list.json()["total_documents"] == 1

            # 4. Process document
            res_proc = await client.post("/api/documents/test_flow.pdf/process")
            assert res_proc.status_code == status.HTTP_200_OK
            assert res_proc.json()["status"] == "processed"

            # 5. Embed document
            res_emb = await client.post("/api/documents/test_flow.pdf/embed")
            assert res_emb.status_code == status.HTTP_200_OK
            assert res_emb.json()["status"] == "embedded"

            # 6. Delete document
            res_del = await client.delete("/api/documents/test_flow.pdf")
            assert res_del.status_code == status.HTTP_200_OK

            # 7. List empty
            res_list_after = await client.get("/api/documents")
            assert res_list_after.json()["total_documents"] == 0

    asyncio.run(_test())
