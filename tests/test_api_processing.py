"""Tests for the PDF document processing API endpoint (POST /api/documents/{filename}/process)."""

import asyncio
from pathlib import Path
from typing import Generator, List
from unittest.mock import patch

from fastapi import status
import httpx
from httpx import ASGITransport, AsyncClient
import pymupdf
import pytest

from backend.main import app
from backend.routers.documents import get_uploads_dir
from src.chunker import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, chunk_text
from src.pdf_loader import load_pdf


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
    """Provides an isolated uploads directory for test independence."""
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    app.dependency_overrides[get_uploads_dir] = lambda: uploads_dir
    yield uploads_dir
    app.dependency_overrides.clear()


def test_process_valid_document_success(isolated_uploads_dir: Path) -> None:
    """Test successful text extraction and chunking of an uploaded PDF."""
    page_1_text = "Transformers are neural network architectures based on self-attention mechanisms."
    page_2_text = "Retrieval-augmented generation grounds language model responses in verified external documents."
    pdf_path = isolated_uploads_dir / "research_paper.pdf"
    _create_sample_pdf_file(pdf_path, [page_1_text, page_2_text])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/research_paper.pdf/process")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["filename"] == "research_paper.pdf"
            assert data["status"] == "processed"
            assert data["total_pages"] == 2
            assert data["total_characters"] > 0
            assert data["total_chunks"] >= 2
            assert data["chunk_size"] == DEFAULT_CHUNK_SIZE
            assert data["chunk_overlap"] == DEFAULT_CHUNK_OVERLAP
            assert "successfully processed" in data["message"]

    asyncio.run(_test())


def test_process_with_custom_chunk_settings(isolated_uploads_dir: Path) -> None:
    """Test document processing with custom chunk_size and chunk_overlap query parameters."""
    long_text = "Detailed academic methodology section explaining empirical validation procedures. " * 10
    pdf_path = isolated_uploads_dir / "methodology.pdf"
    _create_sample_pdf_file(pdf_path, [long_text])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Custom small chunk size
            response = await client.post(
                "/api/documents/methodology.pdf/process?chunk_size=150&chunk_overlap=30"
            )

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["chunk_size"] == 150
            assert data["chunk_overlap"] == 30
            assert data["total_chunks"] > 3

    asyncio.run(_test())


def test_process_invalid_chunk_overlap_rejected(isolated_uploads_dir: Path) -> None:
    """Test that chunk_overlap >= chunk_size is rejected with HTTP 400."""
    pdf_path = isolated_uploads_dir / "sample.pdf"
    _create_sample_pdf_file(pdf_path, ["Valid content."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/sample.pdf/process?chunk_size=100&chunk_overlap=100"
            )
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "strictly less than chunk_size" in response.json()["detail"]

    asyncio.run(_test())


def test_process_missing_document_returns_404(isolated_uploads_dir: Path) -> None:
    """Test that requesting processing for a non-existent document returns HTTP 404."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/missing_paper.pdf/process")
            assert response.status_code == status.HTTP_404_NOT_FOUND
            assert "not found" in response.json()["detail"]

    asyncio.run(_test())


def test_process_invalid_filename_path_traversal(isolated_uploads_dir: Path) -> None:
    """Test that directory traversal sequences in filename are rejected with HTTP 400."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/..%5Csecret.pdf/process")
            assert response.status_code in (status.HTTP_400_BAD_REQUEST, status.HTTP_404_NOT_FOUND)

            response2 = await client.post("/api/documents/..secret.pdf/process")
            assert response2.status_code == status.HTTP_400_BAD_REQUEST
            assert "path traversal" in response2.json()["detail"]

    asyncio.run(_test())


def test_process_non_pdf_extension_rejected(isolated_uploads_dir: Path) -> None:
    """Test that non-PDF files are rejected with HTTP 400."""
    text_file = isolated_uploads_dir / "notes.txt"
    text_file.write_text("Plain text notes.")

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/notes.txt/process")
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "only PDF files (.pdf) can be processed" in response.json()["detail"]

    asyncio.run(_test())


def test_process_empty_text_pdf_rejected(isolated_uploads_dir: Path) -> None:
    """Test that a PDF with 0 extractable characters is rejected with HTTP 400."""
    empty_pdf = isolated_uploads_dir / "scanned_image.pdf"
    _create_sample_pdf_file(empty_pdf, ["", "   "])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/scanned_image.pdf/process")
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "contains no extractable text" in response.json()["detail"]

    asyncio.run(_test())


def test_process_corrupted_pdf_rejected(isolated_uploads_dir: Path) -> None:
    """Test that a corrupted PDF document returns HTTP 400."""
    corrupted_pdf = isolated_uploads_dir / "corrupted.pdf"
    corrupted_pdf.write_bytes(b"%PDF-1.4\ncorrupt header and body")

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post("/api/documents/corrupted.pdf/process")
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "Failed to extract text" in response.json()["detail"]

    asyncio.run(_test())


def test_process_internal_chunking_error_returns_generic_500(isolated_uploads_dir: Path) -> None:
    """Test that unexpected errors during chunking return a generic HTTP 500 without leaking details."""
    pdf_path = isolated_uploads_dir / "valid.pdf"
    _create_sample_pdf_file(pdf_path, ["Valid content to trigger error."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            sensitive_msg = "Database credential leak /var/secrets/key.pem stack dump"
            with patch("backend.routers.documents.chunk_text", side_effect=RuntimeError(sensitive_msg)):
                response = await client.post("/api/documents/valid.pdf/process")
                assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
                detail = response.json()["detail"]
                assert detail == "An unexpected internal error occurred while processing document chunks."
                assert sensitive_msg not in detail
                assert "secrets" not in detail

    asyncio.run(_test())


def test_process_internal_loading_error_returns_generic_500(isolated_uploads_dir: Path) -> None:
    """Test that unexpected errors during PDF loading return a generic HTTP 500 without leaking details."""
    pdf_path = isolated_uploads_dir / "loading_err.pdf"
    _create_sample_pdf_file(pdf_path, ["Valid content."])

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            sensitive_path = "C:\\Windows\\System32\\drivers\\etc\\hosts unhandled kernel trap"
            with patch("backend.routers.documents.load_pdf", side_effect=RuntimeError(sensitive_path)):
                response = await client.post("/api/documents/loading_err.pdf/process")
                assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
                detail = response.json()["detail"]
                assert detail == "An unexpected internal error occurred while reading the document."
                assert sensitive_path not in detail
                assert "System32" not in detail

    asyncio.run(_test())


def test_process_preserves_lineage_metadata(isolated_uploads_dir: Path) -> None:
    """Test that the underlying chunking pipeline preserves filename, page numbers, and unique IDs."""
    page1 = "Page one content with introduction to artificial intelligence."
    page2 = "Page two content with evaluation benchmarks and conclusion."
    pdf_path = isolated_uploads_dir / "metadata_test.pdf"
    _create_sample_pdf_file(pdf_path, [page1, page2])

    pages = load_pdf(pdf_path)
    assert len(pages) == 2
    assert pages[0].source == "metadata_test.pdf"
    assert pages[0].page_number == 1
    assert pages[1].source == "metadata_test.pdf"
    assert pages[1].page_number == 2

    chunks = chunk_text(pages, chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.source == "metadata_test.pdf"
        assert chunk.page_number in (1, 2)
        assert chunk.chunk_id.startswith("metadata_test.pdf_p")
        assert len(chunk.text) > 0
