"""Automated tests for the Document Management API (Milestone 5.2)."""

import asyncio
from pathlib import Path
from typing import Generator
from httpx import ASGITransport, AsyncClient
import pymupdf
import pytest

from backend.main import app
from backend.routers.documents import MAX_FILE_SIZE_BYTES, get_uploads_dir


def _create_sample_pdf_bytes(page_count: int = 1) -> bytes:
    """Helper creating an in-memory valid PDF with the specified number of pages."""
    doc = pymupdf.open()
    for i in range(page_count):
        page = doc.new_page()
        page.insert_text((50, 72), f"Page {i + 1} content: Academic Research Note")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def isolated_uploads_dir(tmp_path: Path) -> Generator[Path, None, None]:
    """Fixture providing an isolated temporary uploads directory for each test."""
    test_dir = tmp_path / "uploads"
    test_dir.mkdir(parents=True, exist_ok=True)
    app.dependency_overrides[get_uploads_dir] = lambda: test_dir
    yield test_dir
    app.dependency_overrides.clear()


def test_upload_valid_pdf(isolated_uploads_dir: Path) -> None:
    """Test uploading a valid PDF document succeeds with HTTP 201 and correct metadata."""

    async def _test() -> None:
        pdf_bytes = _create_sample_pdf_bytes(page_count=3)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            files = {"file": ("research_paper.pdf", pdf_bytes, "application/pdf")}
            response = await client.post("/api/documents/upload", files=files)

            assert response.status_code == 201
            data = response.json()
            assert data["message"] == "Document 'research_paper.pdf' uploaded successfully."
            doc = data["document"]
            assert doc["filename"] == "research_paper.pdf"
            assert doc["page_count"] == 3
            assert doc["size_bytes"] == len(pdf_bytes)
            assert "uploaded_at" in doc

            # Verify file exists on disk
            saved_file = isolated_uploads_dir / "research_paper.pdf"
            assert saved_file.exists()
            assert saved_file.stat().st_size == len(pdf_bytes)

    asyncio.run(_test())


def test_upload_duplicate_pdf_rejected(isolated_uploads_dir: Path) -> None:
    """Test uploading a document with an already existing filename returns HTTP 409 Conflict."""

    async def _test() -> None:
        pdf_bytes = _create_sample_pdf_bytes(page_count=1)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            files = {"file": ("paper.pdf", pdf_bytes, "application/pdf")}
            res1 = await client.post("/api/documents/upload", files=files)
            assert res1.status_code == 201

            # Second upload with the same filename
            files2 = {"file": ("paper.pdf", pdf_bytes, "application/pdf")}
            res2 = await client.post("/api/documents/upload", files=files2)
            assert res2.status_code == 409
            assert "already exists" in res2.json()["detail"]

    asyncio.run(_test())


def test_upload_invalid_extension(isolated_uploads_dir: Path) -> None:
    """Test uploading a file with non-pdf extension is rejected with HTTP 400."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            files = {"file": ("notes.txt", b"Plain text notes", "text/plain")}
            response = await client.post("/api/documents/upload", files=files)
            assert response.status_code == 400
            assert "only PDF files (.pdf) are accepted" in response.json()["detail"]

    asyncio.run(_test())


def test_upload_fake_pdf_header(isolated_uploads_dir: Path) -> None:
    """Test uploading a text file named .pdf without %PDF- magic header returns HTTP 400."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            files = {"file": ("fake.pdf", b"This is not a real PDF", "application/pdf")}
            response = await client.post("/api/documents/upload", files=files)
            assert response.status_code == 400
            assert "%PDF-" in response.json()["detail"]

    asyncio.run(_test())


def test_upload_corrupted_pdf(isolated_uploads_dir: Path) -> None:
    """Test uploading corrupted PDF bytes starting with %PDF- returns HTTP 400 and cleans up."""

    async def _test() -> None:
        corrupted_bytes = b"%PDF-1.4\nCorrupted garbage payload that cannot be parsed by PyMuPDF"
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            files = {"file": ("corrupted.pdf", corrupted_bytes, "application/pdf")}
            response = await client.post("/api/documents/upload", files=files)
            assert response.status_code == 400
            assert "Corrupted or unreadable PDF" in response.json()["detail"]

            # Ensure no orphaned temp files remained
            assert list(isolated_uploads_dir.iterdir()) == []

    asyncio.run(_test())


def test_upload_empty_file(isolated_uploads_dir: Path) -> None:
    """Test uploading an empty 0-byte file returns HTTP 400."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            files = {"file": ("empty.pdf", b"", "application/pdf")}
            response = await client.post("/api/documents/upload", files=files)
            assert response.status_code == 400

    asyncio.run(_test())


def test_upload_oversized_file(isolated_uploads_dir: Path) -> None:
    """Test uploading a file exceeding 25 MB returns HTTP 413 and cleans up."""

    async def _test() -> None:
        # Construct header + padding exceeding 25 MB
        oversized_data = b"%PDF-" + b"0" * (MAX_FILE_SIZE_BYTES + 1024)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            files = {"file": ("oversized.pdf", oversized_data, "application/pdf")}
            response = await client.post("/api/documents/upload", files=files)
            assert response.status_code == 413
            assert "exceeds maximum allowed size" in response.json()["detail"]

            # Ensure temp file was cleaned up
            assert list(isolated_uploads_dir.iterdir()) == []

    asyncio.run(_test())


def test_upload_path_traversal_prevention(isolated_uploads_dir: Path) -> None:
    """Test upload rejects path traversal attempts in filename with HTTP 400."""

    async def _test() -> None:
        pdf_bytes = _create_sample_pdf_bytes(1)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            for malicious_name in ["../escape.pdf", "..\\win_escape.pdf", "sub/folder.pdf"]:
                files = {"file": (malicious_name, pdf_bytes, "application/pdf")}
                response = await client.post("/api/documents/upload", files=files)
                assert response.status_code == 400
                assert "path traversal" in response.json()["detail"]

    asyncio.run(_test())


def test_list_documents_empty(isolated_uploads_dir: Path) -> None:
    """Test GET /api/documents returns an empty list when no documents are uploaded."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/api/documents")
            assert response.status_code == 200
            data = response.json()
            assert data["total_documents"] == 0
            assert data["documents"] == []

    asyncio.run(_test())


def test_list_documents_populated(isolated_uploads_dir: Path) -> None:
    """Test GET /api/documents lists all uploaded documents with correct metadata."""

    async def _test() -> None:
        pdf1 = _create_sample_pdf_bytes(page_count=2)
        pdf2 = _create_sample_pdf_bytes(page_count=5)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/upload", files={"file": ("alpha.pdf", pdf1, "application/pdf")})
            await client.post("/api/documents/upload", files={"file": ("beta.pdf", pdf2, "application/pdf")})

            response = await client.get("/api/documents")
            assert response.status_code == 200
            data = response.json()
            assert data["total_documents"] == 2
            filenames = [d["filename"] for d in data["documents"]]
            assert filenames == ["alpha.pdf", "beta.pdf"]
            assert data["documents"][0]["page_count"] == 2
            assert data["documents"][1]["page_count"] == 5

    asyncio.run(_test())


def test_delete_existing_document(isolated_uploads_dir: Path) -> None:
    """Test DELETE /api/documents/{filename} removes the document and returns HTTP 200."""

    async def _test() -> None:
        pdf = _create_sample_pdf_bytes(page_count=1)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            await client.post("/api/documents/upload", files={"file": ("to_delete.pdf", pdf, "application/pdf")})
            assert (isolated_uploads_dir / "to_delete.pdf").exists()

            del_response = await client.delete("/api/documents/to_delete.pdf")
            assert del_response.status_code == 200
            data = del_response.json()
            assert data["filename"] == "to_delete.pdf"
            assert not (isolated_uploads_dir / "to_delete.pdf").exists()

            # Confirm list endpoint now reports 0
            list_resp = await client.get("/api/documents")
            assert list_resp.json()["total_documents"] == 0

    asyncio.run(_test())


def test_delete_nonexistent_document(isolated_uploads_dir: Path) -> None:
    """Test DELETE /api/documents/{filename} returns HTTP 404 if file does not exist."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.delete("/api/documents/missing.pdf")
            assert response.status_code == 404
            assert "not found" in response.json()["detail"]

    asyncio.run(_test())


def test_delete_path_traversal_prevention(isolated_uploads_dir: Path) -> None:
    """Test DELETE rejects filenames containing path traversal characters with HTTP 400."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            for bad_name in ["../evil.pdf", "..\\evil.pdf"]:
                response = await client.delete(f"/api/documents/{bad_name}")
                assert response.status_code in (400, 404)

    asyncio.run(_test())


def test_concurrent_uploads_same_filename(isolated_uploads_dir: Path) -> None:
    """Test two simultaneous uploads with the same filename: exactly one succeeds (201) and one fails (409)."""

    async def _test() -> None:
        pdf_bytes = _create_sample_pdf_bytes(1)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client1, \
                   AsyncClient(transport=transport, base_url="http://testserver") as client2:
            files1 = {"file": ("concurrent_same.pdf", pdf_bytes, "application/pdf")}
            files2 = {"file": ("concurrent_same.pdf", pdf_bytes, "application/pdf")}

            res1, res2 = await asyncio.gather(
                client1.post("/api/documents/upload", files=files1),
                client2.post("/api/documents/upload", files=files2),
            )

            status_codes = sorted([res1.status_code, res2.status_code])
            assert status_codes == [201, 409]

            # Verify only one file exists on disk and no temp files remain
            files_on_disk = list(isolated_uploads_dir.iterdir())
            assert len(files_on_disk) == 1
            assert files_on_disk[0].name == "concurrent_same.pdf"

    asyncio.run(_test())


def test_concurrent_uploads_different_filenames(isolated_uploads_dir: Path) -> None:
    """Test two simultaneous uploads with different filenames: both succeed with HTTP 201."""

    async def _test() -> None:
        pdf_a = _create_sample_pdf_bytes(1)
        pdf_b = _create_sample_pdf_bytes(2)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            res_a, res_b = await asyncio.gather(
                client.post("/api/documents/upload", files={"file": ("concurrent_a.pdf", pdf_a, "application/pdf")}),
                client.post("/api/documents/upload", files={"file": ("concurrent_b.pdf", pdf_b, "application/pdf")}),
            )

            assert res_a.status_code == 201
            assert res_b.status_code == 201

            assert (isolated_uploads_dir / "concurrent_a.pdf").exists()
            assert (isolated_uploads_dir / "concurrent_b.pdf").exists()

            # Ensure no temporary files remained
            assert len(list(isolated_uploads_dir.iterdir())) == 2

    asyncio.run(_test())


def test_failed_upload_no_leftover_temporary_files(isolated_uploads_dir: Path) -> None:
    """Test that failed uploads across various error conditions never leave temporary files behind."""

    async def _test() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Invalid header
            await client.post("/api/documents/upload", files={"file": ("bad_hdr.pdf", b"NOT_PDF", "application/pdf")})
            assert list(isolated_uploads_dir.iterdir()) == []

            # 2. Corrupted PDF
            await client.post("/api/documents/upload", files={"file": ("corrupt.pdf", b"%PDF-1.4\ncorrupted", "application/pdf")})
            assert list(isolated_uploads_dir.iterdir()) == []

            # 3. Empty file
            await client.post("/api/documents/upload", files={"file": ("empty.pdf", b"", "application/pdf")})
            assert list(isolated_uploads_dir.iterdir()) == []

    asyncio.run(_test())


def test_existing_document_never_overwritten(isolated_uploads_dir: Path) -> None:
    """Test that an existing document on disk is never overwritten by a subsequent upload."""

    async def _test() -> None:
        original_pdf = _create_sample_pdf_bytes(page_count=1)
        original_file = isolated_uploads_dir / "protected.pdf"
        original_file.write_bytes(original_pdf)
        original_size = len(original_pdf)
        original_mtime = original_file.stat().st_mtime

        # Attempt to upload with the same name but different content
        modified_pdf = _create_sample_pdf_bytes(page_count=7)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.post(
                "/api/documents/upload",
                files={"file": ("protected.pdf", modified_pdf, "application/pdf")},
            )
            assert response.status_code == 409

        # Verify original file content, size and timestamp were completely untouched
        current_stat = original_file.stat()
        assert current_stat.st_size == original_size
        assert current_stat.st_mtime == original_mtime
        assert original_file.read_bytes() == original_pdf

    asyncio.run(_test())


def test_hardlink_success_even_if_temp_cleanup_fails(isolated_uploads_dir: Path) -> None:
    """Test that if os.link succeeds, upload returns HTTP 201 even if temporary-file cleanup fails."""
    from unittest.mock import patch

    async def _test() -> None:
        pdf_bytes = _create_sample_pdf_bytes(1)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Mock os.link to succeed (or if on Windows, simulate os.link success)
            with patch("os.link") as mock_link, patch.object(Path, "unlink", side_effect=OSError("Transient Windows lock")):
                # The target_path is created by mock_link; write mock file so stat() succeeds
                def fake_link(src, dst):
                    Path(dst).write_bytes(Path(src).read_bytes())
                mock_link.side_effect = fake_link

                response = await client.post(
                    "/api/documents/upload",
                    files={"file": ("linked_ok.pdf", pdf_bytes, "application/pdf")},
                )
                assert response.status_code == 201
                assert (isolated_uploads_dir / "linked_ok.pdf").exists()

    asyncio.run(_test())


def test_posix_does_not_rename_on_hardlink_failure(isolated_uploads_dir: Path) -> None:
    """Test that on non-Windows platforms, failure of os.link never falls back to os.rename."""
    from unittest.mock import patch

    async def _test() -> None:
        pdf_bytes = _create_sample_pdf_bytes(1)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            with patch("os.name", "posix"), patch("os.link", side_effect=OSError("Cross-device link")), patch("os.rename") as mock_rename:
                response = await client.post(
                    "/api/documents/upload",
                    files={"file": ("posix_fail.pdf", pdf_bytes, "application/pdf")},
                )
                assert response.status_code == 500
                assert "Atomic document publication failed" in response.json()["detail"]
                mock_rename.assert_not_called()

    asyncio.run(_test())



