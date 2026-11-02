"""Unit tests for the centralized VectorStoreService."""

from typing import List
import numpy as np
import pytest

from backend.services.vector_store import (
    DuplicateDocumentError,
    InvalidDocumentError,
    InvalidEmbeddingError,
    VectorStoreService,
    get_vector_store_service,
    reset_vector_store_service,
)
from src.chunker import TextChunk
from src.vector_store import SearchResult


def _create_chunks(filename: str, count: int) -> List[TextChunk]:
    """Helper to generate synthetic TextChunk instances with consistent metadata."""
    return [
        TextChunk(
            text=f"Text content for chunk {i} of document {filename}",
            source=filename,
            page_number=i + 1,
            chunk_id=f"{filename}_p{i+1}_c0",
            chunk_index=0,
            char_start=i * 50,
            char_end=(i + 1) * 50,
        )
        for i in range(count)
    ]


def _create_embeddings(count: int, dimension: int = 384, seed: int = 42) -> np.ndarray:
    """Helper to generate synthetic L2-normalized float32 embeddings."""
    if count == 0:
        return np.empty((0, dimension), dtype=np.float32)
    rng = np.random.default_rng(seed=seed)
    raw = rng.standard_normal((count, dimension)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / norms


@pytest.fixture
def service() -> VectorStoreService:
    """Provides a fresh, isolated VectorStoreService instance for each test."""
    return VectorStoreService(dimension=384)


def test_service_initialization():
    """Test service initialization, dimension property, and parameter validation."""
    svc = VectorStoreService(dimension=384)
    assert svc.dimension == 384
    assert svc.total_documents == 0
    assert svc.total_chunks == 0

    with pytest.raises(TypeError):
        VectorStoreService(dimension="384")  # type: ignore

    with pytest.raises(ValueError):
        VectorStoreService(dimension=0)

    with pytest.raises(ValueError):
        VectorStoreService(dimension=-10)


def test_empty_service_status(service: VectorStoreService):
    """Test status reporting and checks on an empty service instance."""
    status = service.get_status()
    assert status["total_documents"] == 0
    assert status["total_chunks"] == 0
    assert status["dimension"] == 384
    assert status["indexed_documents"] == []
    assert status["document_chunk_counts"] == {}

    assert service.is_document_indexed("nonexistent.pdf") is False
    assert service.is_document_indexed("") is False


def test_add_valid_document(service: VectorStoreService):
    """Test successfully adding a valid document with chunks and embeddings."""
    chunks = _create_chunks("paper1.pdf", 3)
    embeddings = _create_embeddings(3, dimension=384)

    added = service.add_document("paper1.pdf", chunks, embeddings)
    assert added == 3

    assert service.total_documents == 1
    assert service.total_chunks == 3
    assert service.is_document_indexed("paper1.pdf") is True
    assert service.is_document_indexed("other.pdf") is False


def test_counts_update_correctly(service: VectorStoreService):
    """Test that total document count and total chunk count update accurately."""
    c1 = _create_chunks("doc_a.pdf", 4)
    e1 = _create_embeddings(4, dimension=384, seed=1)
    service.add_document("doc_a.pdf", c1, e1)

    c2 = _create_chunks("doc_b.pdf", 2)
    e2 = _create_embeddings(2, dimension=384, seed=2)
    service.add_document("doc_b.pdf", c2, e2)

    status = service.get_status()
    assert status["total_documents"] == 2
    assert status["total_chunks"] == 6
    assert status["indexed_documents"] == ["doc_a.pdf", "doc_b.pdf"]
    assert status["document_chunk_counts"] == {"doc_a.pdf": 4, "doc_b.pdf": 2}


def test_duplicate_document_rejected(service: VectorStoreService):
    """Test that attempting to index a document with an already-indexed filename is rejected."""
    chunks = _create_chunks("original.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    service.add_document("original.pdf", chunks, embeddings)

    # Attempting duplicate indexing
    duplicate_chunks = _create_chunks("original.pdf", 5)
    duplicate_embeddings = _create_embeddings(5, dimension=384)

    with pytest.raises(DuplicateDocumentError) as exc_info:
        service.add_document("original.pdf", duplicate_chunks, duplicate_embeddings)

    assert "already been indexed" in str(exc_info.value)


def test_chunk_filename_mismatch_rejected(service: VectorStoreService):
    """Test that chunks whose source does not match the requested filename are rejected."""
    # Chunks specify 'other.pdf' as source
    chunks = _create_chunks("other.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)

    with pytest.raises(InvalidDocumentError) as exc_info:
        service.add_document("target.pdf", chunks, embeddings)

    assert "does not match the requested document filename" in str(exc_info.value)
    assert service.total_documents == 0
    assert service.total_chunks == 0


def test_incorrect_embedding_dimension_rejected(service: VectorStoreService):
    """Test that embedding matrices with incorrect dimension are rejected."""
    chunks = _create_chunks("dim_fail.pdf", 2)
    # 512 dimensions instead of 384
    wrong_dim_embeddings = _create_embeddings(2, dimension=512)

    with pytest.raises(InvalidEmbeddingError) as exc_info:
        service.add_document("dim_fail.pdf", chunks, wrong_dim_embeddings)

    assert "Embedding dimension (512) does not match" in str(exc_info.value)
    assert service.total_documents == 0


def test_incorrect_embedding_row_count_rejected(service: VectorStoreService):
    """Test that embedding matrices whose row count does not match chunk count are rejected."""
    chunks = _create_chunks("row_fail.pdf", 3)
    wrong_row_embeddings = _create_embeddings(5, dimension=384)

    with pytest.raises(InvalidEmbeddingError) as exc_info:
        service.add_document("row_fail.pdf", chunks, wrong_row_embeddings)

    assert "Number of embedding rows (5) does not match chunk count (3)" in str(exc_info.value)
    assert service.total_documents == 0


def test_nan_and_infinity_rejected(service: VectorStoreService):
    """Test that embeddings containing NaN or Infinity values are rejected."""
    chunks = _create_chunks("nan_fail.pdf", 2)

    # 1. NaN test
    nan_embeddings = _create_embeddings(2, dimension=384)
    nan_embeddings[0, 5] = np.nan
    with pytest.raises(InvalidEmbeddingError) as exc_nan:
        service.add_document("nan_fail.pdf", chunks, nan_embeddings)
    assert "non-finite" in str(exc_nan.value)

    # 2. Infinity test
    inf_embeddings = _create_embeddings(2, dimension=384)
    inf_embeddings[1, 10] = np.inf
    with pytest.raises(InvalidEmbeddingError) as exc_inf:
        service.add_document("nan_fail.pdf", chunks, inf_embeddings)
    assert "non-finite" in str(exc_inf.value)

    assert service.total_documents == 0


def test_semantic_search_returns_expected_chunks(service: VectorStoreService):
    """Test semantic search retrieval with known orthogonal vectors."""
    chunks = _create_chunks("search_doc.pdf", 3)
    # Three orthogonal vectors along axes 0, 1, 2
    embeddings = np.zeros((3, 384), dtype=np.float32)
    embeddings[0, 0] = 1.0  # chunk 0 along axis 0
    embeddings[1, 1] = 1.0  # chunk 1 along axis 1
    embeddings[2, 2] = 1.0  # chunk 2 along axis 2

    service.add_document("search_doc.pdf", chunks, embeddings)

    # Query targeting axis 0
    query_vec = np.zeros((1, 384), dtype=np.float32)
    query_vec[0, 0] = 1.0

    results = service.search(query_vec, top_k=2)

    assert len(results) == 2
    assert isinstance(results[0], SearchResult)
    assert results[0].chunk.chunk_id == "search_doc.pdf_p1_c0"
    assert np.isclose(results[0].score, 1.0, atol=1e-5)
    assert np.isclose(results[1].score, 0.0, atol=1e-5)


def test_search_on_empty_index_returns_empty_list(service: VectorStoreService):
    """Test that search on an unpopulated vector store returns an empty list safely."""
    query_vec = np.zeros((1, 384), dtype=np.float32)
    query_vec[0, 0] = 1.0

    results = service.search(query_vec, top_k=5)
    assert results == []


def test_clearing_service_removes_all_vectors_and_metadata(service: VectorStoreService):
    """Test that clear() wipes all FAISS vectors and document metadata."""
    chunks = _create_chunks("to_clear.pdf", 4)
    embeddings = _create_embeddings(4, dimension=384)
    service.add_document("to_clear.pdf", chunks, embeddings)

    assert service.total_documents == 1
    assert service.total_chunks == 4

    service.clear()

    assert service.total_documents == 0
    assert service.total_chunks == 0
    status = service.get_status()
    assert status["indexed_documents"] == []
    assert status["document_chunk_counts"] == {}
    assert service.is_document_indexed("to_clear.pdf") is False

    query_vec = np.zeros((1, 384), dtype=np.float32)
    assert service.search(query_vec) == []


def test_add_multiple_different_documents(service: VectorStoreService):
    """Test that indexing multiple distinct documents maintains independent tracking."""
    docs = [("alpha.pdf", 2), ("beta.pdf", 3), ("gamma.pdf", 1)]

    for filename, count in docs:
        chunks = _create_chunks(filename, count)
        embeddings = _create_embeddings(count, dimension=384)
        service.add_document(filename, chunks, embeddings)

    status = service.get_status()
    assert status["total_documents"] == 3
    assert status["total_chunks"] == 6
    assert status["indexed_documents"] == ["alpha.pdf", "beta.pdf", "gamma.pdf"]
    assert status["document_chunk_counts"] == {
        "alpha.pdf": 2,
        "beta.pdf": 3,
        "gamma.pdf": 1,
    }


def test_existing_documents_unchanged_after_rejected_duplicate(service: VectorStoreService):
    """Test that rejected duplicate operations leave existing index and metadata completely untouched."""
    c1 = _create_chunks("doc_stable.pdf", 3)
    e1 = _create_embeddings(3, dimension=384, seed=10)
    service.add_document("doc_stable.pdf", c1, e1)

    initial_status = service.get_status()

    # Attempt rejected duplicate addition
    c_dup = _create_chunks("doc_stable.pdf", 10)
    e_dup = _create_embeddings(10, dimension=384, seed=99)

    with pytest.raises(DuplicateDocumentError):
        service.add_document("doc_stable.pdf", c_dup, e_dup)

    # State must be completely identical to initial status
    after_status = service.get_status()
    assert after_status == initial_status
    assert service.total_documents == 1
    assert service.total_chunks == 3


def test_filename_validation_rules(service: VectorStoreService):
    """Test comprehensive filename validation rules (empty, traversal, separators, extension)."""
    # 1. Valid filenames accepted and normalized
    assert VectorStoreService.validate_filename("paper.pdf") == "paper.pdf"
    assert VectorStoreService.validate_filename("  paper.pdf  ") == "paper.pdf"
    assert VectorStoreService.validate_filename("RESEARCH_2024.PDF") == "RESEARCH_2024.PDF"
    assert VectorStoreService.validate_filename("study-v2.final.pdf") == "study-v2.final.pdf"

    # 2. Empty and whitespace-only rejected
    with pytest.raises(InvalidDocumentError, match="empty or whitespace-only"):
        VectorStoreService.validate_filename("")
    with pytest.raises(InvalidDocumentError, match="empty or whitespace-only"):
        VectorStoreService.validate_filename("   ")

    # 3. Path traversal sequences rejected
    with pytest.raises(InvalidDocumentError, match="path traversal"):
        VectorStoreService.validate_filename("../secret.pdf")
    with pytest.raises(InvalidDocumentError, match="path traversal"):
        VectorStoreService.validate_filename("..\\secret.pdf")
    with pytest.raises(InvalidDocumentError, match="path traversal"):
        VectorStoreService.validate_filename("folder/../secret.pdf")

    # 4. Directory separators rejected
    with pytest.raises(InvalidDocumentError, match="path traversal"):
        VectorStoreService.validate_filename("subfolder/paper.pdf")
    with pytest.raises(InvalidDocumentError, match="path traversal"):
        VectorStoreService.validate_filename("subfolder\\paper.pdf")

    # 5. Hidden files / dotfiles rejected
    with pytest.raises(InvalidDocumentError, match="hidden or dotfiles"):
        VectorStoreService.validate_filename(".hidden.pdf")

    # 6. Non-PDF extensions rejected
    with pytest.raises(InvalidDocumentError, match="only PDF files"):
        VectorStoreService.validate_filename("paper.txt")
    with pytest.raises(InvalidDocumentError, match="only PDF files"):
        VectorStoreService.validate_filename("paper.docx")
    with pytest.raises(InvalidDocumentError, match="only PDF files"):
        VectorStoreService.validate_filename("paper")

    # 7. Non-string types rejected
    with pytest.raises(InvalidDocumentError, match="must be a string"):
        VectorStoreService.validate_filename(None)  # type: ignore
    with pytest.raises(InvalidDocumentError, match="must be a string"):
        VectorStoreService.validate_filename(12345)  # type: ignore


def test_invalid_input_types_rejected(service: VectorStoreService):
    """Test type validation for invalid filename, empty chunks, or wrong chunk items."""
    embeddings = _create_embeddings(1, dimension=384)

    # Invalid filename
    with pytest.raises(InvalidDocumentError):
        service.add_document("", _create_chunks("doc.pdf", 1), embeddings)

    with pytest.raises(InvalidDocumentError):
        service.add_document("   ", _create_chunks("doc.pdf", 1), embeddings)

    with pytest.raises(InvalidDocumentError):
        service.add_document("../traversal.pdf", _create_chunks("doc.pdf", 1), embeddings)

    with pytest.raises(InvalidDocumentError):
        service.add_document("not_a_pdf.txt", _create_chunks("doc.pdf", 1), embeddings)

    # Empty chunks
    with pytest.raises(InvalidDocumentError):
        service.add_document("doc.pdf", [], np.empty((0, 384), dtype=np.float32))

    # Chunks not Sequence
    with pytest.raises(InvalidDocumentError):
        service.add_document("doc.pdf", "invalid_chunks", embeddings)  # type: ignore

    # Non-TextChunk item in sequence
    with pytest.raises(InvalidDocumentError):
        service.add_document("doc.pdf", ["string_instead_of_chunk"], embeddings)  # type: ignore

    # Non-numpy embeddings
    chunks = _create_chunks("doc.pdf", 1)
    with pytest.raises(InvalidEmbeddingError):
        service.add_document("doc.pdf", chunks, [[1.0] * 384])  # type: ignore


def test_concurrent_duplicate_indexing(service: VectorStoreService):
    """Test that concurrent attempts to index the same document are properly serialized.

    Requirements verified:
    - Create one isolated VectorStoreService instance.
    - Prepare valid chunks and embeddings for research.pdf.
    - Launch two threads that simultaneously attempt to index the same filename.
    - Ensure exactly one operation succeeds.
    - Ensure exactly one operation raises DuplicateDocumentError.
    - Ensure the final document count is 1.
    - Ensure the final chunk count equals the successful operation's chunk count.
    - Ensure no duplicate vectors or chunks are present.
    - Make the test deterministic and avoid arbitrary sleep-based timing assumptions.
    """
    import concurrent.futures
    import threading

    filename = "research.pdf"
    chunk_count = 4
    chunks = _create_chunks(filename, chunk_count)
    embeddings = _create_embeddings(chunk_count, dimension=384, seed=42)

    barrier = threading.Barrier(2)

    def worker():
        # Ensure both threads reach the starting line before calling add_document
        barrier.wait()
        return service.add_document(filename, chunks, embeddings)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(worker)
        f2 = executor.submit(worker)

        results = []
        errors = []
        for f in (f1, f2):
            try:
                results.append(f.result())
            except Exception as exc:
                errors.append(exc)

    # Exactly one operation must succeed with the chunk count
    assert len(results) == 1
    assert results[0] == chunk_count

    # Exactly one operation must raise DuplicateDocumentError
    assert len(errors) == 1
    assert isinstance(errors[0], DuplicateDocumentError)
    assert "already been indexed" in str(errors[0])

    # Final document count must be 1
    assert service.total_documents == 1

    # Final chunk count equals the successful operation's chunk count
    assert service.total_chunks == chunk_count
    assert service._vector_store.index.ntotal == chunk_count

    # Ensure no duplicate vectors or chunks are present in status
    status = service.get_status()
    assert status["total_documents"] == 1
    assert status["total_chunks"] == chunk_count
    assert status["indexed_documents"] == [filename]
    assert status["document_chunk_counts"] == {filename: chunk_count}
    assert service.is_document_indexed(filename) is True


def test_faiss_insertion_failure_rollback(service: VectorStoreService, monkeypatch):
    """Test that if FAISS insertion fails after adding vectors, rollback restores state consistently.

    Verifies:
    - Initial valid document remains intact.
    - Partial vectors added to FAISS index during failed insertion are removed.
    - Document ledger does not record the failed document.
    - Vector index and chunks list remain consistent.
    - Semantic search continues to work on the remaining documents.
    - Subsequent additions succeed cleanly.
    """
    # 1. Add an initial stable document
    stable_chunks = _create_chunks("stable.pdf", 2)
    stable_embeddings = _create_embeddings(2, dimension=384, seed=1)
    service.add_document("stable.pdf", stable_chunks, stable_embeddings)

    assert service.total_documents == 1
    assert service.total_chunks == 2
    assert service._vector_store.index.ntotal == 2

    # 2. Prepare second document that will simulate failure during insertion
    fail_chunks = _create_chunks("failing.pdf", 3)
    fail_embeddings = _create_embeddings(3, dimension=384, seed=2)

    def faulty_add_chunks(chunks, embeddings):
        # Manually add vectors to index to simulate partial completion
        service._vector_store.index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
        raise RuntimeError("Simulated C++ exception during FAISS ingestion")

    monkeypatch.setattr(service._vector_store, "add_chunks", faulty_add_chunks)

    with pytest.raises(RuntimeError, match="Simulated C\\+\\+ exception"):
        service.add_document("failing.pdf", fail_chunks, fail_embeddings)

    # 3. Verify rollback restored consistent state
    assert service.total_documents == 1
    assert service.total_chunks == 2
    assert service._vector_store.index.ntotal == 2
    assert service.is_document_indexed("failing.pdf") is False
    assert service.is_document_indexed("stable.pdf") is True

    status = service.get_status()
    assert status["total_documents"] == 1
    assert status["total_chunks"] == 2
    assert status["indexed_documents"] == ["stable.pdf"]
    assert status["document_chunk_counts"] == {"stable.pdf": 2}

    # 4. Verify search still works correctly on the stable document
    monkeypatch.undo()
    query_vec = stable_embeddings[0:1]
    results = service.search(query_vec, top_k=2)
    assert len(results) == 2
    assert results[0].chunk.source == "stable.pdf"

    # 5. Verify subsequent successful insertion works
    new_chunks = _create_chunks("subsequent.pdf", 1)
    new_embeddings = _create_embeddings(1, dimension=384, seed=3)
    added = service.add_document("subsequent.pdf", new_chunks, new_embeddings)
    assert added == 1
    assert service.total_documents == 2
    assert service.total_chunks == 3
    assert service._vector_store.index.ntotal == 3


def test_singleton_lifecycle():
    """Test get_vector_store_service() returns singleton and reset_vector_store_service() resets it."""
    reset_vector_store_service()

    svc1 = get_vector_store_service()
    svc2 = get_vector_store_service()

    assert svc1 is svc2

    chunks = _create_chunks("singleton.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    svc1.add_document("singleton.pdf", chunks, embeddings)

    assert svc2.total_documents == 1

    reset_vector_store_service()
    svc3 = get_vector_store_service()

    assert svc3 is not svc1
    assert svc3.total_documents == 0

    reset_vector_store_service()

