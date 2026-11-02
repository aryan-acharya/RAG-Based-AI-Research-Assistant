"""Comprehensive unit and integration tests for VectorStoreService disk persistence (Milestone 5.5.3).

Covers:
- Directory structure, snapshot generation, and atomic CURRENT pointer publication.
- Schema verification and metadata serialization integrity (JSON, TextChunk lineage).
- Round-trip restoration of FAISS vector store and document tracking ledgers.
- Search correctness and duplicate indexing prevention immediately after restoration.
- Rollback of in-memory mutations if disk persistence fails during ingestion.
- Empty state persistence upon clearing the index.
- Snapshot pruning (retaining active + 1 previous backup) and active snapshot preservation.
- Robust error handling and validation on corrupt, missing, or mismatched snapshot files.
- Thread safety during concurrent persistent additions.
- FastAPI lifespan startup restoration and fail-fast behavior on corruption.
"""

import faiss
import numpy as np

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import threading
from typing import List
from unittest.mock import patch

from fastapi import FastAPI
import pytest
from starlette.testclient import TestClient

from backend.main import lifespan
from backend.services.vector_store import (
    CURRENT_FILE_NAME,
    INDEX_FILE_NAME,
    METADATA_FILE_NAME,
    METADATA_SCHEMA_VERSION,
    SNAPSHOTS_DIR_NAME,
    DuplicateDocumentError,
    VectorStorePersistenceError,
    VectorStoreService,
    get_vector_store_service,
    reset_vector_store_service,
)
from src.chunker import TextChunk
from src.vector_store import SearchResult


def _create_chunks(filename: str, count: int) -> List[TextChunk]:
    """Helper to generate synthetic TextChunk instances with valid lineage metadata."""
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
def index_dir(tmp_path: Path) -> Path:
    """Provides a fresh isolated directory for vector store persistence."""
    dir_path = tmp_path / "faiss_index"
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


@pytest.fixture
def service(index_dir: Path) -> VectorStoreService:
    """Provides a fresh isolated VectorStoreService configured with index_dir."""
    return VectorStoreService(dimension=384, index_dir=index_dir)


# =============================================================================
# 1. Directory Structure and File Verification Tests
# =============================================================================


def test_save_creates_directory_structure_and_files(service: VectorStoreService, index_dir: Path):
    """Test that saving creates CURRENT and snapshots/snapshot-<id>/ containing index and metadata."""
    chunks = _create_chunks("paper1.pdf", 3)
    embeddings = _create_embeddings(3, dimension=384)
    service.add_document("paper1.pdf", chunks, embeddings)

    current_file = index_dir / CURRENT_FILE_NAME
    assert current_file.is_file()

    active_gen = current_file.read_text(encoding="utf-8").strip()
    assert active_gen.startswith("snapshot-")

    snapshot_dir = index_dir / SNAPSHOTS_DIR_NAME / active_gen
    assert snapshot_dir.is_dir()

    index_file = snapshot_dir / INDEX_FILE_NAME
    metadata_file = snapshot_dir / METADATA_FILE_NAME
    assert index_file.is_file()
    assert metadata_file.is_file()


def test_saved_metadata_schema_fields(service: VectorStoreService, index_dir: Path):
    """Test that metadata.json conforms to the schema specification."""
    chunks = _create_chunks("study.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    service.add_document("study.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    metadata_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME

    with open(metadata_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["version"] == METADATA_SCHEMA_VERSION
    assert meta["dimension"] == 384
    assert meta["total_chunks"] == 2
    assert meta["total_documents"] == 1
    assert meta["document_chunk_counts"] == {"study.pdf": 2}
    assert isinstance(meta["chunks"], list)
    assert len(meta["chunks"]) == 2
    assert meta["generation_id"] == active_gen
    assert "created_at" in meta


def test_saved_chunks_lineage_metadata_completeness(service: VectorStoreService, index_dir: Path):
    """Test that serialized chunks preserve all TextChunk attributes."""
    chunks = _create_chunks("analysis.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    service.add_document("analysis.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    metadata_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME

    with open(metadata_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    for i, chunk_dict in enumerate(meta["chunks"]):
        assert chunk_dict["source"] == "analysis.pdf"
        assert chunk_dict["page_number"] == i + 1
        assert chunk_dict["chunk_id"] == f"analysis.pdf_p{i+1}_c0"
        assert chunk_dict["chunk_index"] == 0
        assert chunk_dict["char_start"] == i * 50
        assert chunk_dict["char_end"] == (i + 1) * 50
        assert chunk_dict["text"] == f"Text content for chunk {i} of document analysis.pdf"


def test_save_without_index_dir_raises_persistence_error():
    """Test that save_to_disk() on an in-memory service (index_dir=None) raises VectorStorePersistenceError."""
    mem_service = VectorStoreService(dimension=384, index_dir=None)
    with pytest.raises(VectorStorePersistenceError, match="Persistence directory is not configured"):
        mem_service.save_to_disk()


def test_load_without_index_dir_raises_persistence_error():
    """Test that load_from_disk() on an in-memory service raises VectorStorePersistenceError."""
    mem_service = VectorStoreService(dimension=384, index_dir=None)
    with pytest.raises(VectorStorePersistenceError, match="Persistence directory is not configured"):
        mem_service.load_from_disk()


def test_load_when_no_persisted_index_returns_false(service: VectorStoreService):
    """Test that load_from_disk() returns False when no CURRENT snapshot exists."""
    assert service.load_from_disk() is False


def test_has_persisted_index_false_on_empty_dir(service: VectorStoreService):
    """Test that has_persisted_index() returns False on a freshly initialized directory."""
    assert service.has_persisted_index() is False


def test_has_persisted_index_true_after_save(service: VectorStoreService):
    """Test that has_persisted_index() returns True once an index has been saved."""
    chunks = _create_chunks("doc.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)
    assert service.has_persisted_index() is True


# =============================================================================
# 2. Round-Trip Restoration and Search Tests
# =============================================================================


def test_roundtrip_persistence_single_document(service: VectorStoreService, index_dir: Path):
    """Test that a single document can be persisted and restored into a new service instance."""
    chunks = _create_chunks("report.pdf", 4)
    embeddings = _create_embeddings(4, dimension=384)
    service.add_document("report.pdf", chunks, embeddings)

    # Instantiate a second service pointing to the same directory
    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    assert service2.total_documents == 0
    assert service2.total_chunks == 0

    assert service2.load_from_disk() is True
    assert service2.total_documents == 1
    assert service2.total_chunks == 4
    assert service2.is_document_indexed("report.pdf") is True
    assert service2.is_document_indexed("other.pdf") is False

    status = service2.get_status()
    assert status["indexed_documents"] == ["report.pdf"]
    assert status["document_chunk_counts"] == {"report.pdf": 4}


def test_roundtrip_persistence_multiple_documents(service: VectorStoreService, index_dir: Path):
    """Test persisting multiple documents across sequential additions and restoring them."""
    docs = [("alpha.pdf", 2), ("beta.pdf", 3), ("gamma.pdf", 1)]
    for name, cnt in docs:
        c = _create_chunks(name, cnt)
        e = _create_embeddings(cnt, dimension=384)
        service.add_document(name, c, e)

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    assert service2.load_from_disk() is True

    assert service2.total_documents == 3
    assert service2.total_chunks == 6
    for name, cnt in docs:
        assert service2.is_document_indexed(name) is True

    status = service2.get_status()
    assert status["document_chunk_counts"] == {"alpha.pdf": 2, "beta.pdf": 3, "gamma.pdf": 1}


def test_semantic_search_immediately_after_load(service: VectorStoreService, index_dir: Path):
    """Test that semantic search yields identical results before and after disk restoration."""
    chunks = _create_chunks("searchable.pdf", 3)
    embeddings = np.zeros((3, 384), dtype=np.float32)
    embeddings[0, 0] = 1.0  # chunk 0
    embeddings[1, 1] = 1.0  # chunk 1
    embeddings[2, 2] = 1.0  # chunk 2

    service.add_document("searchable.pdf", chunks, embeddings)

    query_vec = np.zeros((1, 384), dtype=np.float32)
    query_vec[0, 1] = 1.0  # matches chunk 1

    results_orig = service.search(query_vec, top_k=1)
    assert len(results_orig) == 1
    assert results_orig[0].chunk.chunk_id == "searchable.pdf_p2_c0"
    assert np.isclose(results_orig[0].score, 1.0, atol=1e-5)

    # Restore in fresh service
    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    service2.load_from_disk()

    results_restored = service2.search(query_vec, top_k=1)
    assert len(results_restored) == 1
    assert results_restored[0].chunk.chunk_id == "searchable.pdf_p2_c0"
    assert results_restored[0].chunk.text == results_orig[0].chunk.text
    assert np.isclose(results_restored[0].score, 1.0, atol=1e-5)


def test_duplicate_indexing_rejected_after_load(service: VectorStoreService, index_dir: Path):
    """Test that duplicate indexing is rejected on a restored service instance."""
    chunks = _create_chunks("unique.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    service.add_document("unique.pdf", chunks, embeddings)

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    service2.load_from_disk()

    with pytest.raises(DuplicateDocumentError, match="already been indexed"):
        service2.add_document("unique.pdf", chunks, embeddings)


def test_clear_persists_empty_snapshot(service: VectorStoreService, index_dir: Path):
    """Test that clearing the service writes an empty snapshot that restores as empty."""
    chunks = _create_chunks("temp.pdf", 3)
    embeddings = _create_embeddings(3, dimension=384)
    service.add_document("temp.pdf", chunks, embeddings)

    assert service.total_documents == 1
    service.clear()
    assert service.total_documents == 0
    assert service.total_chunks == 0

    # New service restores the empty snapshot
    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    assert service2.load_from_disk() is True
    assert service2.total_documents == 0
    assert service2.total_chunks == 0
    assert service2.is_document_indexed("temp.pdf") is False


# =============================================================================
# 3. Snapshot Lifecycle and Pruning Tests
# =============================================================================


def test_atomic_current_publication(service: VectorStoreService, index_dir: Path):
    """Test that CURRENT file contains a valid active snapshot folder name."""
    chunks = _create_chunks("doc_a.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    service.add_document("doc_a.pdf", chunks, embeddings)

    current_file = index_dir / CURRENT_FILE_NAME
    assert current_file.is_file()
    active_gen = current_file.read_text(encoding="utf-8").strip()

    snapshot_dir = index_dir / SNAPSHOTS_DIR_NAME / active_gen
    assert snapshot_dir.is_dir()
    assert (snapshot_dir / INDEX_FILE_NAME).is_file()
    assert (snapshot_dir / METADATA_FILE_NAME).is_file()


def test_snapshot_cleanup_retains_active_plus_one(service: VectorStoreService, index_dir: Path):
    """Test that successive saves retain only the active snapshot and 1 prior backup."""
    for i in range(5):
        c = _create_chunks(f"doc_{i}.pdf", 1)
        e = _create_embeddings(1, dimension=384, seed=i)
        service.add_document(f"doc_{i}.pdf", c, e)

    snapshots_dir = index_dir / SNAPSHOTS_DIR_NAME
    all_snapshots = [p for p in snapshots_dir.iterdir() if p.is_dir() and p.name.startswith("snapshot-")]

    # Should retain exactly 2 snapshots (active + 1 previous)
    assert len(all_snapshots) == 2

    current_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    active_snapshot_dir = snapshots_dir / current_gen
    assert active_snapshot_dir in all_snapshots


def test_active_snapshot_is_never_deleted_during_cleanup(service: VectorStoreService, index_dir: Path):
    """Test that the snapshot pointed to by CURRENT is never deleted during cleanup."""
    c = _create_chunks("preserved.pdf", 2)
    e = _create_embeddings(2, dimension=384)
    service.add_document("preserved.pdf", c, e)

    current_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    active_dir = index_dir / SNAPSHOTS_DIR_NAME / current_gen
    assert active_dir.is_dir()

    # Trigger cleanup directly with current_gen as active
    service._cleanup_old_snapshots(active_gen=current_gen)
    assert active_dir.is_dir()


def test_add_document_auto_saves_to_disk(service: VectorStoreService, index_dir: Path):
    """Test that calling add_document() automatically updates disk persistence."""
    chunks = _create_chunks("auto.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    service.add_document("auto.pdf", chunks, embeddings)

    assert service.has_persisted_index() is True
    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    meta_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME
    with open(meta_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert "auto.pdf" in data["document_chunk_counts"]


def test_add_document_rollback_in_memory_when_persistence_fails(service: VectorStoreService):
    """Test that if disk persistence fails during add_document(), in-memory state is rolled back."""
    c1 = _create_chunks("first.pdf", 2)
    e1 = _create_embeddings(2, dimension=384, seed=1)
    service.add_document("first.pdf", c1, e1)

    assert service.total_documents == 1
    assert service.total_chunks == 2

    c2 = _create_chunks("failing.pdf", 3)
    e2 = _create_embeddings(3, dimension=384, seed=2)

    with patch.object(service, "_save_to_disk_unlocked", side_effect=OSError("Disk full simulation")):
        with pytest.raises(VectorStorePersistenceError, match="Failed to persist index after adding document"):
            service.add_document("failing.pdf", c2, e2)

    # In-memory store must be rolled back completely to initial state
    assert service.total_documents == 1
    assert service.total_chunks == 2
    assert service.is_document_indexed("failing.pdf") is False
    assert service.is_document_indexed("first.pdf") is True
    assert service._vector_store.index.ntotal == 2
    assert len(service._vector_store.chunks) == 2


# =============================================================================
# 4. Error Handling and Corruption Validation Tests
# =============================================================================


def test_load_fails_when_current_references_missing_snapshot(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() raises error if CURRENT references a nonexistent snapshot directory."""
    (index_dir / CURRENT_FILE_NAME).write_text("snapshot-nonexistent-12345", encoding="utf-8")
    with pytest.raises(VectorStorePersistenceError, match="does not exist"):
        service.load_from_disk()


def test_load_fails_when_current_file_is_empty(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() raises error if CURRENT file is empty."""
    (index_dir / CURRENT_FILE_NAME).write_text("   \n", encoding="utf-8")
    with pytest.raises(VectorStorePersistenceError, match="CURRENT pointer file is empty"):
        service.load_from_disk()


def test_load_fails_when_index_faiss_missing(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() raises error if index.faiss is missing from snapshot."""
    chunks = _create_chunks("doc.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    index_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / INDEX_FILE_NAME
    index_file.unlink()

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    with pytest.raises(VectorStorePersistenceError, match="Index file 'index.faiss' missing"):
        service2.load_from_disk()


def test_load_fails_when_metadata_json_missing(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() raises error if metadata.json is missing from snapshot."""
    chunks = _create_chunks("doc.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    meta_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME
    meta_file.unlink()

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    with pytest.raises(VectorStorePersistenceError, match="Metadata file 'metadata.json' missing"):
        service2.load_from_disk()


def test_load_fails_when_metadata_json_is_corrupt(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() raises error if metadata.json contains corrupted JSON."""
    chunks = _create_chunks("doc.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    meta_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME
    meta_file.write_text("{ corrupt json: [", encoding="utf-8")

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    with pytest.raises(VectorStorePersistenceError, match="Failed to parse metadata JSON"):
        service2.load_from_disk()


def test_load_fails_on_incompatible_schema_version(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() rejects snapshots with incompatible schema versions."""
    chunks = _create_chunks("doc.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    meta_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME

    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["version"] = "99.0"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    with pytest.raises(VectorStorePersistenceError, match="Incompatible snapshot schema version"):
        service2.load_from_disk()


def test_load_fails_on_dimension_mismatch(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() rejects snapshots whose embedding dimension differs from service."""
    chunks = _create_chunks("doc.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    meta_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME

    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["dimension"] = 512
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    with pytest.raises(VectorStorePersistenceError, match="Snapshot embedding dimension"):
        service2.load_from_disk()


def test_load_fails_on_chunk_count_mismatch(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() rejects metadata where total_chunks does not match serialized chunk list."""
    chunks = _create_chunks("doc.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    meta_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME

    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["total_chunks"] = 999  # Mismatch with len(chunks)==2
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    with pytest.raises(VectorStorePersistenceError, match="Sum of document chunks"):
        service2.load_from_disk()


def test_load_fails_on_chunk_lineage_mismatch(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() rejects chunks referencing a document not in the ledger."""
    chunks = _create_chunks("doc.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    meta_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME

    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    # Alter chunk's source to an unknown document
    meta["chunks"][0]["source"] = "unknown_ghost.pdf"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    with pytest.raises(VectorStorePersistenceError, match="not tracked in document ledger"):
        service2.load_from_disk()


def test_load_fails_when_faiss_ntotal_mismatches_metadata(service: VectorStoreService, index_dir: Path):
    """Test that load_from_disk() rejects snapshot when FAISS ntotal does not match metadata chunk count."""
    chunks = _create_chunks("doc.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    service.add_document("doc.pdf", chunks, embeddings)

    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    index_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / INDEX_FILE_NAME

    # Overwrite FAISS index with 5 vectors instead of 2
    extra_idx = faiss.IndexFlatIP(384)
    extra_idx.add(np.ascontiguousarray(_create_embeddings(5, dimension=384), dtype=np.float32))
    faiss.write_index(extra_idx, str(index_file))

    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    with pytest.raises(VectorStorePersistenceError, match="Loaded FAISS index vector count"):
        service2.load_from_disk()


# =============================================================================
# 5. Thread Safety, FastAPI Lifespan, and Maintenance Tests
# =============================================================================


def test_thread_safety_during_concurrent_saves(service: VectorStoreService, index_dir: Path):
    """Test that concurrent add_document() calls with auto-save maintain complete integrity."""
    doc_count = 6
    barrier = threading.Barrier(doc_count)

    def worker(i: int):
        filename = f"concurrent_doc_{i}.pdf"
        chunks = _create_chunks(filename, 2)
        embeddings = _create_embeddings(2, dimension=384, seed=i)
        barrier.wait()
        return service.add_document(filename, chunks, embeddings)

    with ThreadPoolExecutor(max_workers=doc_count) as executor:
        futures = [executor.submit(worker, i) for i in range(doc_count)]
        results = [f.result() for f in futures]

    assert len(results) == doc_count
    assert service.total_documents == doc_count
    assert service.total_chunks == doc_count * 2

    # Verify that the active persisted snapshot on disk is valid and loadable
    service2 = VectorStoreService(dimension=384, index_dir=index_dir)
    assert service2.load_from_disk() is True
    assert service2.total_documents == doc_count
    assert service2.total_chunks == doc_count * 2


@contextmanager
def _run_lifespan(app_to_test: FastAPI):
    """Executes lifespan startup and shutdown synchronously without AnyIO/socket overhead."""
    cm = lifespan(app_to_test)
    enter_coro = cm.__aenter__()
    try:
        try:
            enter_coro.send(None)
        except StopIteration:
            pass
        yield
    finally:
        exit_coro = cm.__aexit__(None, None, None)
        try:
            exit_coro.send(None)
        except StopIteration:
            pass


def test_fastapi_lifespan_restores_index_on_startup(index_dir: Path, monkeypatch):
    """Test that FastAPI lifespan restores the persisted vector store on startup."""
    reset_vector_store_service(purge_disk=True)

    # Initialize service and index a document in index_dir
    svc = VectorStoreService(dimension=384, index_dir=index_dir)
    chunks = _create_chunks("lifespan_doc.pdf", 3)
    embeddings = _create_embeddings(3, dimension=384)
    svc.add_document("lifespan_doc.pdf", chunks, embeddings)

    # Fresh unpopulated instance configured to load from index_dir
    fresh_service = VectorStoreService(dimension=384, index_dir=index_dir)
    monkeypatch.setattr("backend.main.get_vector_store_service", lambda: fresh_service)

    test_app = FastAPI(lifespan=lifespan)

    with _run_lifespan(test_app):
        assert fresh_service.total_documents == 1
        assert fresh_service.total_chunks == 3
        assert fresh_service.is_document_indexed("lifespan_doc.pdf") is True

    reset_vector_store_service(purge_disk=True)


def test_fastapi_lifespan_fails_fast_on_corrupt_index(index_dir: Path, monkeypatch):
    """Test that FastAPI lifespan raises RuntimeError if persisted index is corrupt."""
    reset_vector_store_service(purge_disk=True)

    svc = VectorStoreService(dimension=384, index_dir=index_dir)
    chunks = _create_chunks("doc.pdf", 1)
    embeddings = _create_embeddings(1, dimension=384)
    svc.add_document("doc.pdf", chunks, embeddings)

    # Corrupt the metadata.json file
    active_gen = (index_dir / CURRENT_FILE_NAME).read_text(encoding="utf-8").strip()
    meta_file = index_dir / SNAPSHOTS_DIR_NAME / active_gen / METADATA_FILE_NAME
    meta_file.write_text("{ corrupt", encoding="utf-8")

    fresh_service = VectorStoreService(dimension=384, index_dir=index_dir)
    monkeypatch.setattr("backend.main.get_vector_store_service", lambda: fresh_service)

    test_app = FastAPI(lifespan=lifespan)

    with pytest.raises(RuntimeError, match="Vector store startup restoration failed"):
        with _run_lifespan(test_app):
            pass

    reset_vector_store_service(purge_disk=True)


def test_fastapi_lifespan_startup_when_no_persisted_index(index_dir: Path, monkeypatch):
    """Test that FastAPI lifespan proceeds normally when no persisted index exists."""
    fresh_service = VectorStoreService(dimension=384, index_dir=index_dir)
    monkeypatch.setattr("backend.main.get_vector_store_service", lambda: fresh_service)

    test_app = FastAPI(lifespan=lifespan)

    with _run_lifespan(test_app):
        assert fresh_service.total_documents == 0
        assert fresh_service.total_chunks == 0


def test_purge_disk_removes_current_and_snapshots(service: VectorStoreService, index_dir: Path):
    """Test that purge_disk() removes CURRENT file and snapshots directory."""
    chunks = _create_chunks("to_purge.pdf", 2)
    embeddings = _create_embeddings(2, dimension=384)
    service.add_document("to_purge.pdf", chunks, embeddings)

    assert (index_dir / CURRENT_FILE_NAME).is_file()
    assert (index_dir / SNAPSHOTS_DIR_NAME).is_dir()

    service.purge_disk()

    assert not (index_dir / CURRENT_FILE_NAME).is_file()
    assert not (index_dir / SNAPSHOTS_DIR_NAME).is_dir()
    assert service.has_persisted_index() is False
