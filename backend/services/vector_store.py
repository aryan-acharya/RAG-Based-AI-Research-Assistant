"""Vector Store Service Module.

Provides a thread-safe centralized backend service for managing the in-memory
FAISS vector store, tracking indexed document metadata, executing similarity searches,
and providing atomic versioned disk persistence across server restarts.

NOTE ON PERSISTENCE AND STORAGE LAYOUT:
Disk persistence stores snapshots under data/faiss_index/ (or a configured directory):
    data/faiss_index/
        CURRENT                 # Contains the active snapshot folder name
        snapshots/
            snapshot-<timestamp>/
                index.faiss     # Native FAISS binary index
                metadata.json   # Validated JSON ledger of documents and chunks

Atomic publication is achieved via writing to a temporary file in the index directory
and atomically swapping the pointer file using os.replace.

NOTE ON MULTI-PROCESS DEPLOYMENT:
The internal threading.Lock protects concurrent requests handled by threads within a
single Python process (such as FastAPI/Starlette threadpool workers). In a multi-worker
Uvicorn deployment ('--workers N'), each worker process maintains an independent in-memory
cache; a distributed lock or centralized vector database would be required for concurrent
multi-worker index mutations.
"""

from collections import OrderedDict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import faiss
import numpy as np

from src.chunker import TextChunk
from src.vector_store import FAISSVectorStore, SearchResult

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIMENSION: int = 384
DEFAULT_INDEX_DIR: Path = Path("data/faiss_index")
CURRENT_FILE_NAME: str = "CURRENT"
SNAPSHOTS_DIR_NAME: str = "snapshots"
INDEX_FILE_NAME: str = "index.faiss"
METADATA_FILE_NAME: str = "metadata.json"
METADATA_SCHEMA_VERSION: str = "1.0"
KEEP_PREVIOUS_SNAPSHOTS: int = 1  # Active snapshot + 1 previous snapshot


class VectorStoreServiceError(Exception):
    """Base exception for errors originating in the VectorStoreService."""
    pass


class DuplicateDocumentError(VectorStoreServiceError):
    """Raised when attempting to index a document that is already indexed."""
    pass


class InvalidDocumentError(VectorStoreServiceError):
    """Raised when a document or its chunk collection violates validation rules."""
    pass


class InvalidEmbeddingError(VectorStoreServiceError):
    """Raised when an embedding matrix violates shape, dimension, dtype, or value checks."""
    pass


class VectorStorePersistenceError(VectorStoreServiceError):
    """Raised when a disk persistence, restoration, or snapshot operation fails."""
    pass


_UNSET_INDEX_DIR: Any = object()


class VectorStoreService:
    """Centralized service managing the shared in-memory FAISSVectorStore instance
    with thread-safe execution and reliable versioned disk persistence.

    Responsibilities:
    - Maintains a single FAISSVectorStore instance (dimension: 384).
    - Protects all vector store mutations and queries with a thread lock.
    - Tracks document-level index records (indexed filenames and chunk counts).
    - Prevents duplicate indexing of the same document.
    - Validates text chunks and embedding matrices before ingestion.
    - Provides semantic search capabilities delegating to FAISS.
    - Exposes index inspection and diagnostics.
    - Persists snapshots to disk atomically upon document ingestion or index reset.
    - Restores the vector store index and document ledger on startup.
    """

    def __init__(
        self,
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        index_dir: Optional[Union[str, Path]] = _UNSET_INDEX_DIR,
    ) -> None:
        """Initializes the VectorStoreService.

        Args:
            dimension: Dimensionality of vector embeddings (default: 384 for all-MiniLM-L6-v2).
            index_dir: Path to directory for disk persistence. If None, service operates in-memory only.

        Raises:
            TypeError: If dimension is not an integer.
            ValueError: If dimension is not positive.
        """
        if not isinstance(dimension, int):
            raise TypeError(f"dimension must be an integer, got {type(dimension).__name__}.")
        if dimension <= 0:
            raise ValueError(f"dimension must be a positive integer, got {dimension}.")

        self.dimension: int = dimension
        self._vector_store: FAISSVectorStore = FAISSVectorStore(dimension=dimension)
        self._lock: threading.Lock = threading.Lock()
        # Maps filename -> chunk_count
        self._document_chunk_counts: Dict[str, int] = OrderedDict()

        resolved_dir = DEFAULT_INDEX_DIR if index_dir is _UNSET_INDEX_DIR else index_dir
        if resolved_dir is not None:
            self.index_dir: Optional[Path] = Path(resolved_dir)
            self.snapshots_dir: Optional[Path] = self.index_dir / SNAPSHOTS_DIR_NAME
            self.current_file: Optional[Path] = self.index_dir / CURRENT_FILE_NAME
        else:
            self.index_dir = None
            self.snapshots_dir = None
            self.current_file = None

    @property
    def total_documents(self) -> int:
        """Returns the number of unique documents currently indexed."""
        with self._lock:
            return len(self._document_chunk_counts)

    @property
    def total_chunks(self) -> int:
        """Returns the total number of chunks currently indexed in FAISS."""
        with self._lock:
            return self._vector_store.total_chunks

    @staticmethod
    def validate_filename(filename: Any) -> str:
        """Validates and normalizes a document filename.

        Rules:
        - Must be a non-empty string.
        - Must not be whitespace-only.
        - Must not contain path traversal sequences ('..').
        - Must not contain directory separators ('/' or '\\').
        - Must not be a hidden or dotfile.
        - Must end with '.pdf' (case-insensitive).

        Args:
            filename: Document filename to validate.

        Returns:
            Normalized, stripped filename string.

        Raises:
            InvalidDocumentError: If validation rules are violated.
        """
        if not isinstance(filename, str):
            raise InvalidDocumentError(
                f"Filename must be a string, got {type(filename).__name__}."
            )

        clean_name = filename.strip()
        if not clean_name:
            raise InvalidDocumentError("Filename cannot be empty or whitespace-only.")

        if ".." in clean_name or "/" in clean_name or "\\" in clean_name:
            raise InvalidDocumentError(
                f"Invalid filename '{filename}': path traversal characters ('..', '/', '\\') are not permitted."
            )

        if clean_name.startswith("."):
            raise InvalidDocumentError(
                f"Invalid filename '{clean_name}': hidden or dotfiles are not permitted."
            )

        if not clean_name.lower().endswith(".pdf"):
            raise InvalidDocumentError(
                f"Invalid document identifier '{clean_name}': only PDF files (.pdf) are supported."
            )

        return clean_name

    def is_document_indexed(self, filename: str) -> bool:
        """Checks if a document with the given filename has already been indexed.

        Args:
            filename: Name of the PDF file to check.

        Returns:
            True if the document is indexed, False otherwise.
        """
        if not isinstance(filename, str):
            return False
        clean_name = filename.strip()
        if not clean_name or ".." in clean_name or "/" in clean_name or "\\" in clean_name:
            return False
        with self._lock:
            return clean_name in self._document_chunk_counts

    def _rollback_in_memory(
        self,
        clean_name: str,
        prev_chunk_count: int,
        prev_index_ntotal: int,
    ) -> None:
        """Rolls back newly inserted chunks and FAISS vectors in memory upon failure."""
        rollback_errors: List[str] = []

        # Roll back chunk metadata if any chunks were appended
        if len(self._vector_store.chunks) > prev_chunk_count:
            try:
                del self._vector_store.chunks[prev_chunk_count:]
            except Exception as rb_chunk_err:
                rollback_errors.append(f"chunks rollback failed: {rb_chunk_err}")

        # Roll back FAISS vector index if vectors were added
        if self._vector_store.index.ntotal > prev_index_ntotal:
            try:
                added_ids = np.arange(
                    prev_index_ntotal,
                    self._vector_store.index.ntotal,
                    dtype=np.int64,
                )
                self._vector_store.index.remove_ids(added_ids)
            except Exception as rb_idx_err:
                rollback_errors.append(f"faiss index rollback failed: {rb_idx_err}")

        # Ensure document tracking ledger is not set
        self._document_chunk_counts.pop(clean_name, None)

        if rollback_errors:
            logger.critical(
                "Critical: Rollback incomplete for document '%s': %s",
                clean_name,
                "; ".join(rollback_errors),
            )
        else:
            logger.warning(
                "Safely rolled back FAISS state for document '%s' after failure.",
                clean_name,
            )

    def add_document(
        self,
        filename: str,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> int:
        """Adds a document's chunks and embedding vectors into the FAISS vector store
        and persists the updated snapshot to disk.

        Validation pipeline:
        1. Validates and normalizes filename (rejects traversal, non-PDF, directory paths).
        2. Protects entire operation under the thread lock.
        3. Rejects duplicate indexing if the document is already indexed.
        4. Validates chunk collection (non-empty, all TextChunk instances, matching filename).
        5. Validates embedding matrix (2D, float32, matching row count, matching dimension, finite).
        6. Ingests vectors and chunks into FAISSVectorStore with rollback on failure.
        7. Records document metadata upon successful ingestion.
        8. Writes snapshot to disk atomically. If disk write fails, rolls back in-memory additions.

        Args:
            filename: Name of the PDF document being indexed.
            chunks: Sequence of TextChunk objects produced by chunker.
            embeddings: 2D numpy array of float32 embeddings (N, dimension).

        Returns:
            The number of chunks added for this document.

        Raises:
            InvalidDocumentError: If filename or chunk collection is invalid.
            DuplicateDocumentError: If document is already indexed.
            InvalidEmbeddingError: If embedding matrix fails validation.
            VectorStorePersistenceError: If persistence to disk fails after ingestion.
        """
        clean_name = self.validate_filename(filename)

        with self._lock:
            # 1. Prevent duplicate document indexing
            if clean_name in self._document_chunk_counts:
                raise DuplicateDocumentError(
                    f"Document '{clean_name}' has already been indexed in the vector store. "
                    "Duplicate indexing is rejected to avoid redundant embeddings."
                )

            # 2. Validate chunks collection
            if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)):
                raise InvalidDocumentError("Expected chunks to be a sequence of TextChunk objects.")

            chunk_count = len(chunks)
            if chunk_count == 0:
                raise InvalidDocumentError(f"Cannot index document '{clean_name}' with 0 chunks.")

            for idx, chunk in enumerate(chunks):
                if not isinstance(chunk, TextChunk):
                    raise InvalidDocumentError(
                        f"Item at index {idx} in chunks is not a TextChunk instance: {type(chunk).__name__}."
                    )
                if chunk.source != clean_name:
                    raise InvalidDocumentError(
                        f"Chunk at index {idx} has source '{chunk.source}', which does not match "
                        f"the requested document filename '{clean_name}'."
                    )

            # 3. Validate embedding matrix
            if not isinstance(embeddings, np.ndarray):
                raise InvalidEmbeddingError(
                    f"Expected embeddings to be a numpy.ndarray, got {type(embeddings).__name__}."
                )

            if embeddings.ndim != 2:
                raise InvalidEmbeddingError(
                    f"Embeddings array must be 2-dimensional (N, {self.dimension}), got {embeddings.ndim}D."
                )

            if embeddings.shape[0] != chunk_count:
                raise InvalidEmbeddingError(
                    f"Number of embedding rows ({embeddings.shape[0]}) does not match "
                    f"chunk count ({chunk_count})."
                )

            if embeddings.shape[1] != self.dimension:
                raise InvalidEmbeddingError(
                    f"Embedding dimension ({embeddings.shape[1]}) does not match "
                    f"vector store dimension ({self.dimension})."
                )

            if embeddings.dtype != np.float32:
                raise InvalidEmbeddingError(
                    f"Embedding array dtype must be float32, got {embeddings.dtype}."
                )

            if not np.all(np.isfinite(embeddings)):
                raise InvalidEmbeddingError(
                    "Embedding array contains non-finite numerical values (NaN or Infinity)."
                )

            # 4. Ingest into existing FAISSVectorStore with best-effort rollback
            prev_chunk_count = len(self._vector_store.chunks)
            prev_index_ntotal = self._vector_store.index.ntotal

            try:
                self._vector_store.add_chunks(chunks, embeddings)
            except Exception:
                self._rollback_in_memory(clean_name, prev_chunk_count, prev_index_ntotal)
                raise

            # 5. Update document-level tracking metadata upon success
            self._document_chunk_counts[clean_name] = chunk_count

            # 6. Auto-persist snapshot to disk if persistence is configured
            if self.index_dir is not None:
                try:
                    self._save_to_disk_unlocked()
                except Exception as save_err:
                    self._rollback_in_memory(clean_name, prev_chunk_count, prev_index_ntotal)
                    logger.error(
                        "Failed to persist index to disk after adding document '%s': %s",
                        clean_name,
                        save_err,
                    )
                    raise VectorStorePersistenceError(
                        f"Failed to persist index after adding document '{clean_name}': {save_err}"
                    ) from save_err

            logger.info(
                "Indexed document '%s' with %d chunks. Total indexed documents: %d, total chunks: %d",
                clean_name,
                chunk_count,
                len(self._document_chunk_counts),
                self._vector_store.total_chunks,
            )

            return chunk_count

    def remove_document(self, filename: str) -> bool:
        """Removes an indexed document and its chunks from the FAISS vector store,
        and persists the updated snapshot to disk.

        Args:
            filename: Name of the PDF file to remove.

        Returns:
            True if the document was found and removed, False if it was not indexed.

        Raises:
            InvalidDocumentError: If the filename is invalid.
            VectorStorePersistenceError: If snapshot persistence fails.
        """
        clean_name = self.validate_filename(filename)

        with self._lock:
            if clean_name not in self._document_chunk_counts:
                return False

            # Identify all chunk indices belonging to this document
            ids_to_remove = [
                idx
                for idx, chunk in enumerate(self._vector_store.chunks)
                if chunk.source == clean_name
            ]

            if ids_to_remove:
                # Remove from FAISS index (IndexFlatIP shifts remaining vector indices)
                remove_arr = np.array(ids_to_remove, dtype=np.int64)
                self._vector_store.index.remove_ids(remove_arr)

                # Remove from chunk metadata list while preserving relative order
                remove_set = set(ids_to_remove)
                self._vector_store.chunks = [
                    chunk
                    for idx, chunk in enumerate(self._vector_store.chunks)
                    if idx not in remove_set
                ]

            # Remove from document tracking ledger
            del self._document_chunk_counts[clean_name]

            # Auto-persist updated snapshot to disk if persistence is configured
            if self.index_dir is not None:
                try:
                    self._save_to_disk_unlocked()
                except Exception as save_err:
                    logger.error(
                        "Failed to persist index after removing document '%s': %s",
                        clean_name,
                        save_err,
                    )
                    raise VectorStorePersistenceError(
                        f"Failed to persist index after removing document '{clean_name}': {save_err}"
                    ) from save_err

            logger.info(
                "Removed document '%s' (%d chunks). Remaining documents: %d, remaining chunks: %d",
                clean_name,
                len(ids_to_remove),
                len(self._document_chunk_counts),
                self._vector_store.total_chunks,
            )
            return True

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Performs semantic similarity search against the indexed document vectors.

        Args:
            query_embedding: 1D or 2D numpy array containing the query vector.
            top_k: Number of most similar chunks to retrieve (default: 5).

        Returns:
            A list of SearchResult objects ordered by descending cosine similarity score.
            Returns an empty list if the index contains zero chunks.

        Raises:
            TypeError: If top_k is not an integer or query_embedding is not a numpy array.
            ValueError: If top_k is not positive or query embedding shape is invalid.
        """
        with self._lock:
            return self._vector_store.search(query_embedding, top_k=top_k)

    def get_status(self) -> Dict[str, Any]:
        """Returns diagnostic and operational metadata about the vector store.

        Returns:
            Dictionary containing:
            - total_documents: Number of indexed documents.
            - total_chunks: Total chunks stored in FAISS.
            - dimension: Vector embedding dimension.
            - indexed_documents: List of indexed document filenames.
            - document_chunk_counts: Dict mapping filename -> chunk count.
        """
        with self._lock:
            return {
                "total_documents": len(self._document_chunk_counts),
                "total_chunks": self._vector_store.total_chunks,
                "dimension": self.dimension,
                "indexed_documents": list(self._document_chunk_counts.keys()),
                "document_chunk_counts": dict(self._document_chunk_counts),
            }

    def clear(self) -> None:
        """Clears all vectors, chunks, and document tracking metadata from the service.

        If persistence is configured, persists an empty snapshot to disk so that
        the cleared state is preserved across backend restarts.
        """
        with self._lock:
            self._vector_store.clear()
            self._document_chunk_counts.clear()

            if self.index_dir is not None:
                try:
                    self._save_to_disk_unlocked()
                except Exception as exc:
                    logger.error("Failed to persist empty snapshot after clear: %s", exc)
                    raise VectorStorePersistenceError(
                        f"Failed to persist cleared state: {exc}"
                    ) from exc

            logger.info("VectorStoreService in-memory index and metadata have been cleared.")

    # =========================================================================
    # Disk Persistence Implementation
    # =========================================================================

    @staticmethod
    def _generate_generation_id() -> str:
        """Generates a unique, monotonically increasing snapshot directory identifier."""
        return f"snapshot-{time.time_ns()}"

    def has_persisted_index(self) -> bool:
        """Checks if a valid readable persisted index snapshot exists on disk.

        Returns:
            True if CURRENT exists and references an existing snapshot directory
            containing index.faiss and metadata.json. False otherwise.
        """
        with self._lock:
            if self.index_dir is None or self.current_file is None or self.snapshots_dir is None:
                return False

            if not self.current_file.is_file():
                return False

            try:
                active_gen = self.current_file.read_text(encoding="utf-8").strip()
                if not active_gen:
                    return False
                snapshot_dir = self.snapshots_dir / active_gen
                if not snapshot_dir.is_dir():
                    return False
                index_file = snapshot_dir / INDEX_FILE_NAME
                metadata_file = snapshot_dir / METADATA_FILE_NAME
                return index_file.is_file() and metadata_file.is_file()
            except Exception:
                return False

    def save_to_disk(self) -> str:
        """Persists the current in-memory FAISS index and chunk metadata to disk.

        Thread-safe external entry point.

        Returns:
            The unique generation identifier of the created snapshot.

        Raises:
            VectorStorePersistenceError: If index_dir is None or disk persistence fails.
        """
        with self._lock:
            return self._save_to_disk_unlocked()

    def _save_to_disk_unlocked(self) -> str:
        """Internal worker for saving snapshot to disk. Assumes self._lock is held."""
        if self.index_dir is None or self.snapshots_dir is None or self.current_file is None:
            raise VectorStorePersistenceError(
                "Persistence directory is not configured (index_dir is None)."
            )

        try:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
            gen_id = self._generate_generation_id()
            snapshot_dir = self.snapshots_dir / gen_id
            snapshot_dir.mkdir(parents=True, exist_ok=False)

            index_file = snapshot_dir / INDEX_FILE_NAME
            metadata_file = snapshot_dir / METADATA_FILE_NAME

            # 1. Write native FAISS binary index
            faiss.write_index(self._vector_store.index, str(index_file))

            # 2. Write metadata.json via temporary file and atomic replace
            metadata_payload = {
                "version": METADATA_SCHEMA_VERSION,
                "dimension": self.dimension,
                "total_chunks": self._vector_store.total_chunks,
                "total_documents": len(self._document_chunk_counts),
                "document_chunk_counts": dict(self._document_chunk_counts),
                "chunks": [chunk.to_dict() for chunk in self._vector_store.chunks],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "generation_id": gen_id,
            }
            tmp_metadata_file = snapshot_dir / f"{METADATA_FILE_NAME}.tmp"
            with open(tmp_metadata_file, "w", encoding="utf-8") as f:
                json.dump(metadata_payload, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_metadata_file, metadata_file)

            # 3. Publish CURRENT atomically
            tmp_current_file = self.index_dir / f"CURRENT.tmp.{os.getpid()}.{gen_id}"
            with open(tmp_current_file, "w", encoding="utf-8") as f:
                f.write(gen_id)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_current_file, self.current_file)

            # 4. Prune obsolete snapshots (retaining active + 1 previous backup)
            self._cleanup_old_snapshots(active_gen=gen_id)

            logger.info(
                "Successfully persisted vector store snapshot '%s' to '%s'.",
                gen_id,
                snapshot_dir,
            )
            return gen_id

        except Exception as exc:
            logger.error("Failed to persist vector store snapshot: %s", exc)
            if not isinstance(exc, VectorStorePersistenceError):
                raise VectorStorePersistenceError(f"Persistence error: {exc}") from exc
            raise

    def _cleanup_old_snapshots(self, active_gen: str) -> None:
        """Removes obsolete snapshots, retaining active_gen and up to KEEP_PREVIOUS_SNAPSHOTS."""
        if self.snapshots_dir is None or not self.snapshots_dir.is_dir():
            return

        try:
            all_snapshots = [
                p
                for p in self.snapshots_dir.iterdir()
                if p.is_dir() and p.name.startswith("snapshot-")
            ]
            all_snapshots.sort(key=lambda p: (p.stat().st_mtime, p.name))

            # Exclude the active snapshot so it is never deleted
            candidates = [p for p in all_snapshots if p.name != active_gen]

            if len(candidates) > KEEP_PREVIOUS_SNAPSHOTS:
                to_delete = candidates[:-KEEP_PREVIOUS_SNAPSHOTS]
                for p in to_delete:
                    try:
                        shutil.rmtree(p)
                        logger.info("Pruned obsolete snapshot '%s'.", p.name)
                    except Exception as rm_err:
                        logger.warning(
                            "Failed to delete obsolete snapshot '%s': %s",
                            p.name,
                            rm_err,
                        )
        except Exception as exc:
            logger.warning("Error during snapshot cleanup: %s", exc)

    def load_from_disk(self) -> bool:
        """Restores the FAISS index and chunk metadata from the active disk snapshot.

        Performs rigorous validation:
        1. Checks CURRENT file exists and points to a valid snapshot directory.
        2. Validates presence of index.faiss and metadata.json.
        3. Parses metadata.json and checks version, dimension, counts.
        4. Deserializes TextChunk objects and validates chunk lineage.
        5. Loads FAISS index via faiss.read_index and verifies dimension and vector count.
        6. Verifies complete count alignment:
           index.ntotal == len(chunks) == metadata["total_chunks"] == sum(metadata["document_chunk_counts"].values())
        7. Atomically replaces in-memory state only after all checks pass.

        Returns:
            True if an index was successfully restored.
            False if no CURRENT snapshot pointer exists.

        Raises:
            VectorStorePersistenceError: If snapshot is missing, corrupted, or violates invariants.
        """
        with self._lock:
            return self._load_from_disk_unlocked()

    def _read_and_validate_metadata(
        self, metadata_path: Path, active_gen: str
    ) -> Dict[str, Any]:
        """Reads and validates metadata.json against schema and integrity rules."""
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception as err:
            raise VectorStorePersistenceError(
                f"Failed to parse metadata JSON in snapshot '{active_gen}': {err}"
            ) from err

        if not isinstance(metadata, dict):
            raise VectorStorePersistenceError(
                f"Invalid metadata format in snapshot '{active_gen}': expected JSON object."
            )

        # Version check
        version = metadata.get("version")
        if version != METADATA_SCHEMA_VERSION:
            raise VectorStorePersistenceError(
                f"Incompatible snapshot schema version '{version}'. Expected '{METADATA_SCHEMA_VERSION}'."
            )

        # Dimension check
        dim = metadata.get("dimension")
        if dim != self.dimension:
            raise VectorStorePersistenceError(
                f"Snapshot embedding dimension ({dim}) does not match service dimension ({self.dimension})."
            )

        # Counts checks
        total_chunks = metadata.get("total_chunks")
        total_documents = metadata.get("total_documents")
        doc_chunk_counts = metadata.get("document_chunk_counts")
        raw_chunks = metadata.get("chunks")

        if not isinstance(total_chunks, int) or total_chunks < 0:
            raise VectorStorePersistenceError(
                f"Invalid 'total_chunks' value in snapshot '{active_gen}': {total_chunks}."
            )

        if not isinstance(total_documents, int) or total_documents < 0:
            raise VectorStorePersistenceError(
                f"Invalid 'total_documents' value in snapshot '{active_gen}': {total_documents}."
            )

        if not isinstance(doc_chunk_counts, dict):
            raise VectorStorePersistenceError(
                f"Invalid 'document_chunk_counts' in snapshot '{active_gen}': expected dictionary."
            )

        if not isinstance(raw_chunks, list):
            raise VectorStorePersistenceError(
                f"Invalid 'chunks' collection in snapshot '{active_gen}': expected list."
            )

        if len(doc_chunk_counts) != total_documents:
            raise VectorStorePersistenceError(
                f"Mismatch in total_documents ({total_documents}) and ledger entries ({len(doc_chunk_counts)})."
            )

        sum_chunks = sum(doc_chunk_counts.values())
        if sum_chunks != total_chunks:
            raise VectorStorePersistenceError(
                f"Sum of document chunks ({sum_chunks}) does not match total_chunks ({total_chunks})."
            )

        if len(raw_chunks) != total_chunks:
            raise VectorStorePersistenceError(
                f"Number of serialized chunks ({len(raw_chunks)}) does not match total_chunks ({total_chunks})."
            )

        return metadata

    def _read_and_validate_faiss_index(
        self, index_path: Path, expected_chunks: int, active_gen: str
    ) -> faiss.IndexFlatIP:
        """Reads and validates the native FAISS index file."""
        try:
            loaded_index = faiss.read_index(str(index_path))
        except Exception as idx_err:
            raise VectorStorePersistenceError(
                f"Failed to read FAISS index from '{index_path}': {idx_err}"
            ) from idx_err

        if loaded_index.d != self.dimension:
            raise VectorStorePersistenceError(
                f"Loaded FAISS index dimension ({loaded_index.d}) does not match service dimension ({self.dimension})."
            )

        if loaded_index.ntotal != expected_chunks:
            raise VectorStorePersistenceError(
                f"Loaded FAISS index vector count ({loaded_index.ntotal}) does not match metadata chunk count ({expected_chunks})."
            )

        return loaded_index

    def _load_from_disk_unlocked(self) -> bool:
        """Internal worker for loading snapshot from disk. Assumes self._lock is held."""
        if self.index_dir is None or self.current_file is None or self.snapshots_dir is None:
            raise VectorStorePersistenceError(
                "Persistence directory is not configured (index_dir is None)."
            )

        if not self.current_file.is_file():
            return False

        try:
            active_gen = self.current_file.read_text(encoding="utf-8").strip()
        except Exception as read_err:
            raise VectorStorePersistenceError(
                f"Failed to read CURRENT pointer file: {read_err}"
            ) from read_err

        if not active_gen:
            raise VectorStorePersistenceError("CURRENT pointer file is empty or invalid.")

        snapshot_dir = self.snapshots_dir / active_gen
        if not snapshot_dir.is_dir():
            raise VectorStorePersistenceError(
                f"Snapshot directory '{active_gen}' referenced by CURRENT does not exist."
            )

        index_file = snapshot_dir / INDEX_FILE_NAME
        metadata_file = snapshot_dir / METADATA_FILE_NAME

        if not index_file.is_file():
            raise VectorStorePersistenceError(
                f"Index file '{INDEX_FILE_NAME}' missing in snapshot '{active_gen}'."
            )

        if not metadata_file.is_file():
            raise VectorStorePersistenceError(
                f"Metadata file '{METADATA_FILE_NAME}' missing in snapshot '{active_gen}'."
            )

        # Validate metadata
        metadata = self._read_and_validate_metadata(metadata_file, active_gen)

        # Deserialize and validate chunks lineage
        raw_chunks = metadata["chunks"]
        doc_chunk_counts = metadata["document_chunk_counts"]
        reconstructed_chunks: List[TextChunk] = []

        for i, c in enumerate(raw_chunks):
            if not isinstance(c, dict):
                raise VectorStorePersistenceError(
                    f"Chunk entry at index {i} is not a valid dictionary in snapshot '{active_gen}'."
                )
            try:
                chunk_obj = TextChunk(**c)
            except Exception as chunk_err:
                raise VectorStorePersistenceError(
                    f"Failed to deserialize TextChunk at index {i} in snapshot '{active_gen}': {chunk_err}"
                ) from chunk_err

            if chunk_obj.source not in doc_chunk_counts:
                raise VectorStorePersistenceError(
                    f"Chunk at index {i} references source document '{chunk_obj.source}' "
                    f"which is not tracked in document ledger of snapshot '{active_gen}'."
                )

            reconstructed_chunks.append(chunk_obj)

        # Validate and load FAISS index
        loaded_index = self._read_and_validate_faiss_index(
            index_file, metadata["total_chunks"], active_gen
        )

        # Atomically apply to in-memory state
        self._vector_store.index = loaded_index
        self._vector_store.chunks = reconstructed_chunks
        self._document_chunk_counts = OrderedDict(doc_chunk_counts)

        logger.info(
            "Successfully restored vector store from snapshot '%s' (%d documents, %d chunks).",
            active_gen,
            metadata["total_documents"],
            metadata["total_chunks"],
        )
        return True

    def purge_disk(self) -> None:
        """Removes all disk persistence files (snapshots and CURRENT).

        Useful for test teardowns and isolated test environments.
        """
        with self._lock:
            if self.index_dir is None:
                return
            if self.current_file and self.current_file.is_file():
                try:
                    self.current_file.unlink()
                except Exception as e:
                    logger.warning("Failed to delete CURRENT file: %s", e)
            if self.snapshots_dir and self.snapshots_dir.is_dir():
                try:
                    shutil.rmtree(self.snapshots_dir)
                except Exception as e:
                    logger.warning("Failed to delete snapshots directory: %s", e)


# Singleton instance management for FastAPI dependency injection
_vector_store_service_instance: Optional[VectorStoreService] = None
_singleton_lock: threading.Lock = threading.Lock()


def get_vector_store_service(
    dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    index_dir: Optional[Union[str, Path]] = _UNSET_INDEX_DIR,
) -> VectorStoreService:
    """Provides the shared singleton instance of VectorStoreService.

    Thread-safe lazy initialization within a single Python process.
    """
    global _vector_store_service_instance
    resolved_dir = DEFAULT_INDEX_DIR if index_dir is _UNSET_INDEX_DIR else index_dir
    if _vector_store_service_instance is None:
        with _singleton_lock:
            if _vector_store_service_instance is None:
                _vector_store_service_instance = VectorStoreService(
                    dimension=dimension,
                    index_dir=resolved_dir,
                )
    return _vector_store_service_instance


def reset_vector_store_service(purge_disk: bool = False) -> None:
    """Resets the singleton instance and optionally purges disk files.

    Args:
        purge_disk: If True, also purges persisted index files from disk.
    """
    global _vector_store_service_instance
    with _singleton_lock:
        if _vector_store_service_instance is not None:
            _vector_store_service_instance.clear()
            if purge_disk:
                _vector_store_service_instance.purge_disk()
            _vector_store_service_instance = None
        elif purge_disk:
            current = DEFAULT_INDEX_DIR / CURRENT_FILE_NAME
            snapshots = DEFAULT_INDEX_DIR / SNAPSHOTS_DIR_NAME
            if current.is_file():
                try:
                    current.unlink()
                except Exception:
                    pass
            if snapshots.is_dir():
                try:
                    shutil.rmtree(snapshots)
                except Exception:
                    pass
