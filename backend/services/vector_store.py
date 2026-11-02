"""Vector Store Service Module.

Provides a thread-safe centralized backend service for managing the in-memory
FAISS vector store, tracking indexed document metadata, and executing similarity searches.

NOTE ON MULTI-PROCESS DEPLOYMENT:
The internal threading.Lock protects concurrent requests handled by threads within a
single Python process (such as FastAPI/Starlette threadpool workers). If Uvicorn is executed
with multiple worker processes (e.g. '--workers 4'), each worker process will maintain its own
independent in-memory index. In multi-worker deployments, inter-process synchronization or
disk-backed persistence is required.

NOTE ON TRANSACTIONALITY AND ROLLBACK:
Because the underlying FAISS index is an external C++ index that does not natively provide
ACID transaction management, the service implements best-effort rollback. If an unhandled exception
occurs during vector addition or chunk registration, newly added vector IDs are removed via
index.remove_ids() and appended chunk references are truncated to restore the vector store and
document ledger to their pre-insertion state.
"""

from collections import OrderedDict
import logging
import threading
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.chunker import TextChunk
from src.vector_store import FAISSVectorStore, SearchResult

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIMENSION: int = 384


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


class VectorStoreService:
    """Centralized service managing the shared in-memory FAISSVectorStore instance.

    Responsibilities:
    - Maintains a single FAISSVectorStore instance (dimension: 384).
    - Protects all vector store mutations and queries with a thread lock.
    - Tracks document-level index records (indexed filenames and chunk counts).
    - Prevents duplicate indexing of the same document.
    - Validates text chunks and embedding matrices before ingestion.
    - Provides semantic search capabilities delegating to FAISS.
    - Exposes index inspection and diagnostics.
    """

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        """Initializes the VectorStoreService with the configured embedding dimension.

        Args:
            dimension: Dimensionality of vector embeddings (default: 384 for all-MiniLM-L6-v2).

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

    def add_document(
        self,
        filename: str,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> int:
        """Adds a document's chunks and embedding vectors into the FAISS vector store.

        Validation pipeline:
        1. Validates and normalizes filename (rejects traversal, non-PDF, directory paths).
        2. Protects entire operation under the thread lock.
        3. Rejects duplicate indexing if the document is already indexed.
        4. Validates chunk collection (non-empty, all TextChunk instances, matching filename).
        5. Validates embedding matrix (2D, float32, matching row count, matching dimension, finite).
        6. Ingests vectors and chunks into FAISSVectorStore with best-effort rollback on failure.
        7. Records document metadata upon successful ingestion.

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
            except Exception as exc:
                # Rollback partial FAISS state if any vectors or chunks were added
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
                        "Critical: Rollback incomplete for document '%s' after insertion failure: %s",
                        clean_name,
                        "; ".join(rollback_errors),
                    )
                else:
                    logger.warning(
                        "Safely rolled back FAISS state for document '%s' after insertion failure.",
                        clean_name,
                    )
                raise

            # 5. Update document-level tracking metadata upon success
            self._document_chunk_counts[clean_name] = chunk_count

            logger.info(
                "Indexed document '%s' with %d chunks. Total indexed documents: %d, total chunks: %d",
                clean_name,
                chunk_count,
                len(self._document_chunk_counts),
                self._vector_store.total_chunks,
            )

            return chunk_count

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
        """Returns diagnostic and operational metadata about the in-memory vector store.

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

        Intended for testing and administrative state resets.
        """
        with self._lock:
            self._vector_store.clear()
            self._document_chunk_counts.clear()
            logger.info("VectorStoreService in-memory index and metadata have been cleared.")


# Singleton instance management for FastAPI dependency injection
_vector_store_service_instance: Optional[VectorStoreService] = None
_singleton_lock: threading.Lock = threading.Lock()


def get_vector_store_service() -> VectorStoreService:
    """Provides the shared singleton instance of VectorStoreService.

    Thread-safe lazy initialization within a single Python process.
    """
    global _vector_store_service_instance
    if _vector_store_service_instance is None:
        with _singleton_lock:
            if _vector_store_service_instance is None:
                _vector_store_service_instance = VectorStoreService()
    return _vector_store_service_instance


def reset_vector_store_service() -> None:
    """Resets the singleton instance and clears its state.

    Primarily used for test teardown and isolated test setups.
    """
    global _vector_store_service_instance
    with _singleton_lock:
        if _vector_store_service_instance is not None:
            _vector_store_service_instance.clear()
            _vector_store_service_instance = None

