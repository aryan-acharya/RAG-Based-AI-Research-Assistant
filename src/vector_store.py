"""FAISS Vector Store Module.

Manages indexing and similarity search over chunk vector embeddings
using FAISS (Facebook AI Similarity Search).
"""

from dataclasses import asdict, dataclass
import logging
from typing import Any, Dict, List, Sequence, Union

import faiss
import numpy as np

from src.chunker import TextChunk

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Represents a retrieved chunk along with its similarity score.

    Attributes:
        chunk: The retrieved TextChunk instance.
        score: The similarity score (cosine similarity when vectors are normalized).
    """

    chunk: TextChunk
    score: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert search result to a dictionary representation."""
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
        }


class FAISSVectorStore:
    """Stores text chunk embeddings and provides top-k similarity search via FAISS.

    Uses faiss.IndexFlatIP (Inner Product), which directly computes cosine similarity
    when vector embeddings are L2-normalized.
    """

    def __init__(self, dimension: int = 384) -> None:
        """Initializes the FAISS vector index.

        Args:
            dimension: Dimensionality of vector embeddings (default: 384 for all-MiniLM-L6-v2).

        Raises:
            TypeError: If dimension is not an integer.
            ValueError: If dimension is not a positive integer.
        """
        if not isinstance(dimension, int):
            raise TypeError(f"dimension must be an integer, got {type(dimension).__name__}.")
        if dimension <= 0:
            raise ValueError(f"dimension must be a positive integer, got {dimension}.")

        self.dimension: int = dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(dimension)
        self.chunks: List[TextChunk] = []

    @property
    def total_chunks(self) -> int:
        """Returns the total number of chunks currently indexed."""
        return len(self.chunks)

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> None:
        """Adds text chunks and their corresponding embeddings into the FAISS index.

        Args:
            chunks: A sequence of TextChunk instances to store.
            embeddings: 2D numpy array of embeddings with shape (len(chunks), dimension).

        Raises:
            TypeError: If inputs are of incorrect types.
            ValueError: If lengths do not match or vector dimensions are invalid.
        """
        if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)):
            raise TypeError(
                f"Expected chunks to be a Sequence of TextChunk, got {type(chunks).__name__}."
            )

        if not isinstance(embeddings, np.ndarray):
            raise TypeError(
                f"Expected embeddings to be a numpy.ndarray, got {type(embeddings).__name__}."
            )

        # Empty insertion is a no-op
        if len(chunks) == 0:
            return

        for idx, chunk in enumerate(chunks):
            if not isinstance(chunk, TextChunk):
                raise TypeError(
                    f"Item at index {idx} in chunks is not a TextChunk: {type(chunk).__name__}."
                )

        if embeddings.ndim != 2:
            raise ValueError(
                f"embeddings array must be 2-dimensional (N, {self.dimension}), got {embeddings.ndim}D."
            )

        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"Number of chunks ({len(chunks)}) does not match embedding count ({embeddings.shape[0]})."
            )

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension ({embeddings.shape[1]}) does not match index dimension ({self.dimension})."
            )

        contiguous_embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        self.index.add(contiguous_embeddings)
        self.chunks.extend(chunks)

        logger.info(
            "Added %d chunks to FAISS index. Total index count: %d",
            len(chunks),
            self.total_chunks,
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Searches the index for the top-k most similar chunks to a query vector.

        Args:
            query_embedding: 1D or 2D numpy array for the query vector.
            top_k: Maximum number of closest chunks to retrieve (default: 5).

        Returns:
            A list of SearchResult objects sorted in descending order of similarity score.
            Returns an empty list if the index has no indexed chunks.

        Raises:
            TypeError: If top_k is not an integer or query_embedding is not a numpy array.
            ValueError: If top_k <= 0 or query vector dimensions are incompatible.
        """
        if not isinstance(top_k, int):
            raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}.")

        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        if not isinstance(query_embedding, np.ndarray):
            raise TypeError(
                f"query_embedding must be a numpy.ndarray, got {type(query_embedding).__name__}."
            )

        # Handle 1D query array shape (dimension,) -> (1, dimension)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.ndim != 2 or query_embedding.shape[1] != self.dimension:
            raise ValueError(
                f"query_embedding must have shape (1, {self.dimension}) or ({self.dimension},), "
                f"got {query_embedding.shape}."
            )

        # If index is empty, gracefully return empty results
        if self.total_chunks == 0:
            return []

        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)

        # Cap k at available chunks to avoid requesting more slots than exist
        k_to_search = min(top_k, self.total_chunks)

        scores, indices = self.index.search(query_vec, k_to_search)

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append(SearchResult(chunk=self.chunks[idx], score=float(score)))

        return results

    def clear(self) -> None:
        """Clears all vectors and metadata from the index."""
        self.index.reset()
        self.chunks.clear()
