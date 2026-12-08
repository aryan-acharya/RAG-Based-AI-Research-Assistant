"""Embedding Generation Module.

Generates dense semantic vector embeddings for text chunks and queries
using Sentence Transformers.
"""

from functools import lru_cache
import logging
import threading
from typing import Any, List, Optional, Sequence, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from src.chunker import TextChunk

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def _load_model(model_name: str, device: Optional[str] = None) -> SentenceTransformer:
    """Loads and caches the SentenceTransformer model in memory.

    Using lru_cache prevents reloading weights from disk/cache on subsequent calls
    or across multiple class instances.
    """
    logger.info("Loading SentenceTransformer model '%s'...", model_name)
    return SentenceTransformer(model_name, device=device)


class Embedder:
    """Generates numerical vector embeddings for text chunks and queries.

    Attributes:
        model_name: Hugging Face model identifier.
        normalize: If True, L2-normalizes vector embeddings to unit length.
        dimension: Dimensionality of the resulting embeddings (e.g., 384).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        normalize: bool = True,
        device: Optional[str] = None,
    ) -> None:
        """Initializes the Embedder with the specified model.

        Args:
            model_name: Pretrained Sentence Transformer model identifier.
            normalize: Whether to L2-normalize vectors (recommended for cosine similarity).
            device: Computing device ('cpu', 'cuda', etc.). If None, auto-selects.
        """
        self.model_name = model_name
        self.normalize = normalize
        self._model = _load_model(model_name, device=device)
        if hasattr(self._model, "get_embedding_dimension"):
            self.dimension: int = int(self._model.get_embedding_dimension())
        else:
            self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_chunks(
        self,
        chunks: Sequence[Union[TextChunk, str]],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Generates embeddings for a sequence of TextChunk objects or strings.

        Args:
            chunks: A sequence of TextChunk instances or plain text strings.
            batch_size: Number of texts processed per forward pass.

        Returns:
            A 2D float32 numpy array of shape (N, dimension).
            Returns an empty array of shape (0, dimension) if chunks is empty.

        Raises:
            TypeError: If input is not a sequence or contains unsupported types.
            ValueError: If any chunk has empty or whitespace-only text.
        """
        if not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)):
            raise TypeError(
                f"Expected a Sequence of TextChunk or str, got {type(chunks).__name__} instead."
            )

        if len(chunks) == 0:
            return np.empty((0, self.dimension), dtype=np.float32)

        extracted_texts: List[str] = []
        for idx, item in enumerate(chunks):
            if isinstance(item, TextChunk):
                text = item.text
            elif isinstance(item, str):
                text = item
            else:
                raise TypeError(
                    f"Item at index {idx} must be a TextChunk or str, got {type(item).__name__}."
                )

            if not text or not text.strip():
                raise ValueError(
                    f"Item at index {idx} contains empty or whitespace-only text."
                )

            extracted_texts.append(text)

        embeddings = self._model.encode(
            extracted_texts,
            batch_size=batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return np.ascontiguousarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Generates an embedding vector for a single user query.

        Args:
            query: The user question or search phrase.

        Returns:
            A 2D float32 numpy array of shape (1, dimension).

        Raises:
            TypeError: If query is not a string.
            ValueError: If query is empty or whitespace-only.
        """
        if not isinstance(query, str):
            raise TypeError(f"Query must be a string, got {type(query).__name__}.")

        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query string cannot be empty or whitespace-only.")

        embedding = self._model.encode(
            [cleaned_query],
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return np.ascontiguousarray(embedding, dtype=np.float32)


_shared_embedder_instance: Optional[Embedder] = None
_shared_embedder_lock = threading.Lock()


def get_shared_embedder(
    model_name: str = DEFAULT_MODEL_NAME,
    normalize: bool = True,
    device: Optional[str] = None,
) -> Embedder:
    """Returns a thread-safe shared Embedder singleton for the default configuration."""
    global _shared_embedder_instance
    if (
        model_name == DEFAULT_MODEL_NAME
        and normalize is True
        and device is None
    ):
        if _shared_embedder_instance is None:
            with _shared_embedder_lock:
                if _shared_embedder_instance is None:
                    _shared_embedder_instance = Embedder(
                        model_name=model_name,
                        normalize=normalize,
                        device=device,
                    )
        return _shared_embedder_instance
    return Embedder(model_name=model_name, normalize=normalize, device=device)
