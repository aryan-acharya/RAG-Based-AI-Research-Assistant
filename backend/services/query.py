"""Query Service Module for Grounded RAG Question Answering (Milestone 5.6).

Coordinates query validation, query embedding, thread-safe vector retrieval
from VectorStoreService, grounded prompt construction, local LLM generation via
Ollama (Qwen3 4B), and citation verification.
"""

import logging
import threading
from typing import Any, Dict, List, Optional, Sequence, Union

from backend.services.vector_store import VectorStoreService, get_vector_store_service
from src.rag_engine import (
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    RAGEngine,
    RAGEngineError,
    RAGResponse,
    RetrievedSource,
    format_context_passages,
    resolve_citations,
)

logger = logging.getLogger(__name__)


class QueryServiceError(Exception):
    """Base exception for errors originating in QueryService."""
    pass


class InvalidQueryError(QueryServiceError):
    """Raised when a question or query parameter is invalid."""
    pass


class QueryOllamaConnectionError(QueryServiceError):
    """Raised when the Ollama service cannot be reached."""
    pass


class QueryOllamaModelNotFoundError(QueryServiceError):
    """Raised when the requested model is not installed in Ollama."""
    pass


class QueryService:
    """Service orchestrating grounded RAG query processing.

    Coordinates retrieval from the persistent VectorStoreService, builds
    grounded prompts, calls local Ollama models, and verifies citations.
    """

    def __init__(
        self,
        vector_store_service: Optional[VectorStoreService] = None,
        embedder: Optional[Any] = None,
        model_name: str = DEFAULT_MODEL_NAME,
        ollama_host: Optional[str] = None,
        client: Optional[Any] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k: int = DEFAULT_TOP_K,
        system_prompt: Optional[str] = None,
        generation_options: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initializes the QueryService.

        Args:
            vector_store_service: VectorStoreService instance. If None, resolves
                the global singleton via get_vector_store_service().
            embedder: Optional Embedder instance. If None, lazily initialized on demand.
            model_name: Name of the Ollama model (default: 'qwen3:4b').
            ollama_host: URL of the Ollama server (default: 'http://localhost:11434').
            client: Optional pre-configured Ollama client or mock.
            temperature: LLM temperature (default: 0.0 for factual grounding).
            top_k: Default number of top passages to retrieve (default: 5).
            system_prompt: Optional custom system instructions.
            generation_options: Optional additional options for Ollama generation.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")
        if not isinstance(temperature, (int, float)) or temperature < 0.0:
            raise ValueError(f"temperature must be a non-negative number, got {temperature}.")

        self._vector_store_service: Optional[VectorStoreService] = vector_store_service
        self._embedder: Optional[Any] = embedder
        self.model_name: str = model_name.strip()
        self.ollama_host: str = ollama_host or DEFAULT_OLLAMA_HOST
        self._client: Optional[Any] = client
        self.temperature: float = float(temperature)
        self.top_k: int = top_k
        self.system_prompt: str = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.generation_options: Dict[str, Any] = generation_options or {}

    def _get_vector_store_service(self) -> VectorStoreService:
        """Resolves the VectorStoreService instance."""
        if self._vector_store_service is not None:
            return self._vector_store_service
        return get_vector_store_service()

    def _get_embedder(self) -> Any:
        """Lazily resolves the Embedder instance to avoid cold-start overhead."""
        if self._embedder is not None:
            return self._embedder
        from src.embedder import Embedder
        self._embedder = Embedder()
        return self._embedder

    def _get_rag_engine(self) -> RAGEngine:
        """Instantiates an configured RAGEngine referencing the underlying FAISS store."""
        vector_store_svc = self._get_vector_store_service()
        embedder = self._get_embedder()
        return RAGEngine(
            vector_store=vector_store_svc._vector_store,
            embedder=embedder,
            model_name=self.model_name,
            ollama_host=self.ollama_host,
            client=self._client,
            temperature=self.temperature,
            top_k=self.top_k,
            system_prompt=self.system_prompt,
            generation_options=self.generation_options,
        )

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
    ) -> RAGResponse:
        """Executes a grounded RAG query over indexed document passages.

        Pipeline:
        1. Validates user question and top_k.
        2. Inspects vector store chunk count. If empty, returns grounded explanation.
        3. Retrieves relevant chunks via Embedder and FAISS under service lock.
        4. If zero chunks match, returns grounded explanation.
        5. Formats grounded prompt with structured context passages.
        6. Queries local Ollama model outside the lock.
        7. Resolves verified citations against genuine retrieved passages.

        Args:
            question: The research question string.
            top_k: Optional override for the number of chunks to retrieve.

        Returns:
            RAGResponse containing generated answer, verified source citations,
            and model name.

        Raises:
            InvalidQueryError: If question is empty or whitespace-only, or top_k is invalid.
            QueryOllamaConnectionError: If the Ollama server is unreachable.
            QueryOllamaModelNotFoundError: If the configured model is not installed.
            QueryServiceError: If an error occurs during retrieval or generation.
        """
        if not isinstance(question, str):
            raise InvalidQueryError(f"Question must be a string, got {type(question).__name__}.")

        cleaned_question = question.strip()
        if not cleaned_question:
            raise InvalidQueryError("Question cannot be empty or whitespace-only.")

        effective_top_k = self.top_k if top_k is None else top_k
        if not isinstance(effective_top_k, int) or effective_top_k <= 0:
            raise InvalidQueryError(f"top_k must be a positive integer, got {effective_top_k}.")

        vector_store_svc = self._get_vector_store_service()

        # Guard: empty vector store
        if vector_store_svc.total_chunks == 0:
            logger.warning("Query received but vector store contains zero chunks.")
            return RAGResponse(
                question=cleaned_question,
                answer=(
                    "The document vector store contains no indexed passages. "
                    "Please upload and index a PDF document before asking questions."
                ),
                sources=[],
                model=self.model_name,
                cited_sources=[],
                raw_prompt=None,
            )

        embedder = self._get_embedder()

        # Thread-safe retrieval under lock to avoid racing concurrent ingestion/clear
        try:
            with vector_store_svc._lock:
                query_vec = embedder.embed_query(cleaned_question)
                search_results = vector_store_svc._vector_store.search(
                    query_vec, top_k=effective_top_k
                )

            sources: List[RetrievedSource] = []
            for idx, sr in enumerate(search_results, start=1):
                sources.append(
                    RetrievedSource(
                        source_id=f"Source {idx}",
                        source=sr.chunk.source,
                        page_number=sr.chunk.page_number,
                        chunk_id=sr.chunk.chunk_id,
                        text=sr.chunk.text,
                        score=float(sr.score),
                        chunk_index=sr.chunk.chunk_index,
                    )
                )
        except Exception as exc:
            logger.error("Retrieval failed during query embedding or vector search: %s", exc, exc_info=True)
            raise QueryServiceError(f"Retrieval failed: {exc}") from exc

        # Guard: zero matching passages retrieved
        if not sources:
            logger.info("No matching passages found for query: %s", cleaned_question)
            return RAGResponse(
                question=cleaned_question,
                answer="No relevant document passages were found to answer your question.",
                sources=[],
                model=self.model_name,
                cited_sources=[],
                raw_prompt=None,
            )

        # Build grounded prompt
        rag_engine = self._get_rag_engine()
        prompt = rag_engine.construct_prompt(cleaned_question, sources)

        # Call Ollama outside the lock
        try:
            generated_answer = rag_engine._call_ollama(prompt)
        except OllamaConnectionError as exc:
            raise QueryOllamaConnectionError(str(exc)) from exc
        except OllamaModelNotFoundError as exc:
            raise QueryOllamaModelNotFoundError(str(exc)) from exc
        except RAGEngineError as exc:
            raise QueryServiceError(str(exc)) from exc
        except Exception as exc:
            logger.error("Unexpected error during language model generation: %s", exc, exc_info=True)
            raise QueryServiceError(f"Language model generation failed: {exc}") from exc

        return RAGResponse(
            question=cleaned_question,
            answer=generated_answer,
            sources=sources,
            model=self.model_name,
            raw_prompt=prompt,
        )


# Singleton instance management for FastAPI dependency injection
_query_service_instance: Optional[QueryService] = None
_query_service_lock: threading.Lock = threading.Lock()


def get_query_service(
    vector_store_service: Optional[VectorStoreService] = None,
    embedder: Optional[Any] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    ollama_host: Optional[str] = None,
    client: Optional[Any] = None,
) -> QueryService:
    """Provides the shared singleton instance of QueryService.

    Thread-safe lazy initialization within a single Python process.
    """
    global _query_service_instance
    if _query_service_instance is None:
        with _query_service_lock:
            if _query_service_instance is None:
                _query_service_instance = QueryService(
                    vector_store_service=vector_store_service,
                    embedder=embedder,
                    model_name=model_name,
                    ollama_host=ollama_host,
                    client=client,
                )
    return _query_service_instance


def reset_query_service() -> None:
    """Resets the singleton instance for test teardown and test isolation."""
    global _query_service_instance
    with _query_service_lock:
        _query_service_instance = None

