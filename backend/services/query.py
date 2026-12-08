"""Query Service Module for Grounded RAG Question Answering.

Coordinates query validation, query embedding, thread-safe vector retrieval
from VectorStoreService, grounded prompt construction, local LLM generation via
Ollama (Qwen3 4B), citation verification, and per-stage performance telemetry.
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from backend.services.vector_store import VectorStoreService, get_vector_store_service
from src.embedder import get_shared_embedder
from src.rag_engine import (
    DEFAULT_KEEP_ALIVE,
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_TIMEOUT,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    RAGEngine,
    RAGEngineError,
    RAGResponse,
    RetrievedSource,
    check_ollama_diagnostics,
    resolve_citations,
)

logger = logging.getLogger(__name__)


DEFAULT_QUERY_TEMPERATURE: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
DEFAULT_QUERY_GENERATION_OPTIONS: Dict[str, Any] = {
    "top_p": 0.95,
    "top_k": 20,
}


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


class QueryOllamaTimeoutError(QueryServiceError):
    """Raised when Ollama generation exceeds the configured timeout."""
    pass


class QueryService:
    """Service orchestrating grounded RAG query processing.

    Coordinates retrieval from the persistent VectorStoreService, builds
    grounded prompts, calls local Ollama models, verifies citations, and
    instruments each pipeline stage.
    """

    def __init__(
        self,
        vector_store_service: Optional[VectorStoreService] = None,
        embedder: Optional[Any] = None,
        model_name: str = DEFAULT_MODEL_NAME,
        ollama_host: Optional[str] = None,
        client: Optional[Any] = None,
        temperature: float = DEFAULT_QUERY_TEMPERATURE,
        top_k: int = DEFAULT_TOP_K,
        system_prompt: Optional[str] = None,
        generation_options: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        keep_alive: Optional[str] = None,
    ) -> None:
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
        self.generation_options: Dict[str, Any] = (
            dict(DEFAULT_QUERY_GENERATION_OPTIONS)
            if generation_options is None
            else generation_options
        )
        self.timeout: float = DEFAULT_OLLAMA_TIMEOUT if timeout is None else float(timeout)
        self.keep_alive: str = keep_alive or DEFAULT_KEEP_ALIVE
        self._rag_engine_cache: Optional[RAGEngine] = None
        self._engine_lock = threading.Lock()

    def _get_vector_store_service(self) -> VectorStoreService:
        """Resolves the VectorStoreService instance."""
        if self._vector_store_service is not None:
            return self._vector_store_service
        return get_vector_store_service()

    def _get_embedder(self) -> Any:
        """Lazily resolves the shared Embedder instance to avoid cold-start overhead."""
        if self._embedder is not None:
            return self._embedder
        self._embedder = get_shared_embedder()
        return self._embedder

    def _get_rag_engine(self) -> RAGEngine:
        """Returns a configured RAGEngine referencing the current FAISS vector store."""
        vector_store_svc = self._get_vector_store_service()
        embedder = self._get_embedder()
        with self._engine_lock:
            if (
                self._rag_engine_cache is None
                or self._rag_engine_cache.vector_store is not vector_store_svc._vector_store
                or self._rag_engine_cache.embedder is not embedder
            ):
                self._rag_engine_cache = RAGEngine(
                    vector_store=vector_store_svc._vector_store,
                    embedder=embedder,
                    model_name=self.model_name,
                    ollama_host=self.ollama_host,
                    client=self._client,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    system_prompt=self.system_prompt,
                    generation_options=self.generation_options,
                    timeout=self.timeout,
                    keep_alive=self.keep_alive,
                )
            return self._rag_engine_cache

    def get_diagnostics(self, test_generation: bool = False) -> Dict[str, Any]:
        """Returns diagnostics for Ollama availability, model presence, and optional generation."""
        return check_ollama_diagnostics(
            ollama_host=self.ollama_host,
            model_name=self.model_name,
            run_generation_test=test_generation,
        )

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> RAGResponse:
        """Executes a grounded RAG query over indexed document passages with stage timing."""
        corr_id = request_id or uuid.uuid4().hex[:12]
        t_total = time.perf_counter()
        timings: Dict[str, float] = {}

        # Stage 1: Request & Query Validation
        t_val = time.perf_counter()
        if not isinstance(question, str):
            raise InvalidQueryError(f"Question must be a string, got {type(question).__name__}.")

        cleaned_question = question.strip()
        if not cleaned_question:
            raise InvalidQueryError("Question cannot be empty or whitespace-only.")

        effective_top_k = self.top_k if top_k is None else top_k
        if not isinstance(effective_top_k, int) or effective_top_k <= 0:
            raise InvalidQueryError(f"top_k must be a positive integer, got {effective_top_k}.")
        timings["validation_ms"] = round((time.perf_counter() - t_val) * 1000, 2)

        logger.info(
            "[%s] Query received: question_len=%d top_k=%d model=%s",
            corr_id,
            len(cleaned_question),
            effective_top_k,
            self.model_name,
        )

        vector_store_svc = self._get_vector_store_service()

        # Guard: empty vector store (avoid unnecessary embedding / Ollama calls)
        if vector_store_svc.total_chunks == 0:
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
            logger.warning(
                "[%s] Query short-circuited: vector store has 0 chunks (total_ms=%.2f).",
                corr_id,
                timings["total_ms"],
            )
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
                timings_ms=timings,
                request_id=corr_id,
            )

        # Stage 2 & 3: Query Embedding + FAISS Retrieval
        embedder = self._get_embedder()
        try:
            t_emb = time.perf_counter()
            query_vec = embedder.embed_query(cleaned_question)
            timings["embedding_ms"] = round((time.perf_counter() - t_emb) * 1000, 2)

            t_ret = time.perf_counter()
            with vector_store_svc._lock:
                search_results = vector_store_svc._vector_store.search(
                    query_vec, top_k=effective_top_k
                )
            timings["retrieval_ms"] = round((time.perf_counter() - t_ret) * 1000, 2)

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
            logger.error(
                "[%s] Retrieval failed during query embedding or vector search: %s",
                corr_id,
                exc,
                exc_info=True,
            )
            raise QueryServiceError(f"Retrieval failed: {exc}") from exc

        logger.info(
            "[%s] Retrieval complete: embedding_ms=%.2f retrieval_ms=%.2f retrieved_chunks=%d",
            corr_id,
            timings["embedding_ms"],
            timings["retrieval_ms"],
            len(sources),
        )

        # Guard: zero matching passages retrieved
        if not sources:
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
            logger.info("[%s] No matching passages found (total_ms=%.2f).", corr_id, timings["total_ms"])
            return RAGResponse(
                question=cleaned_question,
                answer="No relevant document passages were found to answer your question.",
                sources=[],
                model=self.model_name,
                cited_sources=[],
                raw_prompt=None,
                timings_ms=timings,
                request_id=corr_id,
            )

        # Stage 4: Grounded Prompt Construction
        t_ctx = time.perf_counter()
        rag_engine = self._get_rag_engine()
        prompt = rag_engine.construct_prompt(cleaned_question, sources)
        timings["context_ms"] = round((time.perf_counter() - t_ctx) * 1000, 2)

        logger.info(
            "[%s] Context prepared: context_ms=%.2f prompt_chars=%d",
            corr_id,
            timings["context_ms"],
            len(prompt),
        )

        # Stage 5: Ollama Generation (outside vector store lock)
        try:
            generated_answer, ollama_metrics = rag_engine._call_ollama_with_metrics(
                prompt, request_id=corr_id
            )
            timings.update(ollama_metrics)
        except OllamaTimeoutError as exc:
            raise QueryOllamaTimeoutError(str(exc)) from exc
        except OllamaConnectionError as exc:
            raise QueryOllamaConnectionError(str(exc)) from exc
        except OllamaModelNotFoundError as exc:
            raise QueryOllamaModelNotFoundError(str(exc)) from exc
        except RAGEngineError as exc:
            raise QueryServiceError(str(exc)) from exc
        except Exception as exc:
            logger.error(
                "[%s] Unexpected error during language model generation: %s",
                corr_id,
                exc,
                exc_info=True,
            )
            raise QueryServiceError(f"Language model generation failed: {exc}") from exc

        # Stage 6: Citation Resolution & Verification
        t_cit = time.perf_counter()
        cited_sources = resolve_citations(generated_answer, sources)
        timings["citation_ms"] = round((time.perf_counter() - t_cit) * 1000, 2)
        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)

        logger.info(
            "[%s] Query finished: ollama_ms=%.2f citation_ms=%.2f cited=%d total_ms=%.2f",
            corr_id,
            timings.get("ollama_roundtrip_ms", 0.0),
            timings["citation_ms"],
            len(cited_sources),
            timings["total_ms"],
        )

        return RAGResponse(
            question=cleaned_question,
            answer=generated_answer,
            sources=sources,
            model=self.model_name,
            cited_sources=cited_sources,
            raw_prompt=prompt,
            timings_ms=timings,
            request_id=corr_id,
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
    """Provides the shared singleton instance of QueryService."""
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
