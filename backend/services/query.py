"""Query Service Module for Grounded RAG Question Answering.

Coordinates query validation, query embedding, thread-safe vector retrieval
from VectorStoreService, single-generation FIFO concurrency control, grounded
prompt construction, local LLM generation via Ollama, citation verification,
and memory/stage performance telemetry.
"""

import asyncio
from collections import deque
import logging
import os
import threading
import time
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple
import uuid

import anyio

from backend.services.vector_store import VectorStoreService, get_vector_store_service
from src.embedder import get_shared_embedder
from src.rag_engine import (
    DEFAULT_FAST_MODEL_NAME,
    DEFAULT_KEEP_ALIVE,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_TIMEOUT,
    DEFAULT_SYSTEM_PROMPT,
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


def _parse_optional_bool_env(name: str) -> Optional[bool]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in ("false", "0", "no", "off"):
        return False
    if val in ("true", "1", "yes", "on"):
        return True
    return None


DEFAULT_QUERY_THINK: Optional[bool] = _parse_optional_bool_env("OLLAMA_THINK")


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


class QueryCancelledError(QueryServiceError):
    """Raised when the client disconnects or cancels while waiting in the generation queue."""
    pass


def get_memory_diagnostics() -> Dict[str, Any]:
    """Collects host and process memory metrics (in MB) safely."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        return {
            "total_ram_mb": round(vm.total / (1024 * 1024), 1),
            "available_ram_mb": round(vm.available / (1024 * 1024), 1),
            "used_ram_percent": round(float(vm.percent), 1),
            "process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        }
    except Exception:
        return {
            "total_ram_mb": None,
            "available_ram_mb": None,
            "used_ram_percent": None,
            "process_rss_mb": None,
        }


class GenerationQueueManager:
    """FIFO single-slot async concurrency gate for Ollama generation requests.

    Guarantees at most one active Ollama generation executes at any moment so an
    8 GB RAM laptop never runs competing LLM inferences concurrently. Supports
    cancellation while waiting in the queue and reliable cleanup on errors/timeouts.
    """

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._active_id: Optional[str] = None
        self._active_started_at: Optional[float] = None
        self._waiters: Deque[Tuple[str, asyncio.Event]] = deque()
        self._cancelled_ids: set[str] = set()

    def _ensure_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            # New event loop (e.g. separate pytest asyncio.run calls) -> clean state
            self._loop = loop
            self._active_id = None
            self._active_started_at = None
            self._waiters.clear()
            self._cancelled_ids.clear()

    def get_status(self) -> Dict[str, Any]:
        """Returns current generation queue diagnostics."""
        # Safe snapshot across threads/coroutines
        active_id = self._active_id
        started = self._active_started_at
        active_elapsed_ms = (
            round((time.perf_counter() - started) * 1000, 1)
            if active_id is not None and started is not None
            else None
        )
        waiting_ids = [
            req_id for req_id, _ in list(self._waiters) if req_id not in self._cancelled_ids
        ]
        return {
            "max_concurrent_generations": 1,
            "active_generations": 1 if active_id is not None else 0,
            "queued_requests": len(waiting_ids),
            "active_request_id": active_id,
            "waiting_request_ids": waiting_ids,
            "active_elapsed_ms": active_elapsed_ms,
        }

    async def acquire(
        self,
        request_id: str,
        is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
        poll_interval: float = 0.15,
    ) -> float:
        """Waits in FIFO order until the single generation slot is available.

        Returns:
            Time spent waiting in the queue in milliseconds.

        Raises:
            QueryCancelledError: If client disconnects while queued.
        """
        self._ensure_loop()
        t_wait = time.perf_counter()

        if self._active_id is None and not self._waiters:
            self._active_id = request_id
            self._active_started_at = time.perf_counter()
            return 0.0

        event = asyncio.Event()
        entry = (request_id, event)
        self._waiters.append(entry)
        position = len(self._waiters)
        logger.info(
            "[%s] Queued for Ollama generation (queue_position=%d)",
            request_id,
            position,
        )

        try:
            while not event.is_set():
                if is_disconnected is not None and await is_disconnected():
                    self._cancelled_ids.add(request_id)
                    try:
                        self._waiters.remove(entry)
                    except ValueError:
                        pass
                    logger.info("[%s] Client disconnected while waiting in generation queue.", request_id)
                    raise QueryCancelledError("Request was cancelled while waiting in the generation queue.")

                try:
                    await asyncio.wait_for(event.wait(), timeout=poll_interval)
                except asyncio.TimeoutError:
                    continue

            # If we were granted the slot just as disconnect happened
            if is_disconnected is not None and await is_disconnected():
                self.release(request_id)
                raise QueryCancelledError("Request was cancelled before generation started.")

            return round((time.perf_counter() - t_wait) * 1000, 2)
        except asyncio.CancelledError:
            self._cancelled_ids.add(request_id)
            try:
                self._waiters.remove(entry)
            except ValueError:
                pass
            if self._active_id == request_id:
                self.release(request_id)
            raise

    def release(self, request_id: str) -> None:
        """Releases the generation slot and wakes the next non-cancelled FIFO waiter."""
        if self._active_id != request_id:
            return

        self._active_id = None
        self._active_started_at = None

        while self._waiters:
            next_id, next_event = self._waiters.popleft()
            if next_id in self._cancelled_ids:
                self._cancelled_ids.discard(next_id)
                continue
            self._active_id = next_id
            self._active_started_at = time.perf_counter()
            next_event.set()
            return


class QueryService:
    """Service orchestrating grounded RAG query processing.

    Coordinates retrieval from the persistent VectorStoreService, single-generation
    concurrency control, grounded prompt construction, local Ollama inference,
    and verified citation resolution.
    """

    def __init__(
        self,
        vector_store_service: Optional[VectorStoreService] = None,
        embedder: Optional[Any] = None,
        model_name: str = DEFAULT_FAST_MODEL_NAME,
        ollama_host: Optional[str] = None,
        client: Optional[Any] = None,
        temperature: float = DEFAULT_QUERY_TEMPERATURE,
        top_k: int = DEFAULT_TOP_K,
        system_prompt: Optional[str] = None,
        generation_options: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        keep_alive: Optional[str] = None,
        think: Optional[bool] = DEFAULT_QUERY_THINK,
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
        self.timeout: Optional[float] = timeout
        self.keep_alive: str = keep_alive or DEFAULT_KEEP_ALIVE
        self.think: Optional[bool] = think
        self._rag_engines: Dict[str, RAGEngine] = {}
        self._engine_lock = threading.Lock()
        self._sync_gen_lock = threading.Lock()
        self.generation_queue = GenerationQueueManager()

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

    def _get_rag_engine(self, model_name: Optional[str] = None) -> RAGEngine:
        """Returns a cached RAGEngine configured for the requested model."""
        target_model = (model_name or self.model_name).strip()
        if not target_model:
            raise InvalidQueryError("Model name cannot be empty or whitespace-only.")

        vector_store_svc = self._get_vector_store_service()
        embedder = self._get_embedder()

        with self._engine_lock:
            cached = self._rag_engines.get(target_model)
            if (
                cached is None
                or cached.vector_store is not vector_store_svc._vector_store
                or cached.embedder is not embedder
            ):
                cached = RAGEngine(
                    vector_store=vector_store_svc._vector_store,
                    embedder=embedder,
                    model_name=target_model,
                    ollama_host=self.ollama_host,
                    client=self._client,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    system_prompt=self.system_prompt,
                    generation_options=self.generation_options,
                    timeout=self.timeout,
                    keep_alive=self.keep_alive,
                    think=self.think,
                )
                self._rag_engines[target_model] = cached
            return cached

    def get_diagnostics(
        self,
        test_generation: bool = False,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Returns diagnostics for Ollama availability, model presence, and optional generation."""
        target_model = (model_name or self.model_name).strip()
        return check_ollama_diagnostics(
            ollama_host=self.ollama_host,
            model_name=target_model,
            run_generation_test=test_generation,
        )

    def get_queue_status(self) -> Dict[str, Any]:
        """Returns live generation queue concurrency metrics."""
        return self.generation_queue.get_status()

    def _validate_and_retrieve(
        self,
        question: str,
        top_k: Optional[int],
        model: Optional[str],
        corr_id: str,
    ) -> Tuple[str, int, str, List[RetrievedSource], Dict[str, float], Optional[RAGResponse]]:
        """Validates inputs and executes embedding + FAISS retrieval (never blocks on Ollama)."""
        t_total = time.perf_counter()
        timings: Dict[str, float] = {}

        t_val = time.perf_counter()
        if not isinstance(question, str):
            raise InvalidQueryError(f"Question must be a string, got {type(question).__name__}.")

        cleaned_question = question.strip()
        if not cleaned_question:
            raise InvalidQueryError("Question cannot be empty or whitespace-only.")

        effective_top_k = self.top_k if top_k is None else top_k
        if not isinstance(effective_top_k, int) or effective_top_k <= 0:
            raise InvalidQueryError(f"top_k must be a positive integer, got {effective_top_k}.")

        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise InvalidQueryError("model must be a non-empty string when provided.")
            effective_model = model.strip()
        else:
            effective_model = self.model_name
        timings["validation_ms"] = round((time.perf_counter() - t_val) * 1000, 2)

        logger.info(
            "[%s] Query received: question_len=%d top_k=%d model=%s",
            corr_id,
            len(cleaned_question),
            effective_top_k,
            effective_model,
        )

        vector_store_svc = self._get_vector_store_service()

        if vector_store_svc.total_chunks == 0:
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
            logger.warning(
                "[%s] Query short-circuited: vector store has 0 chunks (total_ms=%.2f).",
                corr_id,
                timings["total_ms"],
            )
            return (
                cleaned_question,
                effective_top_k,
                effective_model,
                [],
                timings,
                RAGResponse(
                    question=cleaned_question,
                    answer=(
                        "The document vector store contains no indexed passages. "
                        "Please upload and index a PDF document before asking questions."
                    ),
                    sources=[],
                    model=effective_model,
                    cited_sources=[],
                    raw_prompt=None,
                    timings_ms=timings,
                    request_id=corr_id,
                ),
            )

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

        if not sources:
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)
            logger.info("[%s] No matching passages found (total_ms=%.2f).", corr_id, timings["total_ms"])
            return (
                cleaned_question,
                effective_top_k,
                effective_model,
                [],
                timings,
                RAGResponse(
                    question=cleaned_question,
                    answer="No relevant document passages were found to answer your question.",
                    sources=[],
                    model=effective_model,
                    cited_sources=[],
                    raw_prompt=None,
                    timings_ms=timings,
                    request_id=corr_id,
                ),
            )

        return cleaned_question, effective_top_k, effective_model, sources, timings, None

    def _run_generation_and_citations(
        self,
        cleaned_question: str,
        effective_model: str,
        sources: List[RetrievedSource],
        timings: Dict[str, float],
        corr_id: str,
        t_total_start: float,
    ) -> RAGResponse:
        """Builds grounded prompt, calls Ollama, and resolves verified citations."""
        t_ctx = time.perf_counter()
        rag_engine = self._get_rag_engine(model_name=effective_model)
        prompt = rag_engine.construct_prompt(cleaned_question, sources)
        timings["context_ms"] = round((time.perf_counter() - t_ctx) * 1000, 2)

        logger.info(
            "[%s] Context prepared: model=%s context_ms=%.2f prompt_chars=%d",
            corr_id,
            effective_model,
            timings["context_ms"],
            len(prompt),
        )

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

        t_cit = time.perf_counter()
        cited_sources = resolve_citations(generated_answer, sources)
        timings["citation_ms"] = round((time.perf_counter() - t_cit) * 1000, 2)
        timings["total_ms"] = round((time.perf_counter() - t_total_start) * 1000, 2)

        logger.info(
            "[%s] Query finished: model=%s queue_ms=%.2f ollama_ms=%.2f citation_ms=%.2f cited=%d total_ms=%.2f",
            corr_id,
            effective_model,
            timings.get("queue_wait_ms", 0.0),
            timings.get("ollama_roundtrip_ms", 0.0),
            timings["citation_ms"],
            len(cited_sources),
            timings["total_ms"],
        )

        return RAGResponse(
            question=cleaned_question,
            answer=generated_answer,
            sources=sources,
            model=effective_model,
            cited_sources=cited_sources,
            raw_prompt=prompt,
            timings_ms=timings,
            request_id=corr_id,
        )

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        model: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> RAGResponse:
        """Synchronous grounded RAG query with single-generation lock protection."""
        corr_id = request_id or uuid.uuid4().hex[:12]
        t_total = time.perf_counter()
        cleaned_question, _, effective_model, sources, timings, early_response = (
            self._validate_and_retrieve(question, top_k, model, corr_id)
        )
        if early_response is not None:
            return early_response

        t_q = time.perf_counter()
        with self._sync_gen_lock:
            timings["queue_wait_ms"] = round((time.perf_counter() - t_q) * 1000, 2)
            return self._run_generation_and_citations(
                cleaned_question=cleaned_question,
                effective_model=effective_model,
                sources=sources,
                timings=timings,
                corr_id=corr_id,
                t_total_start=t_total,
            )

    async def query_async(
        self,
        question: str,
        top_k: Optional[int] = None,
        model: Optional[str] = None,
        request_id: Optional[str] = None,
        is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
    ) -> RAGResponse:
        """Async grounded RAG query with FIFO single-generation concurrency queue."""
        corr_id = request_id or uuid.uuid4().hex[:12]
        t_total = time.perf_counter()

        cleaned_question, _, effective_model, sources, timings, early_response = (
            await anyio.to_thread.run_sync(
                self._validate_and_retrieve, question, top_k, model, corr_id
            )
        )
        if early_response is not None:
            return early_response

        queue_wait_ms = await self.generation_queue.acquire(
            request_id=corr_id,
            is_disconnected=is_disconnected,
        )
        timings["queue_wait_ms"] = queue_wait_ms

        try:
            return await anyio.to_thread.run_sync(
                self._run_generation_and_citations,
                cleaned_question,
                effective_model,
                sources,
                timings,
                corr_id,
                t_total,
            )
        finally:
            self.generation_queue.release(corr_id)


# Singleton instance management for FastAPI dependency injection
_query_service_instance: Optional[QueryService] = None
_query_service_lock: threading.Lock = threading.Lock()


def get_query_service(
    vector_store_service: Optional[VectorStoreService] = None,
    embedder: Optional[Any] = None,
    model_name: str = DEFAULT_FAST_MODEL_NAME,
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
