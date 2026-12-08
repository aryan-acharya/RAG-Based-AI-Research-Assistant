"""Query router for grounded RAG question answering and diagnostics."""

import logging
import time
from typing import List, Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from backend.schemas import (
    CitationItem,
    DiagnosticsResponse,
    GenerationQueueDiagnostics,
    MemoryDiagnostics,
    OllamaDiagnostics,
    QueryQueueStatusResponse,
    QueryRequest,
    QueryResponse,
)
from backend.services.query import (
    InvalidQueryError,
    QueryCancelledError,
    QueryOllamaConnectionError,
    QueryOllamaModelNotFoundError,
    QueryOllamaTimeoutError,
    QueryService,
    QueryServiceError,
    get_memory_diagnostics,
    get_query_service,
)
from backend.services.vector_store import VectorStoreService, get_vector_store_service
from src.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.embedder import DEFAULT_MODEL_NAME as DEFAULT_EMBEDDER_MODEL
from src.rag_engine import (
    DEFAULT_KEEP_ALIVE,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    RAGEngineError,
    RAGResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Query"])


def get_query_service_instance() -> QueryService:
    """Dependency that provides the shared QueryService singleton."""
    return get_query_service()


def get_vector_store_instance() -> VectorStoreService:
    """Dependency that provides the shared VectorStoreService singleton."""
    return get_vector_store_service()


@router.get(
    "/diagnostics",
    response_model=DiagnosticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect backend, vector store, and Ollama diagnostics",
)
def get_diagnostics(
    test_generation: bool = Query(
        default=False,
        description="When true, runs a short live generation probe against Ollama.",
    ),
    model: Optional[str] = Query(
        default=None,
        description="Optional Ollama model name to check instead of the default model.",
    ),
    query_service: QueryService = Depends(get_query_service_instance),
    vector_store: VectorStoreService = Depends(get_vector_store_instance),
) -> DiagnosticsResponse:
    """Reports FastAPI, FAISS vector store, memory, queue, and Ollama availability diagnostics."""
    store_status = vector_store.get_status()
    if model is not None:
        ollama_diag = query_service.get_diagnostics(
            test_generation=test_generation,
            model_name=model,
        )
    else:
        ollama_diag = query_service.get_diagnostics(test_generation=test_generation)

    queue_status = (
        query_service.get_queue_status()
        if hasattr(query_service, "get_queue_status")
        else {}
    )
    gen_options = getattr(query_service, "generation_options", {}) or {}

    return DiagnosticsResponse(
        backend_status="healthy",
        application="RAG-Based AI Research Assistant",
        version="1.0.0",
        total_documents=store_status["total_documents"],
        total_chunks=store_status["total_chunks"],
        embedding_model=DEFAULT_EMBEDDER_MODEL,
        embedding_dimension=store_status["dimension"],
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        ollama=OllamaDiagnostics(**ollama_diag),
        default_model=getattr(query_service, "model_name", ollama_diag.get("configured_model")),
        default_top_k=getattr(query_service, "top_k", None),
        num_ctx=gen_options.get("num_ctx", DEFAULT_NUM_CTX),
        num_predict=gen_options.get("num_predict", DEFAULT_NUM_PREDICT),
        keep_alive=getattr(query_service, "keep_alive", DEFAULT_KEEP_ALIVE),
        memory=MemoryDiagnostics(**get_memory_diagnostics()),
        generation_queue=GenerationQueueDiagnostics(**queue_status),
    )


@router.get(
    "/query/status",
    response_model=QueryQueueStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect live LLM generation queue and host memory status",
)
def get_query_status(
    query_service: QueryService = Depends(get_query_service_instance),
) -> QueryQueueStatusResponse:
    """Reports live single-generation queue occupancy and memory snapshot."""
    queue_status = (
        query_service.get_queue_status()
        if hasattr(query_service, "get_queue_status")
        else {}
    )
    return QueryQueueStatusResponse(
        **queue_status,
        memory=MemoryDiagnostics(**get_memory_diagnostics()),
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Query indexed research documents using grounded RAG",
)
async def query_documents(
    raw_request: Request,
    request: QueryRequest,
    query_service: QueryService = Depends(get_query_service_instance),
) -> QueryResponse:
    """Answers a research question grounded strictly in indexed document passages.

    Uses an async FIFO single-slot generation queue so retrieval runs concurrently
    while Ollama inference executes one request at a time.

    Raises:
        HTTPException(400): If the question is empty or invalid.
        HTTPException(499): If the client disconnects or cancels while queued/generating.
        HTTPException(503): If Ollama is unreachable or the requested model is not found.
        HTTPException(504): If Ollama generation exceeds the configured timeout.
        HTTPException(500): If internal retrieval, embedding, or generation errors occur.
    """
    request_id = uuid.uuid4().hex[:12]
    t_route = time.perf_counter()

    clean_question = request.question.strip()
    if not clean_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace-only.",
        )

    target_model = request.model or getattr(query_service, "model_name", "configured model")
    logger.info(
        "[%s] POST /api/query received (question_len=%d, top_k=%s, model=%s)",
        request_id,
        len(clean_question),
        request.top_k,
        target_model,
    )

    try:
        if hasattr(query_service, "query_async"):
            response: RAGResponse = await query_service.query_async(
                question=clean_question,
                top_k=request.top_k,
                model=request.model,
                request_id=request_id,
                is_disconnected=raw_request.is_disconnected,
            )
        else:
            response = query_service.query(
                question=clean_question,
                top_k=request.top_k,
                model=request.model,
                request_id=request_id,
            )
    except QueryCancelledError as exc:
        logger.info("[%s] Client cancelled RAG query: %s", request_id, exc)
        raise HTTPException(
            status_code=499,
            detail=str(exc),
        ) from exc
    except InvalidQueryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (QueryOllamaTimeoutError, OllamaTimeoutError) as exc:
        logger.error("[%s] Ollama timeout during RAG query: %s", request_id, exc)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        ) from exc
    except (QueryOllamaConnectionError, OllamaConnectionError) as exc:
        logger.error("[%s] Ollama connection error during RAG query: %s", request_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not connect to the Ollama language model service. Please ensure Ollama is running.",
        ) from exc
    except (QueryOllamaModelNotFoundError, OllamaModelNotFoundError) as exc:
        logger.error("[%s] Ollama model not found during RAG query: %s", request_id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Language model '{target_model}' is not installed in Ollama. Please run 'ollama pull {target_model}'.",
        ) from exc
    except (QueryServiceError, RAGEngineError) as exc:
        logger.error("[%s] RAG engine generation failure: %s", request_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc) if "token limit" in str(exc).lower() else "An internal error occurred during query retrieval or language model generation.",
        ) from exc
    except Exception as exc:
        logger.error("[%s] Unexpected error during RAG query: %s", request_id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while processing your research question.",
        ) from exc

    t_ser = time.perf_counter()
    citations: List[CitationItem] = [
        CitationItem.from_retrieved_source(s) for s in response.cited_sources
    ]
    retrieved_chunks: List[CitationItem] = [
        CitationItem.from_retrieved_source(s) for s in response.sources
    ]
    timings = dict(getattr(response, "timings_ms", {}) or {})
    timings["serialization_ms"] = round((time.perf_counter() - t_ser) * 1000, 2)
    total_ms = round((time.perf_counter() - t_route) * 1000, 2)
    timings["route_total_ms"] = total_ms

    logger.info(
        "[%s] POST /api/query serialized in %.2fms (route_total=%.2fms)",
        request_id,
        timings["serialization_ms"],
        total_ms,
    )

    return QueryResponse(
        question=response.question,
        answer=response.answer,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
        model=response.model,
        total_citations=len(citations),
        total_retrieved=len(retrieved_chunks),
        request_id=getattr(response, "request_id", None) or request_id,
        processing_time_ms=total_ms,
        timings_ms=timings,
    )
