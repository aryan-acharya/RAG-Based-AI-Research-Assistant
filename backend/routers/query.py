"""Query router for grounded RAG question answering."""

import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from backend.schemas import CitationItem, QueryRequest, QueryResponse
from backend.services.query import (
    InvalidQueryError,
    QueryOllamaConnectionError,
    QueryOllamaModelNotFoundError,
    QueryService,
    QueryServiceError,
    get_query_service,
)
from src.rag_engine import OllamaConnectionError, OllamaModelNotFoundError, RAGEngineError, RAGResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Query"])


def get_query_service_instance() -> QueryService:
    """Dependency that provides the shared QueryService singleton."""
    return get_query_service()


@router.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Query indexed research documents using grounded RAG",
)
def query_documents(
    request: QueryRequest,
    query_service: QueryService = Depends(get_query_service_instance),
) -> QueryResponse:
    """Answers a research question grounded strictly in indexed document passages.

    Pipeline:
    1. Validates the question (non-empty, non-whitespace) and top_k parameter.
    2. Searches the vector store for the top_k most similar passages.
    3. If the store is empty or yields no matches, returns a factual grounded response.
    4. Formats context passages and passes them to local Ollama (default: qwen3:4b).
    5. Resolves bracketed citations against genuine retrieved passages.
    6. Returns structured answer, verified citations, and complete retrieved context.

    Raises:
        HTTPException(400): If the question is empty or invalid.
        HTTPException(503): If Ollama is unreachable or the requested model is not found.
        HTTPException(500): If internal retrieval, embedding, or generation errors occur.
    """
    clean_question = request.question.strip()
    if not clean_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace-only.",
        )

    try:
        response: RAGResponse = query_service.query(
            question=clean_question,
            top_k=request.top_k,
        )
    except InvalidQueryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (QueryOllamaConnectionError, OllamaConnectionError) as exc:
        logger.error("Ollama connection error during RAG query: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not connect to the Ollama language model service. Please ensure Ollama is running.",
        ) from exc
    except (QueryOllamaModelNotFoundError, OllamaModelNotFoundError) as exc:
        logger.error("Ollama model not found during RAG query: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Language model '{query_service.model_name}' is not installed in Ollama. Please run 'ollama pull {query_service.model_name}'.",
        ) from exc
    except (QueryServiceError, RAGEngineError) as exc:
        logger.error("RAG engine generation failure: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred during query retrieval or language model generation.",
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error during RAG query: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while processing your research question.",
        ) from exc

    # Transform verified citations and retrieved passages into structured schema items
    citations: List[CitationItem] = [
        CitationItem.from_retrieved_source(s) for s in response.cited_sources
    ]
    retrieved_chunks: List[CitationItem] = [
        CitationItem.from_retrieved_source(s) for s in response.sources
    ]

    return QueryResponse(
        question=response.question,
        answer=response.answer,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
        model=response.model,
        total_citations=len(citations),
        total_retrieved=len(retrieved_chunks),
    )

