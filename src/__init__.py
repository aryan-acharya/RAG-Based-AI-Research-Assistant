"""AI Research Assistant - Source Package."""

from src.chunker import TextChunk, chunk_text
from src.embedder import Embedder
from src.pdf_loader import PDFLoaderError, PDFPage, load_pdf
from src.rag_engine import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    RAGEngine,
    RAGEngineError,
    RAGResponse,
    RetrievedSource,
    resolve_citations,
)
from src.vector_store import FAISSVectorStore, SearchResult

__all__ = [
    "PDFPage",
    "PDFLoaderError",
    "load_pdf",
    "TextChunk",
    "chunk_text",
    "Embedder",
    "FAISSVectorStore",
    "SearchResult",
    "RAGEngine",
    "RAGResponse",
    "RetrievedSource",
    "RAGEngineError",
    "OllamaConnectionError",
    "OllamaModelNotFoundError",
    "resolve_citations",
]
