"""AI Research Assistant - Source Package."""

from src.chunker import TextChunk, chunk_text
from src.embedder import Embedder
from src.pdf_loader import PDFLoaderError, PDFPage, load_pdf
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
]
