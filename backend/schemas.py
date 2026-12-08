"""Pydantic schemas for the FastAPI backend."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class DocumentMetadata(BaseModel):
    """Metadata for an uploaded PDF document."""

    filename: str = Field(..., description="Name of the PDF file")
    size_bytes: int = Field(..., description="File size in bytes")
    page_count: int = Field(..., description="Total number of pages in the PDF")
    uploaded_at: str = Field(..., description="UTC ISO 8601 upload timestamp")


class DocumentListResponse(BaseModel):
    """Response schema for listing uploaded documents."""

    total_documents: int = Field(..., description="Total count of uploaded documents")
    documents: List[DocumentMetadata] = Field(
        default_factory=list, description="List of document metadata objects"
    )


class UploadResponse(BaseModel):
    """Response schema for successful document upload."""

    message: str = Field(..., description="Success message")
    document: DocumentMetadata = Field(..., description="Uploaded document metadata")


class DeleteResponse(BaseModel):
    """Response schema for document deletion."""

    message: str = Field(..., description="Success message")
    filename: str = Field(..., description="Name of the deleted file")


class ProcessDocumentResponse(BaseModel):
    """Response schema for document processing and chunking."""

    filename: str = Field(..., description="Name of the processed PDF file")
    status: str = Field(..., description="Processing status (e.g., 'processed')")
    total_pages: int = Field(..., description="Total number of pages in the PDF document")
    total_characters: int = Field(
        ..., description="Total number of characters extracted across all pages"
    )
    total_chunks: int = Field(..., description="Total number of generated text chunks")
    chunk_size: int = Field(..., description="Character size parameter used for chunking")
    chunk_overlap: int = Field(
        ..., description="Character overlap parameter used between chunks"
    )
    message: str = Field(..., description="Human-readable processing summary message")


class DocumentEmbedResponse(BaseModel):
    """Response schema for document embedding generation."""

    filename: str = Field(..., description="Name of the embedded PDF file")
    status: str = Field(..., description="Embedding generation status (e.g., 'embedded')")
    total_pages: int = Field(..., description="Total number of pages in the PDF document")
    total_chunks: int = Field(..., description="Total number of generated text chunks embedded")
    embedding_dimension: int = Field(..., description="Dimensionality of the vector embeddings")
    model_name: str = Field(..., description="Name of the Sentence Transformer model used")
    batch_size: int = Field(..., description="Batch size used for embedding forward passes")
    message: str = Field(..., description="Human-readable embedding summary message")


class DocumentIndexResponse(BaseModel):
    """Response schema for document indexing into the FAISS vector store."""

    filename: str = Field(..., description="Name of the indexed PDF file")
    status: str = Field(default="indexed", description="Indexing status (e.g., 'indexed')")
    total_pages: int = Field(..., description="Total number of pages in the PDF document")
    total_chunks: int = Field(..., description="Total number of generated text chunks indexed")
    embedding_dimension: int = Field(..., description="Dimensionality of vector embeddings")
    message: str = Field(..., description="Human-readable indexing summary message")


class IndexStatusResponse(BaseModel):
    """Response schema for vector store indexing status and diagnostics."""

    total_documents: int = Field(..., description="Total number of documents indexed")
    total_chunks: int = Field(..., description="Total number of chunks indexed in FAISS")
    embedding_dimension: int = Field(..., description="Embedding vector dimension")
    indexed_documents: List[str] = Field(
        default_factory=list, description="List of indexed document filenames"
    )
    document_chunk_counts: Dict[str, int] = Field(
        default_factory=dict, description="Mapping of filename to indexed chunk count"
    )


class SearchRequest(BaseModel):
    """Request schema for semantic vector search."""

    query: str = Field(..., min_length=1, max_length=1000, description="Search query string")
    top_k: int = Field(default=5, ge=1, le=100, description="Maximum number of chunks to retrieve (1-100)")

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        """Reject empty or whitespace-only search queries."""
        if not v or not v.strip():
            raise ValueError("Search query cannot be empty or whitespace-only.")
        return v.strip()


class SearchResultItem(BaseModel):
    """Individual retrieved chunk result in semantic similarity search."""

    chunk_id: str = Field(..., description="Unique chunk identifier")
    source: str = Field(..., description="Source document filename")
    page_number: int = Field(..., description="1-based page number")
    chunk_index: int = Field(..., description="Index of chunk within page")
    text: str = Field(..., description="Extracted text chunk content")
    score: float = Field(..., description="Cosine similarity score")


class SearchResponse(BaseModel):
    """Response schema for semantic similarity search."""

    query: str = Field(..., description="User search query")
    top_k: int = Field(..., description="Requested top_k retrieval count")
    total_results: int = Field(..., description="Number of results returned")
    results: List[SearchResultItem] = Field(
        default_factory=list, description="Ranked list of matching search results"
    )


class CitationItem(BaseModel):
    """Represents a verified document source passage cited in the generated answer."""

    source_id: str = Field(..., description="Stable citation identifier, e.g. 'Source 1'")
    document: str = Field(..., description="Source document filename")
    source: str = Field(..., description="Source document filename (alias)")
    page_number: int = Field(..., description="1-based page number within the original document")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    chunk_index: int = Field(default=0, description="Index of chunk within page")
    text: str = Field(..., description="Text content of the cited passage")
    score: float = Field(..., description="Cosine similarity score of the chunk")

    @classmethod
    def from_retrieved_source(cls, src: Any) -> "CitationItem":
        """Factory method to construct a CitationItem from a RetrievedSource dataclass."""
        return cls(
            source_id=src.source_id,
            document=src.source,
            source=src.source,
            page_number=src.page_number,
            chunk_id=src.chunk_id,
            chunk_index=getattr(src, "chunk_index", 0),
            text=src.text,
            score=float(src.score),
        )


class QueryRequest(BaseModel):
    """Request schema for RAG question-answering query."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question about the indexed PDF documents",
    )
    top_k: Optional[int] = Field(
        default=3,
        ge=1,
        le=100,
        description="Maximum number of context chunks to retrieve (1-100)",
    )
    model: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Optional Ollama model override (e.g., qwen3:1.7b, qwen3:4b, llama3.2:1b)",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        """Reject empty or whitespace-only questions."""
        if not v or not v.strip():
            raise ValueError("Question cannot be empty or whitespace-only.")
        return v.strip()

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> Optional[str]:
        """Normalize blank model overrides to None."""
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned if cleaned else None


class QueryResponse(BaseModel):
    """Response schema for grounded RAG question answering."""

    question: str = Field(..., description="The user question that was answered")
    answer: str = Field(..., description="Generated answer strictly grounded in retrieved passages")
    citations: List[CitationItem] = Field(
        default_factory=list,
        description="Verified subset of source passages explicitly cited in the answer",
    )
    retrieved_chunks: List[CitationItem] = Field(
        default_factory=list,
        description="Complete list of context chunks retrieved from the vector store",
    )
    model: str = Field(..., description="Name of the language model used for generation")
    total_citations: int = Field(..., description="Total count of verified citations")
    total_retrieved: int = Field(..., description="Total count of retrieved context chunks")
    request_id: Optional[str] = Field(default=None, description="Correlation ID for request tracing")
    processing_time_ms: Optional[float] = Field(
        default=None, description="Total end-to-end RAG query processing time in milliseconds"
    )
    timings_ms: Dict[str, float] = Field(
        default_factory=dict, description="Per-stage RAG pipeline timing breakdown in milliseconds"
    )


class MemoryDiagnostics(BaseModel):
    """Host and process RAM diagnostics for low-memory local deployments."""

    total_ram_mb: Optional[float] = None
    available_ram_mb: Optional[float] = None
    used_ram_percent: Optional[float] = None
    process_rss_mb: Optional[float] = None


class GenerationQueueDiagnostics(BaseModel):
    """Live concurrency status of the single-slot LLM generation queue."""

    max_concurrent_generations: int = 1
    active_generations: int = 0
    queued_requests: int = 0
    active_request_id: Optional[str] = None
    waiting_request_ids: List[str] = Field(default_factory=list)
    active_elapsed_ms: Optional[float] = None


class QueryQueueStatusResponse(GenerationQueueDiagnostics):
    """Live query queue and memory status response."""

    memory: MemoryDiagnostics = Field(default_factory=MemoryDiagnostics)


class OllamaDiagnostics(BaseModel):
    """Diagnostics for local Ollama service and model availability."""

    ollama_host: str
    configured_model: str
    ollama_reachable: bool
    model_installed: bool
    available_models: List[str] = Field(default_factory=list)
    generation_tested: bool = False
    generation_ok: Optional[bool] = None
    generation_latency_ms: Optional[float] = None
    check_latency_ms: float
    error: Optional[str] = None


class DiagnosticsResponse(BaseModel):
    """Comprehensive backend and RAG pipeline diagnostics response."""

    backend_status: str
    application: str
    version: str
    total_documents: int
    total_chunks: int
    embedding_model: str
    embedding_dimension: int
    chunk_size: int
    chunk_overlap: int
    ollama: OllamaDiagnostics
    default_model: Optional[str] = None
    default_top_k: Optional[int] = None
    num_ctx: Optional[int] = None
    num_predict: Optional[int] = None
    keep_alive: Optional[str] = None
    memory: Optional[MemoryDiagnostics] = None
    generation_queue: Optional[GenerationQueueDiagnostics] = None

