"""Document management router for uploading, listing, and deleting PDF documents."""

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, List
import uuid

if TYPE_CHECKING:
    from src.embedder import Embedder

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
import numpy as np
import pymupdf

from backend.schemas import (
    DeleteResponse,
    DocumentEmbedResponse,
    DocumentIndexResponse,
    DocumentListResponse,
    DocumentMetadata,
    IndexStatusResponse,
    ProcessDocumentResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    UploadResponse,
)
from backend.services import (
    DuplicateDocumentError,
    InvalidDocumentError,
    InvalidEmbeddingError,
    VectorStoreService,
    get_vector_store_service,
)
from src.chunker import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, chunk_text
from src.pdf_loader import PDFLoaderError, load_pdf

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["Documents"])

# Configuration constants
DEFAULT_UPLOADS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "uploads"
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB limit
STREAM_CHUNK_SIZE_BYTES = 1024 * 1024   # 1 MB read chunk
PDF_MAGIC_HEADER = b"%PDF-"
DEFAULT_BATCH_SIZE = 32


def get_uploads_dir() -> Path:
    """Dependency that provides the target directory for PDF uploads."""
    DEFAULT_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_UPLOADS_DIR


def get_embedder():
    """Dependency that provides the shared Embedder singleton."""
    from src.embedder import get_shared_embedder
    return get_shared_embedder()


def get_vector_store() -> VectorStoreService:
    """Dependency that provides the shared VectorStoreService singleton."""
    return get_vector_store_service()


def _sanitize_filename(raw_filename: str) -> str:
    """Validates and sanitizes a filename, guarding against path traversal.

    Args:
        raw_filename: Filename string provided in request.

    Returns:
        Safe base filename string.

    Raises:
        HTTPException: If filename is empty, contains path traversal tokens, or is unsafe.
    """
    if not raw_filename or not raw_filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename cannot be empty.",
        )

    # Check for path traversal characters
    if "/" in raw_filename or "\\" in raw_filename or ".." in raw_filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename: path traversal characters are not permitted.",
        )

    clean_name = Path(raw_filename).name.strip()
    if clean_name.startswith(".") or not clean_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename: hidden or dotfiles are not permitted.",
        )

    return clean_name


def _extract_pdf_page_count_from_bytes(pdf_bytes: bytes, filename: str = "document.pdf") -> int:
    """Inspects in-memory PDF bytes using PyMuPDF to extract page count and verify integrity.

    Passing in-memory stream guarantees that no native operating system file handles are
    locked on disk if the document proves to be corrupted.

    Args:
        pdf_bytes: Raw bytes of the PDF.
        filename: Optional filename for logging.

    Returns:
        Integer count of pages in the PDF.

    Raises:
        HTTPException: If the PDF is corrupted, empty, or unreadable.
    """
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        page_count = len(doc)
        doc.close()

        if page_count == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid PDF document: file contains 0 pages.",
            )
        return page_count
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("PyMuPDF integrity validation failed for '%s': %s", filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupted or unreadable PDF document: {exc}",
        ) from exc


def _atomic_finalize_file(temp_path: Path, target_path: Path, filename: str) -> None:
    """Atomically finalizes the temporary file into target_path without ever overwriting.

    Primary strategy:
    1. Attempt os.link(temp_path, target_path).
       - If destination exists (FileExistsError): raises HTTP 409 Conflict.
       - If successful: the file is published atomically. Temporary-file cleanup is attempted,
         and any cleanup errors are logged without invalidating the successful upload.

    Fallback strategy:
    2. On Windows (os.name == 'nt') when hard links are unsupported/unprivileged:
       - Attempt os.rename(temp_path, target_path). On Windows, MoveFileExW raises FileExistsError
         if the destination already exists, guaranteeing atomic non-overwriting publication.
       - If FileExistsError: raises HTTP 409 Conflict.
    3. On POSIX systems (os.name != 'nt'):
       - Never use os.rename() as fallback because POSIX rename() silently overwrites existing files.
       - If os.link() failed for reasons other than FileExistsError, fail safely with HTTP 500.

    Guarantees:
    - An existing document is never overwritten.
    - No partially written file is ever exposed under target_path.
    - Destination file is never deleted during cleanup.
    - Temporary file is cleaned up safely without converting a successful publication into a failure.
    """
    published = False

    # 1. Primary strategy: os.link()
    try:
        os.link(temp_path, target_path)
        published = True
    except FileExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A document named '{filename}' already exists. Please delete it first or rename the file.",
        )
    except OSError as exc:
        logger.debug("os.link failed for '%s' -> '%s': %s", temp_path, target_path, exc)

    if published:
        # File is already safely and atomically published. Clean up temp file separately.
        try:
            temp_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("Failed to clean up temporary file '%s' after successful link: %s", temp_path, exc)
        return

    # 2. Windows-only fallback: os.rename() (atomic & non-overwriting on Windows)
    if os.name == "nt":
        try:
            os.rename(temp_path, target_path)
            published = True
        except FileExistsError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"A document named '{filename}' already exists. Please delete it first or rename the file.",
            )
        except OSError as exc:
            logger.error("Windows os.rename failed for '%s' -> '%s': %s", temp_path, target_path, exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to finalize document on Windows filesystem: {exc}",
            ) from exc
        return

    # 3. Non-Windows systems where os.link() failed:
    # Do NOT fall back to os.rename() because POSIX rename silently clobbers existing files.
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Atomic document publication failed: hard links are not supported on this filesystem.",
    )



@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF research paper",
)
async def upload_document(
    file: UploadFile = File(..., description="PDF document file to upload"),
    uploads_dir: Path = Depends(get_uploads_dir),
) -> UploadResponse:
    """Accepts, validates, and stores a single PDF document in the uploads directory.

    Validation pipeline:
    1. Rejects unsafe filenames and path traversal attempts.
    2. Validates .pdf extension (case-insensitive).
    3. Prevents duplicate uploads (HTTP 409 Conflict).
    4. Generates a unique temporary filename (uuid4) and opens with exclusive creation ('xb').
    5. Streams file content chunk-by-chunk to enforce 25 MB max size without memory bloat.
    6. Rejects 0-byte empty files.
    7. Validates standard %PDF- magic header.
    8. Verifies document structure and page count using PyMuPDF in-memory stream.
    9. Atomically finalizes the file into target destination without overwriting.
    10. Automatically cleans up incomplete temporary files if any error occurs.
    """
    clean_name = _sanitize_filename(file.filename or "")

    # Validate file extension
    if not clean_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format: only PDF files (.pdf) are accepted.",
        )

    target_path = uploads_dir / clean_name

    # Pre-check for duplicate document
    if target_path.exists():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A document named '{clean_name}' already exists. Please delete it first or rename the file.",
        )

    # Generate unique temporary file with exclusive creation ('xb')
    unique_id = uuid.uuid4().hex
    temp_path = uploads_dir / f".{clean_name}.{unique_id}.tmp"
    total_bytes = 0
    first_chunk = True

    try:
        with open(temp_path, "xb") as f_out:
            while True:
                chunk = await file.read(STREAM_CHUNK_SIZE_BYTES)
                if not chunk:
                    break

                if first_chunk:
                    if not chunk.startswith(PDF_MAGIC_HEADER):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Invalid file format: file does not contain a valid '%PDF-' header.",
                        )
                    first_chunk = False

                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
                    )
                f_out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty (0 bytes).",
            )

        # Read back written bytes for in-memory PyMuPDF validation
        with open(temp_path, "rb") as f_in:
            file_bytes = f_in.read()

        page_count = _extract_pdf_page_count_from_bytes(file_bytes, filename=clean_name)

        # Atomically finalize temporary file into target path without overwriting
        _atomic_finalize_file(temp_path, target_path, clean_name)

        stat = target_path.stat()
        uploaded_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

        logger.info("Successfully uploaded '%s' (%d bytes, %d pages)", clean_name, stat.st_size, page_count)

        return UploadResponse(
            message=f"Document '{clean_name}' uploaded successfully.",
            document=DocumentMetadata(
                filename=clean_name,
                size_bytes=stat.st_size,
                page_count=page_count,
                uploaded_at=uploaded_at,
            ),
        )

    except Exception:
        # Guarantee cleanup of incomplete temporary files on any failure
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception as e:
                logger.error("Failed to clean up temp file '%s': %s", temp_path, e)
        raise


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List all uploaded PDF documents",
)
def list_documents(
    uploads_dir: Path = Depends(get_uploads_dir),
) -> DocumentListResponse:
    """Lists all stored PDF documents along with metadata (size, page count, upload time)."""
    documents: List[DocumentMetadata] = []

    if uploads_dir.exists():
        for entry in sorted(uploads_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and entry.suffix.lower() == ".pdf" and not entry.name.startswith("."):
                try:
                    stat = entry.stat()
                    uploaded_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
                    with open(entry, "rb") as f_doc:
                        doc_bytes = f_doc.read()
                    page_count = _extract_pdf_page_count_from_bytes(doc_bytes, filename=entry.name)
                    documents.append(
                        DocumentMetadata(
                            filename=entry.name,
                            size_bytes=stat.st_size,
                            page_count=page_count,
                            uploaded_at=uploaded_at,
                        )
                    )
                except Exception as exc:
                    logger.warning("Skipping unreadable document '%s': %s", entry.name, exc)

    return DocumentListResponse(
        total_documents=len(documents),
        documents=documents,
    )


@router.get(
    "/index/status",
    response_model=IndexStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get vector store indexing status and diagnostics",
)
def get_indexing_status(
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> IndexStatusResponse:
    """Returns diagnostic and operational metadata about the in-memory vector store.

    Reuses VectorStoreService.get_status().
    """
    raw_status = vector_store.get_status()
    return IndexStatusResponse(
        total_documents=raw_status["total_documents"],
        total_chunks=raw_status["total_chunks"],
        embedding_dimension=raw_status["dimension"],
        indexed_documents=raw_status["indexed_documents"],
        document_chunk_counts=raw_status["document_chunk_counts"],
    )


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic similarity search over indexed document chunks",
)
def search_documents(
    request: SearchRequest,
    embedder: "Embedder" = Depends(get_embedder),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> SearchResponse:
    """Performs semantic similarity search against indexed document chunks.

    Pipeline:
    1. Validates query and top_k parameters (Pydantic SearchRequest).
    2. If vector store is empty (total_chunks == 0), returns empty results immediately without embedding.
    3. Generates 384-dimensional query vector via embedder.embed_query(query).
    4. Searches vector store for top_k nearest neighbors using inner product (cosine similarity).
    5. Formats SearchResult instances into SearchResultItem response schemas.
    6. Returns ranked results in descending similarity order.
    """
    clean_query = request.query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Search query cannot be empty or whitespace-only.",
        )

    # 1. Graceful empty vector store handling (skip query embedding)
    if vector_store.total_chunks == 0:
        return SearchResponse(
            query=clean_query,
            top_k=request.top_k,
            total_results=0,
            results=[],
        )

    # 2. Generate dense query embedding vector
    try:
        query_embedding = embedder.embed_query(clean_query)
    except Exception as exc:
        logger.error("Unexpected error generating query embedding for '%s': %s", clean_query, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while generating query embedding.",
        ) from exc

    # 3. Search vector store
    try:
        search_results = vector_store.search(query_embedding, top_k=request.top_k)
    except Exception as exc:
        logger.error("Unexpected error searching vector store for query '%s': %s", clean_query, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred during similarity search.",
        ) from exc

    # 4. Transform results into schema items, preserving lineage metadata
    items: List[SearchResultItem] = []
    for res in search_results:
        chunk = res.chunk
        items.append(
            SearchResultItem(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                score=float(res.score),
            )
        )

    return SearchResponse(
        query=clean_query,
        top_k=request.top_k,
        total_results=len(items),
        results=items,
    )


@router.delete(
    "/{filename}",
    response_model=DeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete an uploaded PDF document",
)
def delete_document(
    filename: str,
    uploads_dir: Path = Depends(get_uploads_dir),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> DeleteResponse:
    """Deletes a selected PDF document from the uploads storage and vector store.

    Guarantees:
    - Rejects path traversal characters.
    - Prevents deletion of files outside the uploads directory.
    - Returns HTTP 404 if file does not exist.
    - If document was indexed in vector store, evicts its vectors and chunk metadata,
      and persists the updated snapshot to disk.
    """
    clean_name = _sanitize_filename(filename)

    target_path = uploads_dir / clean_name

    # Guard against escaping the uploads directory
    try:
        resolved_target = target_path.resolve()
        resolved_uploads = uploads_dir.resolve()
        if not resolved_target.is_relative_to(resolved_uploads):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid filename: path traversal detected.",
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file path.",
        ) from exc

    if not target_path.exists() or not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{clean_name}' not found.",
        )

    target_path.unlink()
    logger.info("Deleted document '%s' from uploads storage", clean_name)

    # Evict from vector store and persist updated snapshot if document was indexed
    if vector_store.is_document_indexed(clean_name):
        vector_store.remove_document(clean_name)
        logger.info("Evicted document '%s' from vector store and persisted snapshot", clean_name)

    return DeleteResponse(
        message=f"Document '{clean_name}' deleted successfully.",
        filename=clean_name,
    )


@router.post(
    "/{filename}/process",
    response_model=ProcessDocumentResponse,
    status_code=status.HTTP_200_OK,
    summary="Process and chunk an uploaded PDF document",
)
def process_document(
    filename: str,
    chunk_size: int = Query(
        DEFAULT_CHUNK_SIZE,
        gt=0,
        description="Target character size for text chunks",
    ),
    chunk_overlap: int = Query(
        DEFAULT_CHUNK_OVERLAP,
        ge=0,
        description="Character overlap between consecutive chunks",
    ),
    uploads_dir: Path = Depends(get_uploads_dir),
) -> ProcessDocumentResponse:
    """Processes an uploaded PDF document by extracting text and creating chunks.

    Pipeline:
    1. Validates and sanitizes filename against path traversal.
    2. Validates PDF extension.
    3. Confirms document exists within uploads directory.
    4. Validates chunk parameters (chunk_overlap must be strictly less than chunk_size).
    5. Extracts text page-by-page using src.pdf_loader.load_pdf.
    6. Verifies that the PDF contains extractable text.
    7. Splits extracted pages into overlapping chunks using src.chunker.chunk_text.
    8. Preserves lineage metadata (filename, page numbers, chunk IDs).
    9. Returns a structured JSON summary with processing statistics.
    """
    clean_name = _sanitize_filename(filename)

    if not clean_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format: only PDF files (.pdf) can be processed.",
        )

    target_path = uploads_dir / clean_name

    # Guard against path traversal
    try:
        resolved_target = target_path.resolve()
        resolved_uploads = uploads_dir.resolve()
        if not resolved_target.is_relative_to(resolved_uploads):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid filename: path traversal detected.",
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file path.",
        ) from exc

    if not target_path.exists() or not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{clean_name}' not found.",
        )

    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size}).",
        )

    try:
        pages = load_pdf(target_path, clean_whitespace=True, skip_empty_pages=False)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{clean_name}' not found.",
        )
    except PDFLoaderError as exc:
        logger.warning("PDFLoaderError while processing '%s': %s", clean_name, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to extract text from '{clean_name}': {exc}",
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error loading PDF '%s': %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while reading the document.",
        ) from exc

    total_pages = len(pages)
    if total_pages == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document '{clean_name}' contains 0 pages.",
        )

    total_characters = sum(len(p.text) for p in pages)
    if total_characters == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document '{clean_name}' contains no extractable text. Scanned or image-only PDFs without OCR are not supported.",
        )

    try:
        chunks = chunk_text(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid chunk configuration: {exc}",
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error chunking document '%s': %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while processing document chunks.",
        ) from exc

    logger.info(
        "Successfully processed '%s': %d pages, %d chars, %d chunks",
        clean_name,
        total_pages,
        total_characters,
        len(chunks),
    )

    return ProcessDocumentResponse(
        filename=clean_name,
        status="processed",
        total_pages=total_pages,
        total_characters=total_characters,
        total_chunks=len(chunks),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        message=f"Document '{clean_name}' successfully processed into {len(chunks)} chunks across {total_pages} pages.",
    )


@router.post(
    "/{filename}/embed",
    response_model=DocumentEmbedResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate vector embeddings for an uploaded PDF document",
)
def embed_document(
    filename: str,
    chunk_size: int = Query(
        DEFAULT_CHUNK_SIZE,
        gt=0,
        description="Target character size for text chunks",
    ),
    chunk_overlap: int = Query(
        DEFAULT_CHUNK_OVERLAP,
        ge=0,
        description="Character overlap between consecutive chunks",
    ),
    batch_size: int = Query(
        DEFAULT_BATCH_SIZE,
        gt=0,
        description="Number of chunks processed per embedding forward pass",
    ),
    uploads_dir: Path = Depends(get_uploads_dir),
    embedder: "Embedder" = Depends(get_embedder),
) -> DocumentEmbedResponse:
    """Extracts text, chunks the document, and generates semantic vector embeddings.

    Pipeline:
    1. Validates and sanitizes filename against path traversal.
    2. Validates PDF extension.
    3. Confirms document exists within uploads directory.
    4. Validates chunk parameters (chunk_overlap must be strictly less than chunk_size).
    5. Extracts text page-by-page using src.pdf_loader.load_pdf.
    6. Verifies that the PDF contains extractable text.
    7. Splits extracted pages into overlapping chunks using src.chunker.chunk_text.
    8. Generates dense embeddings via embedder.embed_chunks(chunks, batch_size=batch_size).
    9. Validates embedding matrix:
       - Must be a 2D numpy.ndarray of float32.
       - Shape must match (len(chunks), embedding_dimension).
       - Values must be finite (no NaN or infinity).
    10. Returns structured embedding statistics (raw vectors are never returned or stored permanently).
    """
    clean_name = _sanitize_filename(filename)

    if not clean_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format: only PDF files (.pdf) can be embedded.",
        )

    target_path = uploads_dir / clean_name

    # Guard against path traversal
    try:
        resolved_target = target_path.resolve()
        resolved_uploads = uploads_dir.resolve()
        if not resolved_target.is_relative_to(resolved_uploads):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid filename: path traversal detected.",
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file path.",
        ) from exc

    if not target_path.exists() or not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{clean_name}' not found.",
        )

    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size}).",
        )

    if batch_size <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"batch_size must be a positive integer, got {batch_size}.",
        )

    try:
        pages = load_pdf(target_path, clean_whitespace=True, skip_empty_pages=False)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{clean_name}' not found.",
        )
    except PDFLoaderError as exc:
        logger.warning("PDFLoaderError while processing '%s' for embedding: %s", clean_name, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to extract text from '{clean_name}': {exc}",
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error loading PDF '%s' for embedding: %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while reading the document.",
        ) from exc

    total_pages = len(pages)
    if total_pages == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document '{clean_name}' contains 0 pages.",
        )

    total_characters = sum(len(p.text) for p in pages)
    if total_characters == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document '{clean_name}' contains no extractable text. Scanned or image-only PDFs without OCR are not supported.",
        )

    try:
        chunks = chunk_text(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid chunk configuration: {exc}",
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error chunking document '%s' for embedding: %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while processing document chunks.",
        ) from exc

    try:
        embeddings = embedder.embed_chunks(chunks, batch_size=batch_size)
    except Exception as exc:
        logger.error("Unexpected error generating embeddings for '%s': %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while generating document embeddings.",
        ) from exc

    # Validate the resulting embedding matrix
    if not isinstance(embeddings, np.ndarray):
        logger.error("Embedding result is not a numpy array: %s", type(embeddings))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding generation produced an invalid matrix format.",
        )

    expected_dim = getattr(embedder, "dimension", 384)
    expected_rows = len(chunks)

    if embeddings.ndim != 2:
        logger.error("Embedding array is not 2-dimensional: shape %s", embeddings.shape)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding generation produced an unexpected matrix shape.",
        )

    if embeddings.shape[0] != expected_rows:
        logger.error(
            "Embedding row count mismatch: expected %d, got %d",
            expected_rows,
            embeddings.shape[0],
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding generation row count does not match chunk count.",
        )

    if embeddings.shape[1] != expected_dim:
        logger.error(
            "Embedding dimension mismatch: expected %d, got %d",
            expected_dim,
            embeddings.shape[1],
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding generation produced an unexpected vector dimension.",
        )

    if embeddings.dtype != np.float32:
        logger.error("Embedding dtype mismatch: expected float32, got %s", embeddings.dtype)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding generation produced an unexpected data type.",
        )

    if not np.all(np.isfinite(embeddings)):
        logger.error("Embedding array contains non-finite values (NaN or Inf)")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding generation produced non-finite numerical values.",
        )

    model_name = getattr(embedder, "model_name", "sentence-transformers/all-MiniLM-L6-v2")

    logger.info(
        "Successfully generated embeddings for '%s': %d chunks, %d-dim, model=%s",
        clean_name,
        expected_rows,
        expected_dim,
        model_name,
    )

    return DocumentEmbedResponse(
        filename=clean_name,
        status="embedded",
        total_pages=total_pages,
        total_chunks=expected_rows,
        embedding_dimension=expected_dim,
        model_name=model_name,
        batch_size=batch_size,
        message=f"Successfully generated {expected_rows} embeddings of dimension {expected_dim} using '{model_name}'.",
    )


@router.post(
    "/{filename}/index",
    response_model=DocumentIndexResponse,
    status_code=status.HTTP_200_OK,
    summary="Index an uploaded PDF document into the FAISS vector store",
)
def index_document(
    filename: str,
    chunk_size: int = Query(
        DEFAULT_CHUNK_SIZE,
        gt=0,
        description="Target character size for text chunks",
    ),
    chunk_overlap: int = Query(
        DEFAULT_CHUNK_OVERLAP,
        ge=0,
        description="Character overlap between consecutive chunks",
    ),
    batch_size: int = Query(
        DEFAULT_BATCH_SIZE,
        gt=0,
        description="Number of chunks processed per embedding forward pass",
    ),
    uploads_dir: Path = Depends(get_uploads_dir),
    embedder: "Embedder" = Depends(get_embedder),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> DocumentIndexResponse:
    """Extracts text, chunks the document, generates embeddings, and indexes them in FAISS.

    Pipeline:
    1. Validates and sanitizes filename against path traversal and non-PDF extensions.
    2. Enforces service-level filename validation rules.
    3. Confirms document exists within uploads directory.
    4. Preliminary optimization: rejects duplicate indexing (HTTP 409 Conflict) before loading PDF.
    5. Validates chunk parameters (chunk_overlap must be strictly less than chunk_size).
    6. Extracts text page-by-page using src.pdf_loader.load_pdf.
    7. Verifies that the PDF contains extractable text.
    8. Splits extracted pages into overlapping chunks using src.chunker.chunk_text.
    9. Generates dense embeddings via embedder.embed_chunks(chunks, batch_size=batch_size).
    10. Ingests chunks and embeddings into VectorStoreService.add_document().
        - VectorStoreService remains the thread-safe final authority for duplicate rejection (HTTP 409).
    11. Returns structured indexing summary with document statistics.
    """
    clean_name = _sanitize_filename(filename)

    try:
        clean_name = VectorStoreService.validate_filename(clean_name)
    except InvalidDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    target_path = uploads_dir / clean_name

    # Guard against path traversal
    try:
        resolved_target = target_path.resolve()
        resolved_uploads = uploads_dir.resolve()
        if not resolved_target.is_relative_to(resolved_uploads):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid filename: path traversal detected.",
            )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file path.",
        ) from exc

    if not target_path.exists() or not target_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{clean_name}' not found.",
        )

    # Preliminary check: reject early if already indexed to avoid costly compute
    if vector_store.is_document_indexed(clean_name):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document '{clean_name}' has already been indexed in the vector store.",
        )

    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size}).",
        )

    if batch_size <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"batch_size must be a positive integer, got {batch_size}.",
        )

    try:
        pages = load_pdf(target_path, clean_whitespace=True, skip_empty_pages=False)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{clean_name}' not found.",
        )
    except PDFLoaderError as exc:
        logger.warning("PDFLoaderError while processing '%s' for indexing: %s", clean_name, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to extract text from '{clean_name}': {exc}",
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error loading PDF '%s' for indexing: %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while reading the document.",
        ) from exc

    total_pages = len(pages)
    if total_pages == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document '{clean_name}' contains 0 pages.",
        )

    total_characters = sum(len(p.text) for p in pages)
    if total_characters == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document '{clean_name}' contains no extractable text. Scanned or image-only PDFs without OCR are not supported.",
        )

    try:
        chunks = chunk_text(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid chunk configuration: {exc}",
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error chunking document '%s' for indexing: %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while processing document chunks.",
        ) from exc

    try:
        embeddings = embedder.embed_chunks(chunks, batch_size=batch_size)
    except Exception as exc:
        logger.error("Unexpected error generating embeddings for '%s': %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while generating document embeddings.",
        ) from exc

    # Ingest into VectorStoreService (authoritative duplicate prevention & rollback protection)
    try:
        added_chunks = vector_store.add_document(clean_name, chunks, embeddings)
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document '{clean_name}' has already been indexed in the vector store.",
        ) from exc
    except InvalidDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except InvalidEmbeddingError as exc:
        logger.error("Invalid embedding rejected by VectorStoreService for '%s': %s", clean_name, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding matrix failed vector store validation.",
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error ingesting document '%s' into vector store: %s", clean_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred while indexing document in vector store.",
        ) from exc

    dimension = vector_store.dimension

    logger.info(
        "Successfully indexed document '%s': %d chunks, dimension=%d",
        clean_name,
        added_chunks,
        dimension,
    )

    return DocumentIndexResponse(
        filename=clean_name,
        status="indexed",
        total_pages=total_pages,
        total_chunks=added_chunks,
        embedding_dimension=dimension,
        message=f"Successfully indexed '{clean_name}' with {added_chunks} chunks in the vector store.",
    )
