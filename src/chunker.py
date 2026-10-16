"""Text Chunker Module.

Splits document text into overlapping segments while preserving
critical document metadata (source filename, 1-based page number, unique chunk ID).
"""

from dataclasses import asdict, dataclass
import logging
from typing import Any, Dict, List, Sequence, Union

from src.pdf_loader import PDFPage

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE: int = 500
DEFAULT_CHUNK_OVERLAP: int = 100


@dataclass
class TextChunk:
    """Represents an overlapping text chunk with full lineage metadata.

    Attributes:
        text: The text slice contained in the chunk.
        source: Name or path of the source document (e.g., 'paper.pdf').
        page_number: 1-based index of the originating PDF page.
        chunk_id: A unique identifier for this chunk (e.g., 'paper.pdf_p1_c0').
        chunk_index: 0-based sequential index of the chunk within its page.
        char_start: Character offset start position within the page text.
        char_end: Character offset end position within the page text.
    """

    text: str
    source: str
    page_number: int
    chunk_id: str
    chunk_index: int = 0
    char_start: int = 0
    char_end: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize chunk and metadata to a dictionary."""
        return asdict(self)


def _validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    """Validates chunk size and overlap parameters.

    Raises:
        TypeError: If parameters are not integers.
        ValueError: If chunk_size <= 0, chunk_overlap < 0, or overlap >= chunk_size.
    """
    if not isinstance(chunk_size, int) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_size and chunk_overlap must be integers.")

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}.")

    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})."
        )


def _chunk_single_page(
    page: PDFPage,
    chunk_size: int,
    chunk_overlap: int,
) -> List[TextChunk]:
    """Splits a single PDFPage into overlapping TextChunk objects."""
    clean_text = page.text.strip()
    if not clean_text:
        return []

    text_len = len(clean_text)
    step = chunk_size - chunk_overlap
    chunks: List[TextChunk] = []

    start = 0
    chunk_idx = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_slice = clean_text[start:end]

        chunk_id = f"{page.source}_p{page.page_number}_c{chunk_idx}"

        chunks.append(
            TextChunk(
                text=chunk_slice,
                source=page.source,
                page_number=page.page_number,
                chunk_id=chunk_id,
                chunk_index=chunk_idx,
                char_start=start,
                char_end=end,
            )
        )

        chunk_idx += 1

        # Stop once the end of the text has been reached to avoid redundant subsets
        if end == text_len:
            break

        start += step

    return chunks


def chunk_text(
    pages: Union[PDFPage, Sequence[PDFPage]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[TextChunk]:
    """Splits one or more PDFPage objects into overlapping TextChunk objects.

    Each page is chunked independently to ensure that every chunk is associated
    with an unambiguous, 1-based page number and source filename.

    Args:
        pages: A single PDFPage or a sequence of PDFPage objects.
        chunk_size: Maximum character length of each chunk (default: 500).
        chunk_overlap: Number of overlapping characters between consecutive chunks (default: 100).

    Returns:
        A list of TextChunk objects with preserved metadata and unique IDs.

    Raises:
        TypeError: If settings are not integers or if input is not PDFPage(s).
        ValueError: If chunk_size <= 0, chunk_overlap < 0, or chunk_overlap >= chunk_size.
    """
    _validate_chunk_settings(chunk_size, chunk_overlap)

    if isinstance(pages, (str, bytes)):
        raise TypeError(
            f"Expected a PDFPage or Sequence[PDFPage], got {type(pages).__name__} instead."
        )

    if isinstance(pages, PDFPage):
        page_list: Sequence[PDFPage] = [pages]
    elif isinstance(pages, Sequence):
        page_list = pages
    else:
        raise TypeError(
            f"Expected a PDFPage or Sequence[PDFPage], got {type(pages).__name__} instead."
        )

    all_chunks: List[TextChunk] = []

    for page in page_list:
        if not isinstance(page, PDFPage):
            raise TypeError(
                f"Item in pages list is not a PDFPage instance: {type(page).__name__}"
            )

        page_chunks = _chunk_single_page(page, chunk_size, chunk_overlap)
        all_chunks.extend(page_chunks)

    return all_chunks
