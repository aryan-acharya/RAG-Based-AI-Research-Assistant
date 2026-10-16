"""PDF Loader Module.

Extracts text from PDF documents page-by-page while preserving
document metadata (source filename, 1-based page numbers, total pages).
Built on top of PyMuPDF.
"""

from dataclasses import asdict, dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Union

import pymupdf

logger = logging.getLogger(__name__)


class PDFLoaderError(ValueError):
    """Raised when a PDF file cannot be opened, parsed, or processed."""
    pass


@dataclass
class PDFPage:
    """Represents the extracted text and metadata of a single PDF page.

    Attributes:
        text: Extracted plain text from the page.
        page_number: 1-based index of the page within the PDF document.
        source: Name or path of the source PDF file.
        total_pages: Total number of pages in the parent PDF document.
    """

    text: str
    page_number: int
    source: str
    total_pages: int

    @property
    def is_empty(self) -> bool:
        """Returns True if the page contains no extractable text."""
        return not self.text.strip()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize page content and metadata into a dictionary."""
        return asdict(self)


def load_pdf(
    file_path: Union[str, Path],
    clean_whitespace: bool = True,
    skip_empty_pages: bool = False,
) -> List[PDFPage]:
    """Extracts text page-by-page from a PDF file with page metadata.

    Args:
        file_path: Path to the target PDF file.
        clean_whitespace: If True, strips leading and trailing whitespace from page text.
        skip_empty_pages: If True, pages with no extractable text will be omitted.

    Returns:
        A list of PDFPage objects, each containing the page's text and metadata.
        Returns an empty list if the document contains zero pages.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        PDFLoaderError: If the file is corrupted, not a PDF, or cannot be opened.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {path.resolve()}")

    if not path.is_file():
        raise PDFLoaderError(f"Provided path is a directory, not a file: {path.resolve()}")

    try:
        doc = pymupdf.open(str(path))
    except (pymupdf.FileDataError, Exception) as exc:
        logger.error("Failed to open PDF '%s': %s", path.name, exc)
        raise PDFLoaderError(f"Invalid or corrupted PDF file '{path.name}': {exc}") from exc

    pages: List[PDFPage] = []
    source_name = path.name

    with doc:
        total_pages = doc.page_count
        if total_pages == 0:
            logger.warning("PDF document '%s' contains 0 pages.", source_name)
            return []

        for page_idx in range(total_pages):
            page = doc[page_idx]
            page_text = page.get_text("text")

            if clean_whitespace:
                page_text = page_text.strip()

            page_obj = PDFPage(
                text=page_text,
                page_number=page_idx + 1,  # 1-based index
                source=source_name,
                total_pages=total_pages,
            )

            if skip_empty_pages and page_obj.is_empty:
                continue

            pages.append(page_obj)

    has_any_text = any(not p.is_empty for p in pages)
    if not has_any_text and pages:
        logger.warning(
            "PDF document '%s' was loaded successfully, but contains no extractable text across all %d page(s). "
            "It may be a scanned document or image-only PDF.",
            source_name,
            total_pages,
        )

    return pages
