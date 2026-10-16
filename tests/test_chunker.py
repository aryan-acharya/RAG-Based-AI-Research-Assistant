"""Unit tests for the text chunker module."""

from typing import List
import pytest

from src.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, TextChunk, chunk_text
from src.pdf_loader import PDFPage


@pytest.fixture
def sample_short_page() -> PDFPage:
    """Fixture providing a PDFPage with text that easily fits in a single chunk."""
    return PDFPage(
        text="Retrieval-Augmented Generation (RAG) grounds language models with external knowledge.",
        page_number=1,
        source="rag_paper.pdf",
        total_pages=1,
    )


@pytest.fixture
def sample_long_page() -> PDFPage:
    """Fixture providing a PDFPage with 1200 characters of text."""
    # Build deterministic 1200-character text
    text_content = (
        "Artificial intelligence research has evolved rapidly in recent years. "
        "Dense retrieval techniques using bi-encoders and cross-encoders allow semantic searching. "
        "Vector indexes such as FAISS accelerate nearest neighbor searches over millions of vectors. "
        "Large language models can synthesize answers conditioned on top-ranked passages. "
    ) * 4  # ~1200 chars
    return PDFPage(
        text=text_content[:1200],
        page_number=1,
        source="ai_survey.pdf",
        total_pages=5,
    )


@pytest.fixture
def sample_multi_pages() -> List[PDFPage]:
    """Fixture providing a list of 3 pages from the same document."""
    return [
        PDFPage(
            text="Section 1 Introduction: Modern research workflows require rapid document comprehension.",
            page_number=1,
            source="survey_2026.pdf",
            total_pages=3,
        ),
        PDFPage(
            text="Section 2 Methods: We evaluate PyMuPDF, sentence-transformers, and FAISS vector indexes.",
            page_number=2,
            source="survey_2026.pdf",
            total_pages=3,
        ),
        PDFPage(
            text="Section 3 Conclusion: Grounded citations prevent hallucinations and verify claims.",
            page_number=3,
            source="survey_2026.pdf",
            total_pages=3,
        ),
    ]


def test_short_text_fits_one_chunk(sample_short_page: PDFPage):
    """Test that text shorter than chunk_size produces exactly one chunk."""
    chunks = chunk_text(sample_short_page, chunk_size=500, chunk_overlap=100)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, TextChunk)
    assert chunk.text == sample_short_page.text
    assert chunk.char_start == 0
    assert chunk.char_end == len(sample_short_page.text)
    assert chunk.page_number == 1
    assert chunk.source == "rag_paper.pdf"
    assert chunk.chunk_index == 0


def test_long_text_produces_multiple_chunks(sample_long_page: PDFPage):
    """Test that text longer than chunk_size produces multiple appropriately sized chunks."""
    chunk_size = 500
    chunk_overlap = 100
    chunks = chunk_text(sample_long_page, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # 1200 chars with size=500, step=400:
    # Chunk 0: 0..500
    # Chunk 1: 400..900
    # Chunk 2: 800..1200
    assert len(chunks) == 3

    for chunk in chunks:
        assert len(chunk.text) <= chunk_size
        assert chunk.source == "ai_survey.pdf"
        assert chunk.page_number == 1

    assert chunks[0].char_start == 0
    assert chunks[0].char_end == 500

    assert chunks[1].char_start == 400
    assert chunks[1].char_end == 900

    assert chunks[2].char_start == 800
    assert chunks[2].char_end == 1200


def test_correct_chunk_overlap():
    """Test that consecutive chunks have exact character overlap."""
    alphabet_text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 25  # 650 characters
    page = PDFPage(
        text=alphabet_text,
        page_number=1,
        source="alphabet.pdf",
        total_pages=1,
    )

    chunk_size = 200
    chunk_overlap = 50
    chunks = chunk_text(page, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    assert len(chunks) >= 2

    for i in range(len(chunks) - 1):
        current_chunk = chunks[i]
        next_chunk = chunks[i + 1]

        # The trailing `chunk_overlap` chars of current chunk must match the leading chars of next chunk
        overlap_from_current = current_chunk.text[-chunk_overlap:]
        overlap_from_next = next_chunk.text[:chunk_overlap]

        assert overlap_from_current == overlap_from_next
        assert len(overlap_from_current) == chunk_overlap


def test_preservation_of_source_filenames_and_page_numbers(sample_multi_pages: List[PDFPage]):
    """Test that source filename and 1-based page numbers are strictly preserved."""
    chunks = chunk_text(sample_multi_pages)

    assert len(chunks) == 3

    for idx, (chunk, orig_page) in enumerate(zip(chunks, sample_multi_pages), start=1):
        assert chunk.source == orig_page.source
        assert chunk.page_number == orig_page.page_number
        assert chunk.page_number == idx
        assert chunk.text == orig_page.text

        # Verify to_dict output contains all metadata
        chunk_dict = chunk.to_dict()
        assert chunk_dict["source"] == orig_page.source
        assert chunk_dict["page_number"] == orig_page.page_number
        assert chunk_dict["chunk_id"] == chunk.chunk_id


def test_empty_pages_handling():
    """Test that pages with no text or only whitespace produce zero chunks."""
    empty_page = PDFPage(text="", page_number=1, source="empty.pdf", total_pages=2)
    whitespace_page = PDFPage(text="   \n\t  \n  ", page_number=2, source="empty.pdf", total_pages=2)
    valid_page = PDFPage(text="Valid page content.", page_number=3, source="empty.pdf", total_pages=3)

    # Individual empty page
    assert chunk_text(empty_page) == []
    assert chunk_text(whitespace_page) == []

    # Sequence containing mixed empty and valid pages
    mixed_results = chunk_text([empty_page, whitespace_page, valid_page])
    assert len(mixed_results) == 1
    assert mixed_results[0].page_number == 3
    assert mixed_results[0].text == "Valid page content."


@pytest.mark.parametrize(
    "invalid_size,invalid_overlap,error_type,msg_part",
    [
        (0, 100, ValueError, "positive integer"),
        (-500, 100, ValueError, "positive integer"),
        (500, -10, ValueError, "cannot be negative"),
        (500, 500, ValueError, "strictly less than chunk_size"),
        (500, 600, ValueError, "strictly less than chunk_size"),
        ("500", 100, TypeError, "must be integers"),
        (500, "100", TypeError, "must be integers"),
    ],
)
def test_invalid_chunk_sizes_and_overlap_values(
    sample_short_page: PDFPage, invalid_size, invalid_overlap, error_type, msg_part
):
    """Test validation errors for illegal chunk size and overlap configurations."""
    with pytest.raises(error_type) as exc_info:
        chunk_text(sample_short_page, chunk_size=invalid_size, chunk_overlap=invalid_overlap)

    assert msg_part in str(exc_info.value)


def test_unique_chunk_ids(sample_long_page: PDFPage):
    """Test that every generated chunk has a distinct, uniquely identifiable chunk_id."""
    # Chunk across multiple pages and chunks per page
    page_1 = sample_long_page
    page_2 = PDFPage(
        text=sample_long_page.text,
        page_number=2,
        source="ai_survey.pdf",
        total_pages=5,
    )

    chunks = chunk_text([page_1, page_2], chunk_size=400, chunk_overlap=100)
    assert len(chunks) > 4

    chunk_ids = [c.chunk_id for c in chunks]
    # Check that all IDs are unique
    assert len(chunk_ids) == len(set(chunk_ids))

    # Check ID format convention: <source>_p<page>_c<index>
    assert chunks[0].chunk_id == "ai_survey.pdf_p1_c0"
    assert chunks[1].chunk_id == "ai_survey.pdf_p1_c1"
    # For page 2:
    page_2_first_chunk = next(c for c in chunks if c.page_number == 2 and c.chunk_index == 0)
    assert page_2_first_chunk.chunk_id == "ai_survey.pdf_p2_c0"


def test_invalid_input_type_raises_type_error():
    """Test that passing invalid types to chunk_text raises a TypeError."""
    with pytest.raises(TypeError) as exc_info:
        chunk_text("just a string, not a PDFPage")  # type: ignore

    assert "Expected a PDFPage or Sequence[PDFPage]" in str(exc_info.value)
