"""Unit tests for the PDF loader module."""

from pathlib import Path
import pytest
import pymupdf

from src.pdf_loader import PDFLoaderError, PDFPage, load_pdf


@pytest.fixture
def sample_multi_page_pdf(tmp_path: Path) -> Path:
    """Creates a temporary 3-page PDF with known sample text on each page."""
    pdf_path = tmp_path / "research_paper.pdf"
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text((50, 72), "Abstract: Retrieval-Augmented Generation enhances LLM accuracy.")

    p2 = doc.new_page()
    p2.insert_text((50, 72), "Methodology: Documents are split into overlapping chunks and embedded.")

    p3 = doc.new_page()
    p3.insert_text((50, 72), "Results: Grounded answers prevent hallucination in research queries.")

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def sample_text_free_pdf(tmp_path: Path) -> Path:
    """Creates a temporary 2-page PDF containing blank pages with no text."""
    pdf_path = tmp_path / "blank_document.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.fixture
def sample_corrupt_file(tmp_path: Path) -> Path:
    """Creates a corrupted file disguised with a .pdf extension."""
    corrupt_path = tmp_path / "corrupted.pdf"
    corrupt_path.write_text("This is plain text and definitely not a valid PDF file.")
    return corrupt_path


def test_extract_text_multiple_pages(sample_multi_page_pdf: Path):
    """Test extracting text from multiple pages in a PDF document."""
    pages = load_pdf(sample_multi_page_pdf)

    assert len(pages) == 3
    assert "Retrieval-Augmented Generation enhances LLM accuracy" in pages[0].text
    assert "Documents are split into overlapping chunks" in pages[1].text
    assert "Grounded answers prevent hallucination" in pages[2].text


def test_preserves_filenames_and_page_numbers(sample_multi_page_pdf: Path):
    """Test that source filename and 1-based page numbers are preserved accurately."""
    pages = load_pdf(sample_multi_page_pdf)

    expected_filename = sample_multi_page_pdf.name

    for idx, page in enumerate(pages, start=1):
        assert isinstance(page, PDFPage)
        assert page.source == expected_filename
        assert page.page_number == idx
        assert page.total_pages == 3
        # Check dictionary conversion
        page_dict = page.to_dict()
        assert page_dict["page_number"] == idx
        assert page_dict["source"] == expected_filename
        assert page_dict["total_pages"] == 3


def test_text_free_pdf_handling(sample_text_free_pdf: Path):
    """Test handling a PDF with pages that contain no extractable text."""
    pages = load_pdf(sample_text_free_pdf)

    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[0].text == ""
    assert pages[0].is_empty is True
    assert pages[1].page_number == 2
    assert pages[1].text == ""
    assert pages[1].is_empty is True

    # With skip_empty_pages=True, empty pages should be omitted
    non_empty_pages = load_pdf(sample_text_free_pdf, skip_empty_pages=True)
    assert len(non_empty_pages) == 0


def test_invalid_pdf_file_raises_error(sample_corrupt_file: Path):
    """Test that loading an invalid/corrupt PDF raises PDFLoaderError."""
    with pytest.raises(PDFLoaderError) as exc_info:
        load_pdf(sample_corrupt_file)

    assert "Invalid or corrupted PDF file" in str(exc_info.value)


def test_nonexistent_pdf_raises_file_not_found(tmp_path: Path):
    """Test that providing a non-existent path raises FileNotFoundError."""
    missing_file = tmp_path / "does_not_exist.pdf"

    with pytest.raises(FileNotFoundError) as exc_info:
        load_pdf(missing_file)

    assert "PDF file does not exist" in str(exc_info.value)


def test_directory_path_raises_loader_error(tmp_path: Path):
    """Test that providing a directory path instead of a file raises PDFLoaderError."""
    with pytest.raises(PDFLoaderError) as exc_info:
        load_pdf(tmp_path)

    assert "Provided path is a directory" in str(exc_info.value)
