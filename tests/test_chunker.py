"""Unit tests for overlapping text chunking and page-number preservation."""

import pytest

from services.pdf_processor import ExtractedPage
from services.text_chunker import chunk_document_pages


def test_chunk_preserves_page_numbers() -> None:
    """Each generated chunk must retain its originating page number."""
    pages = [
        ExtractedPage(page_number=1, text="Alpha beta gamma " * 20),
        ExtractedPage(page_number=3, text="Delta epsilon zeta " * 20),
    ]
    chunks = chunk_document_pages(pages, chunk_size=150, chunk_overlap=30)

    assert len(chunks) > 2
    page_numbers = {c.page_number for c in chunks}
    assert page_numbers == {1, 3}
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunk_overlap_exists_between_adjacent_chunks() -> None:
    """Consecutive chunks from a long page should share overlapping characters."""
    long_text = " ".join(f"word{i}" for i in range(120))
    pages = [ExtractedPage(page_number=1, text=long_text)]

    chunks = chunk_document_pages(pages, chunk_size=120, chunk_overlap=30)

    assert len(chunks) >= 3
    # Verify tail words of chunk 0 appear at the start of chunk 1
    first_tail_word = chunks[0].content.split()[-1]
    assert first_tail_word in chunks[1].content


def test_empty_pages_and_invalid_parameters() -> None:
    """Empty text pages produce no chunks; invalid size/overlap raises ValueError."""
    assert chunk_document_pages([ExtractedPage(page_number=1, text="   ")]) == []

    with pytest.raises(ValueError):
        chunk_document_pages([], chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError):
        chunk_document_pages([], chunk_size=100, chunk_overlap=100)
