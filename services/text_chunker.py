"""Overlapping text chunking service that preserves source page numbers."""

from dataclasses import dataclass

from services.pdf_processor import ExtractedPage


@dataclass
class TextChunk:
    """A contiguous, overlapping segment of text tied to its source page."""

    chunk_index: int
    page_number: int
    content: str
    char_count: int


def chunk_document_pages(
    pages: list[ExtractedPage],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """
    Split extracted pages into overlapping character chunks while keeping page references.

    Args:
        pages: List of ExtractedPage items from PDF extraction.
        chunk_size: Target maximum length of each chunk in characters.
        chunk_overlap: Number of overlapping characters between adjacent chunks on a page.

    Returns:
        Ordered list of TextChunk instances.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    chunks: list[TextChunk] = []
    chunk_counter = 0

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        text_length = len(text)
        if text_length <= chunk_size:
            chunks.append(
                TextChunk(
                    chunk_index=chunk_counter,
                    page_number=page.page_number,
                    content=text,
                    char_count=text_length,
                )
            )
            chunk_counter += 1
            continue

        start = 0
        while start < text_length:
            end = min(start + chunk_size, text_length)

            # Prefer natural semantic boundaries (paragraph -> newline -> sentence -> whitespace)
            if end < text_length:
                min_split = start + chunk_size // 2
                split_pos = -1
                for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                    candidate = text.rfind(sep, min_split, end)
                    if candidate > start:
                        split_pos = candidate + (len(sep) if sep in (". ", "? ", "! ") else 0)
                        break
                if split_pos > start:
                    end = min(split_pos, text_length)

            segment = text[start:end].strip()
            if segment:
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_counter,
                        page_number=page.page_number,
                        content=segment,
                        char_count=len(segment),
                    )
                )
                chunk_counter += 1

            if end >= text_length:
                break

            # Advance with overlap while guaranteeing forward progress
            next_start = max(start + 1, end - chunk_overlap)
            start = next_start

    return chunks
