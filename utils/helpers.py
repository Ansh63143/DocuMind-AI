"""General helper utilities for text cleaning, formatting, and filenames."""

from pathlib import Path
import re


def format_file_size(size_bytes: int) -> str:
    """Format a byte count into a human-readable string (B, KB, MB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from a filename."""
    base_name = Path(filename).name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
    return cleaned or "document.pdf"


def clean_extracted_text(text: str) -> str:
    """Normalize extracted PDF text by removing excess whitespace."""
    if not text:
        return ""
    # Normalize Windows/Mac line endings
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal spaces and tabs
    normalized = re.sub(r"[ \t]+", " ", normalized)
    # Remove spaces around newlines and limit consecutive blank lines to two
    normalized = re.sub(r" *\n *", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def format_page_references(pages: list[int]) -> str:
    """Format a sorted, unique list of page numbers for display."""
    unique_pages = sorted({p for p in pages if isinstance(p, int) and p > 0})
    if not unique_pages:
        return "No page references"
    return ", ".join(f"Page {p}" for p in unique_pages)


def select_representative_chunks(
    chunks: list,
    max_chars: int = 10000,
) -> str:
    """Sample document chunks evenly across a document up to max_chars."""
    if not chunks:
        return ""

    total_chars = sum(len(c.content) for c in chunks)
    if total_chars <= max_chars:
        selected = chunks
    else:
        step = max(1, len(chunks) // 12)
        selected = chunks[::step]

    parts: list[str] = []
    running = 0
    for chunk in selected:
        entry = f"[Page {chunk.page_number}]\n{chunk.content}"
        if parts and running + len(entry) > max_chars:
            break
        parts.append(entry)
        running += len(entry)
    return "\n\n".join(parts)
