"""Unit tests for PDF text extraction, page preservation, and error handling."""

from pathlib import Path

from pypdf import PdfWriter
import pytest

from services.pdf_processor import PDFProcessingError, ScannedPDFError, extract_text_from_pdf


def _build_text_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a minimal valid multi-page PDF with extractable text on each page."""
    objects: list[bytes] = []

    # Object 1: Catalog
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")

    # Object 2: Pages placeholder (filled after knowing page object IDs)
    page_count = len(pages_text)
    page_obj_ids = [4 + i * 2 for i in range(page_count)]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids).encode("ascii")
    objects.append(b"<< /Type /Pages /Kids [" + kids_str + b"] /Count " + str(page_count).encode("ascii") + b" >>")

    # Object 3: Standard Helvetica font
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    # Page + Content stream pairs
    for idx, text in enumerate(pages_text):
        content_obj_id = 4 + idx * 2 + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_id} 0 R >>"
        ).encode("ascii")
        objects.append(page_dict)

        content_obj = (
            f"<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream"
        )
        objects.append(content_obj)

    pdf_parts = [b"%PDF-1.4\n"]
    offsets = [0]
    for obj_num, obj_body in enumerate(objects, start=1):
        offsets.append(sum(len(p) for p in pdf_parts))
        pdf_parts.append(f"{obj_num} 0 obj\n".encode("ascii") + obj_body + b"\nendobj\n")

    xref_offset = sum(len(p) for p in pdf_parts)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")

    return b"".join(pdf_parts + xref_lines + [trailer])


def test_extract_text_and_preserve_pages(tmp_path: Path) -> None:
    """Verify text extraction succeeds and preserves exact 1-based page numbers."""
    pdf_bytes = _build_text_pdf_bytes(
        [
            "Introduction to Retrieval Augmented Generation.",
            "TF-IDF measures term importance across chunks.",
        ]
    )
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)

    extracted = extract_text_from_pdf(pdf_path)

    assert extracted.page_count == 2
    assert len(extracted.pages) == 2
    assert extracted.pages[0].page_number == 1
    assert "Retrieval Augmented Generation" in extracted.pages[0].text
    assert extracted.pages[1].page_number == 2
    assert "TF-IDF" in extracted.pages[1].text


def test_scanned_pdf_raises_clear_error(tmp_path: Path) -> None:
    """Verify a PDF with blank/image-only pages raises ScannedPDFError."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    blank_pdf = tmp_path / "scanned.pdf"
    with blank_pdf.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(ScannedPDFError, match="OCR is not supported"):
        extract_text_from_pdf(blank_pdf)


def test_corrupted_or_empty_pdf_raises_error() -> None:
    """Verify empty bytes and malformed PDF data raise PDFProcessingError."""
    with pytest.raises(PDFProcessingError):
        extract_text_from_pdf(b"")

    with pytest.raises(PDFProcessingError):
        extract_text_from_pdf(b"%PDF-1.4\ncorrupted-binary-payload")
