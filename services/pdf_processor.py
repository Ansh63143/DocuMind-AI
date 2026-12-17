"""PDF text extraction service preserving page numbers and metadata."""

from dataclasses import dataclass
import io
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from utils.helpers import clean_extracted_text


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be opened, decrypted, or parsed."""


class ScannedPDFError(PDFProcessingError):
    """Raised when a PDF contains pages but no extractable text (scanned images)."""


@dataclass
class ExtractedPage:
    """Represents cleaned text extracted from a single PDF page."""

    page_number: int
    text: str


@dataclass
class ExtractedDocument:
    """Represents all extracted pages and metadata from a PDF document."""

    page_count: int
    pages: list[ExtractedPage]
    title: str = ""
    author: str = ""


def extract_text_from_pdf(source: bytes | Path) -> ExtractedDocument:
    """
    Extract text, page numbers, and metadata from PDF bytes or a file path.

    Raises:
        PDFProcessingError: If the file is empty, encrypted, or corrupted.
        ScannedPDFError: If the PDF has pages but contains no selectable text.
    """
    try:
        if isinstance(source, Path):
            if not source.exists():
                raise PDFProcessingError(f"PDF file not found: {source.name}")
            stream = source.open("rb")
            close_after = True
        else:
            if not source:
                raise PDFProcessingError("The uploaded PDF file is empty.")
            stream = io.BytesIO(source)
            close_after = True
    except OSError as exc:
        raise PDFProcessingError(f"Unable to open PDF file: {exc}") from exc

    try:
        reader = PdfReader(stream)
        if reader.is_encrypted:
            # Try decrypting with an empty password (common for owner-locked PDFs)
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise PDFProcessingError(
                        "This PDF is password-protected. Please upload an unlocked PDF."
                    )
            except Exception as exc:
                raise PDFProcessingError(
                    "This PDF is encrypted and cannot be read without a password."
                ) from exc

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise PDFProcessingError("The PDF contains 0 pages.")

        extracted_pages: list[ExtractedPage] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned_text = clean_extracted_text(raw_text)
            if cleaned_text:
                extracted_pages.append(ExtractedPage(page_number=idx, text=cleaned_text))

        if not extracted_pages:
            raise ScannedPDFError(
                "No extractable text was found in this PDF. It appears to be a scanned "
                "or image-only document. OCR is not supported in this initial version."
            )

        meta = reader.metadata or {}
        title = str(getattr(meta, "title", "") or meta.get("/Title", "") or "").strip()
        author = str(getattr(meta, "author", "") or meta.get("/Author", "") or "").strip()

        return ExtractedDocument(
            page_count=total_pages,
            pages=extracted_pages,
            title=title,
            author=author,
        )
    except PDFProcessingError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, EOFError) as exc:
        raise PDFProcessingError(
            "The uploaded PDF appears to be corrupted or uses an unsupported structure."
        ) from exc
    except Exception as exc:
        raise PDFProcessingError(f"Unexpected error reading PDF: {exc}") from exc
    finally:
        if close_after:
            stream.close()
