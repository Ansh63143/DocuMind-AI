"""Input validation helpers for uploaded PDFs and user queries."""

import hashlib


class ValidationError(Exception):
    """Raised when uploaded files or user inputs fail validation."""


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute a SHA-256 hex digest used to detect duplicate PDF uploads."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_pdf_file(
    filename: str,
    file_bytes: bytes,
    max_upload_mb: int = 15,
) -> None:
    """Validate that an uploaded file is a non-empty PDF within size limits."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValidationError(
            f"Unsupported file '{filename or 'unknown'}'. Please upload PDF files (.pdf) only."
        )

    if not file_bytes or len(file_bytes) == 0:
        raise ValidationError(
            f"The file '{filename}' is empty (0 bytes) and cannot be processed."
        )

    max_bytes = max_upload_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise ValidationError(
            f"'{filename}' is {size_mb:.2f} MB, which exceeds the {max_upload_mb} MB limit."
        )

    # Check standard PDF signature header
    header = file_bytes.lstrip()[:5]
    if header != b"%PDF-":
        raise ValidationError(
            f"'{filename}' does not appear to be a valid PDF file (missing %PDF header)."
        )


def validate_user_question(question: str) -> str:
    """Validate and clean a user's question before running retrieval."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise ValidationError("Please enter a question before submitting.")
    if len(cleaned) < 2:
        raise ValidationError("Please enter a more descriptive question.")
    return cleaned
