"""Unit tests for file validation, duplicate detection, and quiz evaluation."""

from pathlib import Path

import pytest

from config import settings as settings_module
from database.db import DatabaseManager
from database.models import DocumentChunkRecord, DocumentRecord, QuizQuestionRecord
from services.gemini_service import (
    GeminiConfigError,
    GeminiService,
    GeminiTimeoutError,
)
from services.quiz_service import evaluate_quiz_submission
from utils.validators import (
    ValidationError,
    compute_file_hash,
    validate_pdf_file,
    validate_user_question,
)


def test_validate_pdf_rejects_invalid_files() -> None:
    """Reject non-PDF extensions, empty files, oversized files, and invalid headers."""
    with pytest.raises(ValidationError, match="PDF files"):
        validate_pdf_file("notes.txt", b"%PDF-1.4 sample")

    with pytest.raises(ValidationError, match="empty"):
        validate_pdf_file("empty.pdf", b"")

    with pytest.raises(ValidationError, match="exceeds"):
        validate_pdf_file("big.pdf", b"%PDF-1.4" + b"a" * (2 * 1024 * 1024), max_upload_mb=1)

    with pytest.raises(ValidationError, match="%PDF header"):
        validate_pdf_file("fake.pdf", b"NOT A REAL PDF FILE")


def test_validate_pdf_accepts_valid_header() -> None:
    """Valid PDF bytes within size limit pass validation."""
    validate_pdf_file("valid.pdf", b"%PDF-1.4\n1 0 obj\n<<>>\nendobj", max_upload_mb=15)


def test_validate_user_question() -> None:
    """Empty questions raise ValidationError; valid questions are trimmed."""
    with pytest.raises(ValidationError):
        validate_user_question("   ")
    assert validate_user_question("  What is RAG?  ") == "What is RAG?"


def test_quiz_score_calculation_and_sqlite_persistence(tmp_path: Path) -> None:
    """Verify deterministic Python quiz scoring and SQLite storage."""
    db = DatabaseManager(db_path=tmp_path / "test_documind.db")

    doc_bytes = b"%PDF-1.4 test content"
    doc = DocumentRecord(
        id="doc-1",
        filename="doc-1.pdf",
        original_name="architecture.pdf",
        file_hash=compute_file_hash(doc_bytes),
        file_size_bytes=len(doc_bytes),
        page_count=2,
        chunk_count=1,
    )
    chunk = DocumentChunkRecord(
        id="ch-1",
        document_id="doc-1",
        chunk_index=0,
        page_number=1,
        content="RAG grounds LLM answers in retrieved document chunks.",
        char_count=53,
    )
    db.save_document_with_chunks(doc, [chunk])

    questions = [
        QuizQuestionRecord(
            id="q1",
            quiz_id="quiz-1",
            document_id="doc-1",
            difficulty="Easy",
            question_text="What does RAG stand for?",
            options=[
                "Retrieval-Augmented Generation",
                "Random Access Graph",
                "Relational Array Grid",
                "Recursive Auto Generator",
            ],
            correct_answer="Retrieval-Augmented Generation",
            explanation="RAG stands for Retrieval-Augmented Generation.",
            source_page=1,
        ),
        QuizQuestionRecord(
            id="q2",
            quiz_id="quiz-1",
            document_id="doc-1",
            difficulty="Easy",
            question_text="Which database does DocuMind AI use?",
            options=["SQLite", "Oracle", "Cassandra", "Neo4j"],
            correct_answer="SQLite",
            explanation="DocuMind AI stores metadata and results in SQLite.",
            source_page=2,
        ),
    ]
    db.save_quiz_questions(questions)

    evaluation = evaluate_quiz_submission(
        quiz_id="quiz-1",
        document_id="doc-1",
        questions=questions,
        user_answers={
            "q1": "Retrieval-Augmented Generation",
            "q2": "Oracle",
        },
    )

    assert evaluation.result_record.total_questions == 2
    assert evaluation.result_record.correct_count == 1
    assert evaluation.result_record.score_percentage == 50.0
    assert len(evaluation.result_record.improvement_topics) == 1

    db.save_assessment_result(evaluation.result_record)
    stored_results = db.list_assessment_results()
    assert len(stored_results) == 1
    assert stored_results[0]["score_percentage"] == 50.0
    assert stored_results[0]["document_name"] == "architecture.pdf"


def test_settings_reloads_over_cached_empty_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non-empty .env values overwrite a previously cached empty GEMINI_API_KEY."""
    temp_env = tmp_path / ".env"
    temp_env.write_text("GEMINI_API_KEY=dummy-test-value\nGEMINI_MODEL=gemini-3.8-flash\n", encoding="utf-8")

    monkeypatch.setattr(settings_module, "BASE_DIR", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "")

    loaded = settings_module.get_settings()
    assert loaded.has_api_key is True
    assert loaded.gemini_model == "gemini-3.8-flash"


def test_gemini_service_retries_max_two_times_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify temporary timeout errors retry at most 2 times (3 total attempts) and exit cleanly."""
    monkeypatch.setattr("services.gemini_service.time.sleep", lambda _s: None)
    service = GeminiService(api_key="dummy-key", model="gemini-3.8-flash", timeout_seconds=10, max_retries=2)

    attempts = {"count": 0}

    def always_timeout() -> str:
        attempts["count"] += 1
        raise TimeoutError("simulated timeout")

    with pytest.raises(GeminiTimeoutError):
        service._execute_with_retries("test_timeout", always_timeout)

    assert attempts["count"] == 3


def test_gemini_service_missing_key_raises_config_error() -> None:
    """Verify missing API key fails immediately without hanging."""
    service = GeminiService(api_key="", model="gemini-3.8-flash")
    with pytest.raises(GeminiConfigError):
        service.generate_text("Hello")


def test_settings_falls_back_to_streamlit_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Streamlit Community Cloud st.secrets fallback works when env var is unset."""
    import streamlit as st

    monkeypatch.setattr(settings_module, "BASE_DIR", tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(st, "secrets", {"GEMINI_API_KEY": "cloud-secret-placeholder"}, raising=False)

    loaded = settings_module.get_settings()
    assert loaded.has_api_key is True
