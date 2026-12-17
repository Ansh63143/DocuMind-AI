"""Service layer package for DocuMind AI."""

from services.assessment_service import AssessmentService, DocumentAssessmentReport
from services.auth_service import AuthError, AuthService, AuthenticatedSession
from services.gemini_service import (
    GeminiAuthError,
    GeminiConfigError,
    GeminiError,
    GeminiNetworkError,
    GeminiRateLimitError,
    GeminiService,
    QAResult,
)
from services.pdf_processor import (
    ExtractedDocument,
    ExtractedPage,
    PDFProcessingError,
    ScannedPDFError,
    extract_text_from_pdf,
)
from services.quiz_service import (
    EvaluatedAnswer,
    QuizEvaluation,
    QuizService,
    evaluate_quiz_submission,
)
from services.retriever import RetrievedChunk, TFIDFRetriever
from services.summary_service import SUMMARY_MODES, SummaryService
from services.text_chunker import TextChunk, chunk_document_pages

__all__ = [
    "AssessmentService",
    "AuthError",
    "AuthService",
    "AuthenticatedSession",
    "DocumentAssessmentReport",
    "GeminiAuthError",
    "GeminiConfigError",
    "GeminiError",
    "GeminiNetworkError",
    "GeminiRateLimitError",
    "GeminiService",
    "QAResult",
    "ExtractedDocument",
    "ExtractedPage",
    "PDFProcessingError",
    "ScannedPDFError",
    "extract_text_from_pdf",
    "EvaluatedAnswer",
    "QuizEvaluation",
    "QuizService",
    "evaluate_quiz_submission",
    "RetrievedChunk",
    "TFIDFRetriever",
    "SUMMARY_MODES",
    "SummaryService",
    "TextChunk",
    "chunk_document_pages",
]
