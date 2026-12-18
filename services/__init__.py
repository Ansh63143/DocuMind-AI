"""Service layer package for DocuMind AI."""

from services.assessment_service import AssessmentService, DocumentAssessmentReport
from services.auth_service import AuthError, AuthService, AuthenticatedSession
from services.embedding_service import (
    ChunkEmbeddingCache,
    get_embeddings_for_chunks,
    get_process_embedding_cache,
    get_query_embedding,
)
from services.flashcard_service import (
    FLASHCARD_COUNTS,
    FLASHCARD_DIFFICULTIES,
    FlashcardService,
    FlashcardStudySummary,
    compute_flashcard_summary,
)
from services.gemini_service import (
    AssistantAnswerSchema,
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
from services.retriever import (
    HybridRetriever,
    QueryAnalysis,
    RetrievedChunk,
    TFIDFRetriever,
    analyze_and_rewrite_query,
)
from services.session_persistence import (
    AUTH_COOKIE_NAME,
    SessionCookieManager,
    SessionCookiePayload,
)
from services.summary_service import SUMMARY_MODES, SummaryService
from services.text_chunker import TextChunk, chunk_document_pages

__all__ = [
    "AssessmentService",
    "AuthError",
    "AuthService",
    "AuthenticatedSession",
    "DocumentAssessmentReport",
    "FLASHCARD_COUNTS",
    "FLASHCARD_DIFFICULTIES",
    "FlashcardService",
    "FlashcardStudySummary",
    "compute_flashcard_summary",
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
    "HybridRetriever",
    "QueryAnalysis",
    "analyze_and_rewrite_query",
    "ChunkEmbeddingCache",
    "get_embeddings_for_chunks",
    "get_process_embedding_cache",
    "get_query_embedding",
    "AssistantAnswerSchema",
    "AUTH_COOKIE_NAME",
    "SessionCookieManager",
    "SessionCookiePayload",
    "SUMMARY_MODES",
    "SummaryService",
    "TextChunk",
    "chunk_document_pages",
]
