"""Service layer package for DocuMind AI with lazy PEP 562 exports to prevent circular imports."""

import importlib
from typing import Any

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "AssessmentService": ("services.assessment_service", "AssessmentService"),
    "DocumentAssessmentReport": ("services.assessment_service", "DocumentAssessmentReport"),
    "AuthConnectionError": ("services.auth_service", "AuthConnectionError"),
    "AuthError": ("services.auth_service", "AuthError"),
    "AuthService": ("services.auth_service", "AuthService"),
    "AuthenticatedSession": ("services.auth_service", "AuthenticatedSession"),
    "get_token_subject": ("services.auth_service", "get_token_subject"),
    "is_token_expired": ("services.auth_service", "is_token_expired"),
    "ChunkEmbeddingCache": ("services.embedding_service", "ChunkEmbeddingCache"),
    "get_embeddings_for_chunks": ("services.embedding_service", "get_embeddings_for_chunks"),
    "get_process_embedding_cache": ("services.embedding_service", "get_process_embedding_cache"),
    "get_query_embedding": ("services.embedding_service", "get_query_embedding"),
    "FLASHCARD_COUNTS": ("services.flashcard_service", "FLASHCARD_COUNTS"),
    "FLASHCARD_DIFFICULTIES": ("services.flashcard_service", "FLASHCARD_DIFFICULTIES"),
    "FlashcardService": ("services.flashcard_service", "FlashcardService"),
    "FlashcardStudySummary": ("services.flashcard_service", "FlashcardStudySummary"),
    "compute_flashcard_summary": ("services.flashcard_service", "compute_flashcard_summary"),
    "AssistantAnswerSchema": ("services.gemini_service", "AssistantAnswerSchema"),
    "GeminiAuthError": ("services.gemini_service", "GeminiAuthError"),
    "GeminiConfigError": ("services.gemini_service", "GeminiConfigError"),
    "GeminiError": ("services.gemini_service", "GeminiError"),
    "GeminiNetworkError": ("services.gemini_service", "GeminiNetworkError"),
    "GeminiRateLimitError": ("services.gemini_service", "GeminiRateLimitError"),
    "GeminiService": ("services.gemini_service", "GeminiService"),
    "QAResult": ("services.gemini_service", "QAResult"),
    "ExtractedDocument": ("services.pdf_processor", "ExtractedDocument"),
    "ExtractedPage": ("services.pdf_processor", "ExtractedPage"),
    "PDFProcessingError": ("services.pdf_processor", "PDFProcessingError"),
    "ScannedPDFError": ("services.pdf_processor", "ScannedPDFError"),
    "extract_text_from_pdf": ("services.pdf_processor", "extract_text_from_pdf"),
    "EvaluatedAnswer": ("services.quiz_service", "EvaluatedAnswer"),
    "QuizEvaluation": ("services.quiz_service", "QuizEvaluation"),
    "QuizService": ("services.quiz_service", "QuizService"),
    "evaluate_quiz_submission": ("services.quiz_service", "evaluate_quiz_submission"),
    "HybridRetriever": ("services.retriever", "HybridRetriever"),
    "QueryAnalysis": ("services.retriever", "QueryAnalysis"),
    "RetrievedChunk": ("services.retriever", "RetrievedChunk"),
    "TFIDFRetriever": ("services.retriever", "TFIDFRetriever"),
    "analyze_and_rewrite_query": ("services.retriever", "analyze_and_rewrite_query"),
    "AUTH_COOKIE_NAME": ("services.session_persistence", "AUTH_COOKIE_NAME"),
    "SessionCookieManager": ("services.session_persistence", "SessionCookieManager"),
    "SessionCookiePayload": ("services.session_persistence", "SessionCookiePayload"),
    "SUMMARY_MODES": ("services.summary_service", "SUMMARY_MODES"),
    "SummaryService": ("services.summary_service", "SummaryService"),
    "TextChunk": ("services.text_chunker", "TextChunk"),
    "chunk_document_pages": ("services.text_chunker", "chunk_document_pages"),
}

_SUBMODULES: frozenset[str] = frozenset(
    {
        "assessment_service",
        "auth_service",
        "embedding_service",
        "flashcard_service",
        "gemini_service",
        "pdf_processor",
        "quiz_service",
        "retriever",
        "session_persistence",
        "summary_service",
        "text_chunker",
    }
)

__all__ = list(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MAP:
        module_name, attr_name = _EXPORT_MAP[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))
