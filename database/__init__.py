"""Database package for DocuMind AI (SQLite & Supabase PostgreSQL)."""

from database.db import DatabaseError, DatabaseManager, get_db_manager
from database.models import (
    AssessmentResultRecord,
    ChatMessageRecord,
    DocumentChunkRecord,
    DocumentRecord,
    FlashcardRecord,
    FlashcardSetRecord,
    QuizQuestionRecord,
)
from database.supabase_db import SupabaseDatabaseManager

__all__ = [
    "DatabaseError",
    "DatabaseManager",
    "SupabaseDatabaseManager",
    "get_db_manager",
    "DocumentRecord",
    "DocumentChunkRecord",
    "ChatMessageRecord",
    "QuizQuestionRecord",
    "AssessmentResultRecord",
    "FlashcardSetRecord",
    "FlashcardRecord",
]
