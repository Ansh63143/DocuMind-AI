"""Database package for DocuMind AI."""

from database.db import DatabaseManager, get_db_manager
from database.models import (
    AssessmentResultRecord,
    ChatMessageRecord,
    DocumentChunkRecord,
    DocumentRecord,
    QuizQuestionRecord,
)

__all__ = [
    "DatabaseManager",
    "get_db_manager",
    "DocumentRecord",
    "DocumentChunkRecord",
    "ChatMessageRecord",
    "QuizQuestionRecord",
    "AssessmentResultRecord",
]
