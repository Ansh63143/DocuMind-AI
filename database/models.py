"""Dataclass models representing SQLite database records."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentRecord:
    """Represents a stored PDF document and its metadata."""

    id: str
    filename: str
    original_name: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    title: str = ""
    author: str = ""
    upload_path: str = ""
    created_at: str = ""


@dataclass
class DocumentChunkRecord:
    """Represents an extracted, overlapping text chunk tied to a page number."""

    id: str
    document_id: str
    chunk_index: int
    page_number: int
    content: str
    char_count: int
    created_at: str = ""


@dataclass
class ChatMessageRecord:
    """Represents a single conversational turn in the AI Document Assistant."""

    id: str
    document_id: str
    session_id: str
    role: str
    message: str
    source_pages: list[int] = field(default_factory=list)
    created_at: str = ""


@dataclass
class QuizQuestionRecord:
    """Represents a generated multiple-choice question stored for a quiz."""

    id: str
    quiz_id: str
    document_id: str
    difficulty: str
    question_text: str
    options: list[str]
    correct_answer: str
    explanation: str
    source_page: int | None = None
    created_at: str = ""


@dataclass
class AssessmentResultRecord:
    """Represents an evaluated quiz submission stored in SQLite."""

    id: str
    quiz_id: str
    document_id: str
    total_questions: int
    correct_count: int
    score_percentage: float
    feedback: str
    improvement_topics: list[str] = field(default_factory=list)
    answers: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""
