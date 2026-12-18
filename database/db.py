"""SQLite database manager with parameterized queries and automatic schema creation."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator
import uuid

from config.settings import get_settings
from database.models import (
    AssessmentResultRecord,
    ChatMessageRecord,
    DocumentChunkRecord,
    DocumentRecord,
    FlashcardRecord,
    FlashcardSetRecord,
    QuizQuestionRecord,
)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class DatabaseError(Exception):
    """Raised when a database operation fails."""


class DatabaseManager:
    """Manages SQLite connections, schema initialization, and CRUD operations."""

    def __init__(self, db_path: Path | None = None) -> None:
        """Initialize the database manager and ensure schema exists."""
        self.db_path = db_path or get_settings().database_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Context manager yielding a SQLite connection with foreign keys enabled."""
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def initialize_schema(self) -> None:
        """Create required SQLite tables if they do not already exist."""
        schema_sql = """
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            original_name TEXT NOT NULL,
            file_hash TEXT NOT NULL UNIQUE,
            file_size_bytes INTEGER NOT NULL,
            page_count INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            title TEXT DEFAULT '',
            author TEXT DEFAULT '',
            upload_path TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS document_chunks (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            page_number INTEGER NOT NULL,
            content TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_document_id
            ON document_chunks(document_id);

        CREATE TABLE IF NOT EXISTS chat_history (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            message TEXT NOT NULL,
            source_pages_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_chat_doc_session
            ON chat_history(document_id, session_id);

        CREATE TABLE IF NOT EXISTS quiz_questions (
            id TEXT PRIMARY KEY,
            quiz_id TEXT NOT NULL,
            document_id TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            question_text TEXT NOT NULL,
            options_json TEXT NOT NULL,
            correct_answer TEXT NOT NULL,
            explanation TEXT NOT NULL,
            source_page INTEGER,
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_quiz_id
            ON quiz_questions(quiz_id);

        CREATE TABLE IF NOT EXISTS assessment_results (
            id TEXT PRIMARY KEY,
            quiz_id TEXT NOT NULL,
            document_id TEXT NOT NULL,
            total_questions INTEGER NOT NULL,
            correct_count INTEGER NOT NULL,
            score_percentage REAL NOT NULL,
            feedback TEXT NOT NULL,
            improvement_topics_json TEXT NOT NULL DEFAULT '[]',
            answers_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS flashcard_sets (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            title TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            card_count INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_flashcard_sets_created
            ON flashcard_sets(created_at DESC);

        CREATE TABLE IF NOT EXISTS flashcards (
            id TEXT PRIMARY KEY,
            set_id TEXT NOT NULL,
            document_id TEXT NOT NULL,
            card_index INTEGER NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            source_page INTEGER,
            status TEXT NOT NULL DEFAULT 'unreviewed' CHECK(status IN ('unreviewed', 'known', 'revision')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (set_id) REFERENCES flashcard_sets(id) ON DELETE CASCADE,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_flashcards_set_idx
            ON flashcards(set_id, card_index);
        """
        with self._connect() as conn:
            conn.executescript(schema_sql)

    # ------------------------------------------------------------------
    # Document Operations
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        """Return a document matching a SHA-256 file hash, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?;",
                (file_hash,),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document_by_id(self, document_id: str) -> DocumentRecord | None:
        """Return a single document by its ID, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?;",
                (document_id,),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        """Return all uploaded documents ordered from newest to oldest."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC;"
            ).fetchall()
        return [self._row_to_document(row) for row in rows]

    def save_document_with_chunks(
        self,
        document: DocumentRecord,
        chunks: list[DocumentChunkRecord],
    ) -> None:
        """Insert a document and all of its chunks atomically."""
        now = _utc_now_iso()
        doc_created = document.created_at or now
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, original_name, file_hash, file_size_bytes,
                    page_count, chunk_count, title, author, upload_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    document.id,
                    document.filename,
                    document.original_name,
                    document.file_hash,
                    document.file_size_bytes,
                    document.page_count,
                    len(chunks),
                    document.title,
                    document.author,
                    document.upload_path,
                    doc_created,
                ),
            )
            chunk_rows = [
                (
                    chunk.id,
                    document.id,
                    chunk.chunk_index,
                    chunk.page_number,
                    chunk.content,
                    chunk.char_count,
                    chunk.created_at or now,
                )
                for chunk in chunks
            ]
            conn.executemany(
                """
                INSERT INTO document_chunks (
                    id, document_id, chunk_index, page_number, content, char_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                chunk_rows,
            )

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and cascade-delete related chunks, chats, quizzes, and results."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM documents WHERE id = ?;",
                (document_id,),
            )
        return cursor.rowcount > 0

    def get_chunks_for_document(self, document_id: str) -> list[DocumentChunkRecord]:
        """Return all ordered text chunks for a given document."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM document_chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC;
                """,
                (document_id,),
            ).fetchall()
        return [
            DocumentChunkRecord(
                id=row["id"],
                document_id=row["document_id"],
                chunk_index=row["chunk_index"],
                page_number=row["page_number"],
                content=row["content"],
                char_count=row["char_count"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Chat History Operations
    # ------------------------------------------------------------------
    def add_chat_message(
        self,
        document_id: str,
        session_id: str,
        role: str,
        message: str,
        source_pages: list[int] | None = None,
    ) -> ChatMessageRecord:
        """Persist a single user or assistant chat message."""
        record = ChatMessageRecord(
            id=str(uuid.uuid4()),
            document_id=document_id,
            session_id=session_id,
            role=role,
            message=message,
            source_pages=source_pages or [],
            created_at=_utc_now_iso(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_history (
                    id, document_id, session_id, role, message, source_pages_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.id,
                    record.document_id,
                    record.session_id,
                    record.role,
                    record.message,
                    json.dumps(record.source_pages),
                    record.created_at,
                ),
            )
        return record

    def get_chat_history(
        self,
        document_id: str,
        session_id: str | None = None,
    ) -> list[ChatMessageRecord]:
        """Fetch chat history for a document (optionally filtered by session)."""
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT * FROM chat_history
                    WHERE document_id = ? AND session_id = ?
                    ORDER BY created_at ASC, rowid ASC;
                    """,
                    (document_id, session_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM chat_history
                    WHERE document_id = ?
                    ORDER BY created_at ASC, rowid ASC;
                    """,
                    (document_id,),
                ).fetchall()
        return [
            ChatMessageRecord(
                id=row["id"],
                document_id=row["document_id"],
                session_id=row["session_id"],
                role=row["role"],
                message=row["message"],
                source_pages=json.loads(row["source_pages_json"] or "[]"),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def clear_chat_history(self, document_id: str, session_id: str | None = None) -> int:
        """Delete chat messages for a document/session and return rows removed."""
        with self._connect() as conn:
            if session_id:
                cursor = conn.execute(
                    "DELETE FROM chat_history WHERE document_id = ? AND session_id = ?;",
                    (document_id, session_id),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM chat_history WHERE document_id = ?;",
                    (document_id,),
                )
        return cursor.rowcount

    # ------------------------------------------------------------------
    # Quiz & Assessment Operations
    # ------------------------------------------------------------------
    def save_quiz_questions(self, questions: list[QuizQuestionRecord]) -> None:
        """Save a batch of generated MCQ quiz questions."""
        now = _utc_now_iso()
        rows = [
            (
                q.id,
                q.quiz_id,
                q.document_id,
                q.difficulty,
                q.question_text,
                json.dumps(q.options),
                q.correct_answer,
                q.explanation,
                q.source_page,
                q.created_at or now,
            )
            for q in questions
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO quiz_questions (
                    id, quiz_id, document_id, difficulty, question_text,
                    options_json, correct_answer, explanation, source_page, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )

    def get_quiz_questions(self, quiz_id: str) -> list[QuizQuestionRecord]:
        """Return all questions belonging to a quiz_id."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM quiz_questions
                WHERE quiz_id = ?
                ORDER BY rowid ASC;
                """,
                (quiz_id,),
            ).fetchall()
        return [
            QuizQuestionRecord(
                id=row["id"],
                quiz_id=row["quiz_id"],
                document_id=row["document_id"],
                difficulty=row["difficulty"],
                question_text=row["question_text"],
                options=json.loads(row["options_json"]),
                correct_answer=row["correct_answer"],
                explanation=row["explanation"],
                source_page=row["source_page"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def save_assessment_result(self, result: AssessmentResultRecord) -> AssessmentResultRecord:
        """Persist an evaluated quiz result."""
        created_at = result.created_at or _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO assessment_results (
                    id, quiz_id, document_id, total_questions, correct_count,
                    score_percentage, feedback, improvement_topics_json, answers_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    result.id,
                    result.quiz_id,
                    result.document_id,
                    result.total_questions,
                    result.correct_count,
                    result.score_percentage,
                    result.feedback,
                    json.dumps(result.improvement_topics),
                    json.dumps(result.answers),
                    created_at,
                ),
            )
        result.created_at = created_at
        return result

    def list_assessment_results(self) -> list[dict[str, Any]]:
        """Return all assessment results joined with document names."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT ar.*, d.original_name AS document_name
                FROM assessment_results ar
                JOIN documents d ON d.id = ar.document_id
                ORDER BY ar.created_at DESC, ar.rowid DESC;
                """
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "id": row["id"],
                    "quiz_id": row["quiz_id"],
                    "document_id": row["document_id"],
                    "document_name": row["document_name"],
                    "total_questions": row["total_questions"],
                    "correct_count": row["correct_count"],
                    "score_percentage": row["score_percentage"],
                    "feedback": row["feedback"],
                    "improvement_topics": json.loads(row["improvement_topics_json"] or "[]"),
                    "answers": json.loads(row["answers_json"] or "[]"),
                    "created_at": row["created_at"],
                }
            )
        return results

    # ------------------------------------------------------------------
    # Flashcard Set & Card Operations
    # ------------------------------------------------------------------
    def save_flashcard_set(
        self,
        flashcard_set: FlashcardSetRecord,
        cards: list[FlashcardRecord],
    ) -> None:
        """Persist a flashcard set and its cards atomically in SQLite."""
        title = (flashcard_set.title or "").strip()
        if not title:
            raise ValueError("Flashcard set title cannot be empty.")
        if not cards:
            raise ValueError("Cannot save an empty flashcard set.")

        now = _utc_now_iso()
        set_created = flashcard_set.created_at or now
        set_updated = flashcard_set.updated_at or set_created
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO flashcard_sets (
                    id, document_id, title, difficulty, card_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    flashcard_set.id,
                    flashcard_set.document_id,
                    title,
                    flashcard_set.difficulty,
                    len(cards),
                    set_created,
                    set_updated,
                ),
            )
            card_rows = [
                (
                    c.id,
                    flashcard_set.id,
                    flashcard_set.document_id,
                    c.card_index,
                    c.question,
                    c.answer,
                    c.source_page,
                    c.status if c.status in ("unreviewed", "known", "revision") else "unreviewed",
                    c.created_at or now,
                    c.updated_at or now,
                )
                for c in cards
            ]
            conn.executemany(
                """
                INSERT INTO flashcards (
                    id, set_id, document_id, card_index, question, answer,
                    source_page, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                card_rows,
            )

    def get_flashcard_set(self, set_id: str) -> FlashcardSetRecord | None:
        """Return a single flashcard set by ID, or None."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM flashcard_sets WHERE id = ?;",
                (set_id,),
            ).fetchone()
        if not row:
            return None
        return FlashcardSetRecord(
            id=row["id"],
            document_id=row["document_id"],
            title=row["title"],
            difficulty=row["difficulty"],
            card_count=int(row["card_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_flashcard_sets(self) -> list[dict[str, Any]]:
        """Return all saved flashcard sets joined with document name and study counts."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    fs.id,
                    fs.document_id,
                    d.original_name AS document_name,
                    fs.title,
                    fs.difficulty,
                    fs.card_count,
                    fs.created_at,
                    fs.updated_at,
                    COALESCE(SUM(CASE WHEN fc.status = 'known' THEN 1 ELSE 0 END), 0) AS known_count,
                    COALESCE(SUM(CASE WHEN fc.status = 'revision' THEN 1 ELSE 0 END), 0) AS revision_count,
                    COUNT(fc.id) AS actual_count
                FROM flashcard_sets fs
                JOIN documents d ON d.id = fs.document_id
                LEFT JOIN flashcards fc ON fc.set_id = fs.id
                GROUP BY fs.id
                ORDER BY fs.created_at DESC, fs.rowid DESC;
                """
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            total = int(row["actual_count"] or row["card_count"])
            known = int(row["known_count"] or 0)
            revision = int(row["revision_count"] or 0)
            unreviewed = max(0, total - known - revision)
            completion = round(((known + revision) / total) * 100.0, 1) if total > 0 else 0.0
            mastery = round((known / total) * 100.0, 1) if total > 0 else 0.0
            results.append(
                {
                    "id": row["id"],
                    "document_id": row["document_id"],
                    "document_name": row["document_name"],
                    "title": row["title"],
                    "difficulty": row["difficulty"],
                    "card_count": total,
                    "known_count": known,
                    "revision_count": revision,
                    "unreviewed_count": unreviewed,
                    "completion_percentage": completion,
                    "mastery_percentage": mastery,
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
        return results

    def get_flashcards_for_set(self, set_id: str) -> list[FlashcardRecord]:
        """Return ordered flashcards for a set_id."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM flashcards
                WHERE set_id = ?
                ORDER BY card_index ASC, rowid ASC;
                """,
                (set_id,),
            ).fetchall()
        return [
            FlashcardRecord(
                id=row["id"],
                set_id=row["set_id"],
                document_id=row["document_id"],
                card_index=int(row["card_index"]),
                question=row["question"],
                answer=row["answer"],
                source_page=row["source_page"],
                status=row["status"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def rename_flashcard_set(self, set_id: str, new_title: str) -> bool:
        """Rename a flashcard set."""
        cleaned = (new_title or "").strip()
        if not cleaned:
            raise ValueError("Flashcard set title cannot be empty.")
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE flashcard_sets SET title = ?, updated_at = ? WHERE id = ?;",
                (cleaned, _utc_now_iso(), set_id),
            )
        return cursor.rowcount > 0

    def delete_flashcard_set(self, set_id: str) -> bool:
        """Delete a flashcard set and cascade-delete its flashcards."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM flashcard_sets WHERE id = ?;",
                (set_id,),
            )
        return cursor.rowcount > 0

    def update_flashcard_status(self, card_id: str, status: str) -> bool:
        """Update the study status for a flashcard."""
        if status not in ("unreviewed", "known", "revision"):
            raise ValueError("Flashcard status must be 'unreviewed', 'known', or 'revision'.")
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE flashcards SET status = ?, updated_at = ? WHERE id = ?;",
                (status, _utc_now_iso(), card_id),
            )
        return cursor.rowcount > 0

    def reset_flashcard_set_progress(self, set_id: str) -> bool:
        """Reset all flashcards in a set to 'unreviewed'."""
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE flashcards SET status = 'unreviewed', updated_at = ? WHERE set_id = ?;",
                (_utc_now_iso(), set_id),
            )
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Dashboard & Health Metrics
    # ------------------------------------------------------------------
    def get_dashboard_metrics(self) -> dict[str, Any]:
        """Compute real-time aggregate metrics from SQLite tables."""
        with self._connect() as conn:
            doc_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_documents,
                    COALESCE(SUM(page_count), 0) AS total_pages,
                    COALESCE(SUM(chunk_count), 0) AS total_chunks
                FROM documents;
                """
            ).fetchone()

            question_stats = conn.execute(
                """
                SELECT COUNT(*) AS total_questions_asked
                FROM chat_history
                WHERE role = 'user';
                """
            ).fetchone()

            quiz_stats = conn.execute(
                """
                SELECT COUNT(DISTINCT quiz_id) AS total_quizzes
                FROM quiz_questions;
                """
            ).fetchone()

            score_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_attempts,
                    COALESCE(AVG(score_percentage), 0.0) AS avg_score
                FROM assessment_results;
                """
            ).fetchone()

            recent_docs = conn.execute(
                """
                SELECT id, original_name, page_count, chunk_count, file_size_bytes, created_at
                FROM documents
                ORDER BY created_at DESC
                LIMIT 5;
                """
            ).fetchall()

            recent_chats = conn.execute(
                """
                SELECT ch.message, ch.created_at, d.original_name
                FROM chat_history ch
                JOIN documents d ON d.id = ch.document_id
                WHERE ch.role = 'user'
                ORDER BY ch.created_at DESC, ch.rowid DESC
                LIMIT 5;
                """
            ).fetchall()

            recent_results = conn.execute(
                """
                SELECT ar.score_percentage, ar.correct_count, ar.total_questions, ar.created_at, d.original_name
                FROM assessment_results ar
                JOIN documents d ON d.id = ar.document_id
                ORDER BY ar.created_at DESC, ar.rowid DESC
                LIMIT 5;
                """
            ).fetchall()

        return {
            "total_documents": int(doc_stats["total_documents"]),
            "total_pages": int(doc_stats["total_pages"]),
            "total_chunks": int(doc_stats["total_chunks"]),
            "total_questions_asked": int(question_stats["total_questions_asked"]),
            "total_quizzes": int(quiz_stats["total_quizzes"]),
            "total_attempts": int(score_stats["total_attempts"]),
            "avg_quiz_score": round(float(score_stats["avg_score"]), 1),
            "recent_documents": [dict(r) for r in recent_docs],
            "recent_chats": [dict(r) for r in recent_chats],
            "recent_results": [dict(r) for r in recent_results],
        }

    def check_connection(self) -> tuple[bool, str]:
        """Verify SQLite connectivity and return status."""
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1;").fetchone()
            return True, f"Connected ({self.db_path.name})"
        except DatabaseError as exc:
            return False, str(exc)

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            filename=row["filename"],
            original_name=row["original_name"],
            file_hash=row["file_hash"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            title=row["title"] or "",
            author=row["author"] or "",
            upload_path=row["upload_path"] or "",
            created_at=row["created_at"],
        )


def get_db_manager(db_path: Path | None = None) -> DatabaseManager:
    """Factory helper returning an initialized DatabaseManager."""
    return DatabaseManager(db_path=db_path)
