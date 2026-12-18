"""Supabase PostgreSQL & Private Storage repository enforcing per-user RLS isolation."""

from datetime import datetime, timezone
import logging
import re
from typing import Any
import uuid

from supabase import Client

from database.db import DatabaseError
from database.models import (
    AssessmentResultRecord,
    ChatMessageRecord,
    DocumentChunkRecord,
    DocumentRecord,
    FlashcardRecord,
    FlashcardSetRecord,
    QuizQuestionRecord,
)

logger = logging.getLogger("documind.supabase_db")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

_SENSITIVE_TOKEN_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*|sb_(?:publishable|secret)_[A-Za-z0-9_\-]+|AIza[A-Za-z0-9_\-]+|eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)?)"
)


def _redact_secrets(text: str) -> str:
    """Strip any JWTs, bearer tokens, or API keys before logging."""
    return _SENSITIVE_TOKEN_RE.sub("[REDACTED]", text)


def _log_db_error(operation: str, user_id: str, exc: Exception) -> None:
    """Log safe database error diagnostics without exposing tokens or API keys."""
    code = getattr(exc, "code", None)
    raw_msg = getattr(exc, "message", None) or str(exc)
    safe_msg = _redact_secrets(str(raw_msg))[:240]
    logger.warning(
        "[%s] Supabase failure (user=%s, type=%s, code=%s): %s",
        operation,
        user_id[:8] if user_id else "unknown",
        type(exc).__name__,
        code,
        safe_msg,
    )


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _format_display_ts(raw_ts: str | None) -> str:
    """Format an ISO timestamp into a clean UTC string for tables."""
    if not raw_ts:
        return ""
    return raw_ts.replace("T", " ")[:19]


class SupabaseDatabaseManager:
    """
    Repository backed by Supabase PostgreSQL + private Supabase Storage.

    Uses an authenticated user session (Publishable Key + user JWT) so all
    queries and Storage calls are strictly enforced by Postgres Row Level Security.
    """

    def __init__(
        self,
        client: Client,
        user_id: str,
        bucket_name: str = "documents-private",
    ) -> None:
        if not user_id:
            raise DatabaseError("Authenticated user ID is required for database access.")
        self.client = client
        self.user_id = user_id
        self.bucket_name = bucket_name

    # ------------------------------------------------------------------
    # Private Storage Operations
    # ------------------------------------------------------------------
    def build_storage_path(self, doc_id: str, safe_filename: str) -> str:
        """Build a user-scoped object path inside the private bucket."""
        return f"{self.user_id}/{doc_id[:8]}_{safe_filename}"

    def upload_pdf_to_storage(self, storage_path: str, file_bytes: bytes) -> str:
        """Upload PDF bytes to the user's private folder in Supabase Storage."""
        if not storage_path.startswith(f"{self.user_id}/"):
            raise DatabaseError("Invalid storage path: file must be scoped to the signed-in user.")
        try:
            self.client.storage.from_(self.bucket_name).upload(
                path=storage_path,
                file=file_bytes,
                file_options={"content-type": "application/pdf", "upsert": "false"},
            )
            return storage_path
        except Exception as exc:
            _log_db_error("upload_pdf_to_storage", self.user_id, exc)
            raise DatabaseError("Failed to upload PDF to private cloud storage. Please try again.") from exc

    def download_pdf_from_storage(self, storage_path: str) -> bytes:
        """Download private PDF bytes using the authenticated user's RLS session."""
        try:
            data = self.client.storage.from_(self.bucket_name).download(storage_path)
            return bytes(data)
        except Exception as exc:
            _log_db_error("download_pdf_from_storage", self.user_id, exc)
            raise DatabaseError("Unable to access or download this private PDF.") from exc

    def delete_pdf_from_storage(self, storage_path: str) -> None:
        """Remove a PDF object from private Supabase Storage."""
        if not storage_path:
            return
        try:
            self.client.storage.from_(self.bucket_name).remove([storage_path])
        except Exception as exc:
            _log_db_error("delete_pdf_from_storage", self.user_id, exc)

    # ------------------------------------------------------------------
    # Document Operations
    # ------------------------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> DocumentRecord | None:
        """Return the current user's document matching a SHA-256 hash, or None."""
        try:
            resp = (
                self.client.table("documents")
                .select("*")
                .eq("user_id", self.user_id)
                .eq("file_hash", file_hash)
                .limit(1)
                .execute()
            )
            rows = resp.data or []
            return self._row_to_document(rows[0]) if rows else None
        except Exception as exc:
            _log_db_error("get_document_by_hash", self.user_id, exc)
            raise DatabaseError("Failed to check duplicate document in Supabase.") from exc

    def get_document_by_id(self, document_id: str) -> DocumentRecord | None:
        """Return a document owned by the current user, or None."""
        try:
            resp = (
                self.client.table("documents")
                .select("*")
                .eq("id", document_id)
                .eq("user_id", self.user_id)
                .limit(1)
                .execute()
            )
            rows = resp.data or []
            return self._row_to_document(rows[0]) if rows else None
        except Exception as exc:
            _log_db_error("get_document_by_id", self.user_id, exc)
            raise DatabaseError("Failed to load document metadata from Supabase.") from exc

    def list_documents(self) -> list[DocumentRecord]:
        """Return all documents owned by the signed-in user ordered newest first."""
        try:
            resp = (
                self.client.table("documents")
                .select("*")
                .eq("user_id", self.user_id)
                .order("created_at", desc=True)
                .execute()
            )
            return [self._row_to_document(row) for row in (resp.data or [])]
        except Exception as exc:
            _log_db_error("list_documents", self.user_id, exc)
            raise DatabaseError("Failed to fetch documents from Supabase.") from exc

    def save_document_with_chunks(
        self,
        document: DocumentRecord,
        chunks: list[DocumentChunkRecord],
    ) -> None:
        """Insert a document and its chunks in batches; clean up on chunk failure."""
        now = document.created_at or _utc_now_iso()
        storage_path = document.storage_path or document.upload_path
        doc_payload = {
            "id": document.id,
            "user_id": self.user_id,
            "filename": document.filename,
            "original_name": document.original_name,
            "file_hash": document.file_hash,
            "file_size_bytes": document.file_size_bytes,
            "page_count": document.page_count,
            "chunk_count": len(chunks),
            "title": document.title,
            "author": document.author,
            "storage_path": storage_path,
            "created_at": now,
        }
        try:
            self.client.table("documents").insert(doc_payload).execute()
        except Exception as exc:
            _log_db_error("save_document", self.user_id, exc)
            raise DatabaseError("Failed to save document metadata to Supabase.") from exc

        try:
            chunk_payloads = [
                {
                    "id": chunk.id,
                    "user_id": self.user_id,
                    "document_id": document.id,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "content": chunk.content,
                    "char_count": chunk.char_count,
                    "created_at": chunk.created_at or now,
                }
                for chunk in chunks
            ]
            batch_size = 200
            for idx in range(0, len(chunk_payloads), batch_size):
                self.client.table("document_chunks").insert(
                    chunk_payloads[idx : idx + batch_size]
                ).execute()
        except Exception as exc:
            _log_db_error("save_document_chunks", self.user_id, exc)
            # Roll back partially inserted document row on chunk insertion error
            try:
                self.client.table("documents").delete().eq("id", document.id).eq("user_id", self.user_id).execute()
            except Exception:
                pass
            raise DatabaseError("Failed to save document chunks to Supabase.") from exc

    def delete_document(self, document_id: str) -> bool:
        """Delete a user's document row (cascading children) and remove its Storage file."""
        doc = self.get_document_by_id(document_id)
        if doc is None:
            return False

        try:
            self.client.table("documents").delete().eq("id", document_id).eq("user_id", self.user_id).execute()
        except Exception as exc:
            _log_db_error("delete_document", self.user_id, exc)
            raise DatabaseError("Failed to delete document from Supabase.") from exc

        if doc.storage_path:
            self.delete_pdf_from_storage(doc.storage_path)
        return True

    def get_chunks_for_document(self, document_id: str) -> list[DocumentChunkRecord]:
        """Return ordered chunks for a document owned by the current user."""
        try:
            resp = (
                self.client.table("document_chunks")
                .select("*")
                .eq("document_id", document_id)
                .eq("user_id", self.user_id)
                .order("chunk_index", desc=False)
                .execute()
            )
            return [
                DocumentChunkRecord(
                    id=str(row["id"]),
                    document_id=str(row["document_id"]),
                    chunk_index=int(row["chunk_index"]),
                    page_number=int(row["page_number"]),
                    content=row["content"],
                    char_count=int(row["char_count"]),
                    created_at=_format_display_ts(row.get("created_at")),
                    user_id=str(row.get("user_id", self.user_id)),
                )
                for row in (resp.data or [])
            ]
        except Exception as exc:
            _log_db_error("get_chunks_for_document", self.user_id, exc)
            raise DatabaseError("Failed to load document chunks from Supabase.") from exc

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
        """Persist a single chat turn owned by the signed-in user."""
        record = ChatMessageRecord(
            id=str(uuid.uuid4()),
            document_id=document_id,
            session_id=session_id,
            role=role,
            message=message,
            source_pages=source_pages or [],
            created_at=_utc_now_iso(),
            user_id=self.user_id,
        )
        payload = {
            "id": record.id,
            "user_id": self.user_id,
            "document_id": record.document_id,
            "session_id": record.session_id,
            "role": record.role,
            "message": record.message,
            "source_pages": record.source_pages,
            "created_at": record.created_at,
        }
        try:
            self.client.table("chat_history").insert(payload).execute()
            return record
        except Exception as exc:
            _log_db_error("add_chat_message", self.user_id, exc)
            raise DatabaseError("Failed to save chat message to Supabase.") from exc

    def get_chat_history(
        self,
        document_id: str,
        session_id: str | None = None,
    ) -> list[ChatMessageRecord]:
        """Fetch user-owned chat history for a document (optionally filtered by session)."""
        try:
            query = (
                self.client.table("chat_history")
                .select("*")
                .eq("document_id", document_id)
                .eq("user_id", self.user_id)
            )
            if session_id:
                query = query.eq("session_id", session_id)
            resp = query.order("created_at", desc=False).order("id", desc=False).execute()
            return [
                ChatMessageRecord(
                    id=str(row["id"]),
                    document_id=str(row["document_id"]),
                    session_id=row["session_id"],
                    role=row["role"],
                    message=row["message"],
                    source_pages=list(row.get("source_pages") or []),
                    created_at=_format_display_ts(row.get("created_at")),
                    user_id=str(row.get("user_id", self.user_id)),
                )
                for row in (resp.data or [])
            ]
        except Exception as exc:
            _log_db_error("get_chat_history", self.user_id, exc)
            raise DatabaseError("Failed to fetch chat history from Supabase.") from exc

    def clear_chat_history(self, document_id: str, session_id: str | None = None) -> int:
        """Delete user-owned chat history for a document/session."""
        try:
            query = (
                self.client.table("chat_history")
                .delete()
                .eq("document_id", document_id)
                .eq("user_id", self.user_id)
            )
            if session_id:
                query = query.eq("session_id", session_id)
            resp = query.execute()
            return len(resp.data or [])
        except Exception as exc:
            _log_db_error("clear_chat_history", self.user_id, exc)
            raise DatabaseError("Failed to clear chat history in Supabase.") from exc

    # ------------------------------------------------------------------
    # Quiz & Assessment Operations
    # ------------------------------------------------------------------
    def save_quiz_questions(self, questions: list[QuizQuestionRecord]) -> None:
        """Save generated MCQ quiz questions owned by the signed-in user."""
        if not questions:
            return
        now = _utc_now_iso()
        payloads = [
            {
                "id": q.id,
                "user_id": self.user_id,
                "quiz_id": q.quiz_id,
                "document_id": q.document_id,
                "difficulty": q.difficulty,
                "question_text": q.question_text,
                "options": q.options,
                "correct_answer": q.correct_answer,
                "explanation": q.explanation,
                "source_page": q.source_page,
                "created_at": q.created_at or now,
            }
            for q in questions
        ]
        try:
            self.client.table("quiz_questions").insert(payloads).execute()
        except Exception as exc:
            _log_db_error("save_quiz_questions", self.user_id, exc)
            raise DatabaseError("Failed to save quiz questions to Supabase.") from exc

    def get_quiz_questions(self, quiz_id: str) -> list[QuizQuestionRecord]:
        """Return all quiz questions for a quiz_id in deterministic order."""
        try:
            resp = (
                self.client.table("quiz_questions")
                .select("*")
                .eq("quiz_id", quiz_id)
                .eq("user_id", self.user_id)
                .order("created_at", desc=False)
                .order("id", desc=False)
                .execute()
            )
            return [
                QuizQuestionRecord(
                    id=str(row["id"]),
                    quiz_id=str(row["quiz_id"]),
                    document_id=str(row["document_id"]),
                    difficulty=row["difficulty"],
                    question_text=row["question_text"],
                    options=list(row.get("options") or []),
                    correct_answer=row["correct_answer"],
                    explanation=row["explanation"],
                    source_page=row.get("source_page"),
                    created_at=_format_display_ts(row.get("created_at")),
                    user_id=str(row.get("user_id", self.user_id)),
                )
                for row in (resp.data or [])
            ]
        except Exception as exc:
            _log_db_error("get_quiz_questions", self.user_id, exc)
            raise DatabaseError("Failed to load quiz questions from Supabase.") from exc

    def save_assessment_result(self, result: AssessmentResultRecord) -> AssessmentResultRecord:
        """Persist a Python-evaluated quiz result owned by the signed-in user."""
        created_at = result.created_at or _utc_now_iso()
        payload = {
            "id": result.id,
            "user_id": self.user_id,
            "quiz_id": result.quiz_id,
            "document_id": result.document_id,
            "total_questions": result.total_questions,
            "correct_count": result.correct_count,
            "score_percentage": result.score_percentage,
            "feedback": result.feedback,
            "improvement_topics": result.improvement_topics,
            "answers": result.answers,
            "created_at": created_at,
        }
        try:
            self.client.table("assessment_results").insert(payload).execute()
            result.created_at = _format_display_ts(created_at)
            result.user_id = self.user_id
            return result
        except Exception as exc:
            _log_db_error("save_assessment_result", self.user_id, exc)
            raise DatabaseError("Failed to save assessment result to Supabase.") from exc

    def list_assessment_results(self) -> list[dict[str, Any]]:
        """Return all user-owned assessment results paired with document names."""
        try:
            docs = {d.id: d.original_name for d in self.list_documents()}
            resp = (
                self.client.table("assessment_results")
                .select("*")
                .eq("user_id", self.user_id)
                .order("created_at", desc=True)
                .order("id", desc=True)
                .execute()
            )
            results: list[dict[str, Any]] = []
            for row in (resp.data or []):
                doc_id = str(row["document_id"])
                results.append(
                    {
                        "id": str(row["id"]),
                        "quiz_id": str(row["quiz_id"]),
                        "document_id": doc_id,
                        "document_name": docs.get(doc_id, "Document"),
                        "total_questions": int(row["total_questions"]),
                        "correct_count": int(row["correct_count"]),
                        "score_percentage": float(row["score_percentage"]),
                        "feedback": row["feedback"],
                        "improvement_topics": list(row.get("improvement_topics") or []),
                        "answers": list(row.get("answers") or []),
                        "created_at": _format_display_ts(row.get("created_at")),
                    }
                )
            return results
        except Exception as exc:
            _log_db_error("list_assessment_results", self.user_id, exc)
            raise DatabaseError("Failed to load assessment results from Supabase.") from exc

    # ------------------------------------------------------------------
    # Flashcard Set & Card Operations
    # ------------------------------------------------------------------
    def save_flashcard_set(
        self,
        flashcard_set: FlashcardSetRecord,
        cards: list[FlashcardRecord],
    ) -> None:
        """Persist a flashcard set and its cards owned by the signed-in user."""
        title = (flashcard_set.title or "").strip()
        if not title:
            raise ValueError("Flashcard set title cannot be empty.")
        if not cards:
            raise ValueError("Cannot save an empty flashcard set.")

        now = flashcard_set.created_at or _utc_now_iso()
        set_payload = {
            "id": flashcard_set.id,
            "user_id": self.user_id,
            "document_id": flashcard_set.document_id,
            "title": title,
            "difficulty": flashcard_set.difficulty,
            "card_count": len(cards),
            "created_at": now,
            "updated_at": flashcard_set.updated_at or now,
        }
        try:
            self.client.table("flashcard_sets").insert(set_payload).execute()
        except Exception as exc:
            _log_db_error("save_flashcard_set", self.user_id, exc)
            raise DatabaseError("Failed to save flashcard set to Supabase.") from exc

        try:
            card_payloads = [
                {
                    "id": c.id,
                    "user_id": self.user_id,
                    "set_id": flashcard_set.id,
                    "document_id": flashcard_set.document_id,
                    "card_index": c.card_index,
                    "question": c.question,
                    "answer": c.answer,
                    "source_page": c.source_page,
                    "status": c.status if c.status in ("unreviewed", "known", "revision") else "unreviewed",
                    "created_at": c.created_at or now,
                    "updated_at": c.updated_at or now,
                }
                for c in cards
            ]
            batch_size = 200
            for idx in range(0, len(card_payloads), batch_size):
                self.client.table("flashcards").insert(
                    card_payloads[idx : idx + batch_size]
                ).execute()
        except Exception as exc:
            _log_db_error("save_flashcards", self.user_id, exc)
            try:
                self.client.table("flashcard_sets").delete().eq("id", flashcard_set.id).eq("user_id", self.user_id).execute()
            except Exception:
                pass
            raise DatabaseError("Failed to save flashcards to Supabase.") from exc

    def get_flashcard_set(self, set_id: str) -> FlashcardSetRecord | None:
        """Return a flashcard set owned by the current user, or None."""
        try:
            resp = (
                self.client.table("flashcard_sets")
                .select("*")
                .eq("id", set_id)
                .eq("user_id", self.user_id)
                .limit(1)
                .execute()
            )
            rows = resp.data or []
            if not rows:
                return None
            row = rows[0]
            return FlashcardSetRecord(
                id=str(row["id"]),
                document_id=str(row["document_id"]),
                title=row["title"],
                difficulty=row["difficulty"],
                card_count=int(row["card_count"]),
                created_at=_format_display_ts(row.get("created_at")),
                updated_at=_format_display_ts(row.get("updated_at")),
                user_id=str(row.get("user_id", self.user_id)),
            )
        except Exception as exc:
            _log_db_error("get_flashcard_set", self.user_id, exc)
            raise DatabaseError("Failed to load flashcard set from Supabase.") from exc

    def list_flashcard_sets(self) -> list[dict[str, Any]]:
        """Return all user-owned flashcard sets enriched with document name and study progress."""
        try:
            docs = {d.id: d.original_name for d in self.list_documents()}
            sets_resp = (
                self.client.table("flashcard_sets")
                .select("*")
                .eq("user_id", self.user_id)
                .order("created_at", desc=True)
                .order("id", desc=True)
                .execute()
            )
            set_rows = sets_resp.data or []
            if not set_rows:
                return []

            cards_resp = (
                self.client.table("flashcards")
                .select("set_id, status")
                .eq("user_id", self.user_id)
                .execute()
            )
            counts_by_set: dict[str, dict[str, int]] = {}
            for c_row in (cards_resp.data or []):
                sid = str(c_row["set_id"])
                bucket = counts_by_set.setdefault(sid, {"total": 0, "known": 0, "revision": 0})
                bucket["total"] += 1
                status = c_row.get("status")
                if status == "known":
                    bucket["known"] += 1
                elif status == "revision":
                    bucket["revision"] += 1

            results: list[dict[str, Any]] = []
            for row in set_rows:
                sid = str(row["id"])
                doc_id = str(row["document_id"])
                stats = counts_by_set.get(sid, {})
                total = stats.get("total", int(row["card_count"]))
                known = stats.get("known", 0)
                revision = stats.get("revision", 0)
                unreviewed = max(0, total - known - revision)
                completion = round(((known + revision) / total) * 100.0, 1) if total > 0 else 0.0
                mastery = round((known / total) * 100.0, 1) if total > 0 else 0.0
                results.append(
                    {
                        "id": sid,
                        "document_id": doc_id,
                        "document_name": docs.get(doc_id, "Document"),
                        "title": row["title"],
                        "difficulty": row["difficulty"],
                        "card_count": total,
                        "known_count": known,
                        "revision_count": revision,
                        "unreviewed_count": unreviewed,
                        "completion_percentage": completion,
                        "mastery_percentage": mastery,
                        "created_at": _format_display_ts(row.get("created_at")),
                        "updated_at": _format_display_ts(row.get("updated_at")),
                    }
                )
            return results
        except DatabaseError:
            raise
        except Exception as exc:
            _log_db_error("list_flashcard_sets", self.user_id, exc)
            raise DatabaseError("Failed to load flashcard sets from Supabase.") from exc

    def get_flashcards_for_set(self, set_id: str) -> list[FlashcardRecord]:
        """Return ordered flashcards belonging to a user-owned flashcard set."""
        try:
            resp = (
                self.client.table("flashcards")
                .select("*")
                .eq("set_id", set_id)
                .eq("user_id", self.user_id)
                .order("card_index", desc=False)
                .order("id", desc=False)
                .execute()
            )
            return [
                FlashcardRecord(
                    id=str(row["id"]),
                    set_id=str(row["set_id"]),
                    document_id=str(row["document_id"]),
                    card_index=int(row["card_index"]),
                    question=row["question"],
                    answer=row["answer"],
                    source_page=row.get("source_page"),
                    status=row.get("status") or "unreviewed",
                    created_at=_format_display_ts(row.get("created_at")),
                    updated_at=_format_display_ts(row.get("updated_at")),
                    user_id=str(row.get("user_id", self.user_id)),
                )
                for row in (resp.data or [])
            ]
        except Exception as exc:
            _log_db_error("get_flashcards_for_set", self.user_id, exc)
            raise DatabaseError("Failed to load flashcards from Supabase.") from exc

    def rename_flashcard_set(self, set_id: str, new_title: str) -> bool:
        """Rename a user-owned flashcard set."""
        cleaned = (new_title or "").strip()
        if not cleaned:
            raise ValueError("Flashcard set title cannot be empty.")
        try:
            resp = (
                self.client.table("flashcard_sets")
                .update({"title": cleaned, "updated_at": _utc_now_iso()})
                .eq("id", set_id)
                .eq("user_id", self.user_id)
                .execute()
            )
            return len(resp.data or []) > 0
        except Exception as exc:
            _log_db_error("rename_flashcard_set", self.user_id, exc)
            raise DatabaseError("Failed to rename flashcard set in Supabase.") from exc

    def delete_flashcard_set(self, set_id: str) -> bool:
        """Delete a user-owned flashcard set (cascading its flashcards)."""
        try:
            resp = (
                self.client.table("flashcard_sets")
                .delete()
                .eq("id", set_id)
                .eq("user_id", self.user_id)
                .execute()
            )
            return len(resp.data or []) > 0
        except Exception as exc:
            _log_db_error("delete_flashcard_set", self.user_id, exc)
            raise DatabaseError("Failed to delete flashcard set from Supabase.") from exc

    def update_flashcard_status(self, card_id: str, status: str) -> bool:
        """Update study status ('unreviewed', 'known', or 'revision') for a user-owned card."""
        if status not in ("unreviewed", "known", "revision"):
            raise ValueError("Flashcard status must be 'unreviewed', 'known', or 'revision'.")
        try:
            resp = (
                self.client.table("flashcards")
                .update({"status": status, "updated_at": _utc_now_iso()})
                .eq("id", card_id)
                .eq("user_id", self.user_id)
                .execute()
            )
            return len(resp.data or []) > 0
        except Exception as exc:
            _log_db_error("update_flashcard_status", self.user_id, exc)
            raise DatabaseError("Failed to update flashcard study status in Supabase.") from exc

    def reset_flashcard_set_progress(self, set_id: str) -> bool:
        """Reset all flashcards in a user-owned set back to 'unreviewed'."""
        try:
            resp = (
                self.client.table("flashcards")
                .update({"status": "unreviewed", "updated_at": _utc_now_iso()})
                .eq("set_id", set_id)
                .eq("user_id", self.user_id)
                .execute()
            )
            return len(resp.data or []) > 0
        except Exception as exc:
            _log_db_error("reset_flashcard_set_progress", self.user_id, exc)
            raise DatabaseError("Failed to reset flashcard progress in Supabase.") from exc

    # ------------------------------------------------------------------
    # Dashboard & Health Metrics
    # ------------------------------------------------------------------
    def get_dashboard_metrics(self) -> dict[str, Any]:
        """Compute live per-user metrics from RLS-scoped Supabase tables."""
        try:
            docs = self.list_documents()
            doc_names = {d.id: d.original_name for d in docs}

            chat_resp = (
                self.client.table("chat_history")
                .select("document_id, message, created_at")
                .eq("user_id", self.user_id)
                .eq("role", "user")
                .order("created_at", desc=True)
                .execute()
            )
            user_chats = chat_resp.data or []

            quiz_resp = (
                self.client.table("quiz_questions")
                .select("quiz_id")
                .eq("user_id", self.user_id)
                .execute()
            )
            distinct_quizzes = {row["quiz_id"] for row in (quiz_resp.data or [])}

            results = self.list_assessment_results()
            avg_score = (
                round(sum(r["score_percentage"] for r in results) / len(results), 1)
                if results
                else 0.0
            )

            return {
                "total_documents": len(docs),
                "total_pages": sum(d.page_count for d in docs),
                "total_chunks": sum(d.chunk_count for d in docs),
                "total_questions_asked": len(user_chats),
                "total_quizzes": len(distinct_quizzes),
                "total_attempts": len(results),
                "avg_quiz_score": avg_score,
                "recent_documents": [
                    {
                        "id": d.id,
                        "original_name": d.original_name,
                        "page_count": d.page_count,
                        "chunk_count": d.chunk_count,
                        "file_size_bytes": d.file_size_bytes,
                        "created_at": d.created_at,
                    }
                    for d in docs[:5]
                ],
                "recent_chats": [
                    {
                        "message": row["message"],
                        "created_at": _format_display_ts(row.get("created_at")),
                        "original_name": doc_names.get(str(row["document_id"]), "Document"),
                    }
                    for row in user_chats[:5]
                ],
                "recent_results": [
                    {
                        "score_percentage": r["score_percentage"],
                        "correct_count": r["correct_count"],
                        "total_questions": r["total_questions"],
                        "created_at": r["created_at"],
                        "original_name": r["document_name"],
                    }
                    for r in results[:5]
                ],
            }
        except DatabaseError:
            raise
        except Exception as exc:
            _log_db_error("get_dashboard_metrics", self.user_id, exc)
            raise DatabaseError("Failed to compute dashboard metrics from Supabase.") from exc

    def check_connection(self) -> tuple[bool, str]:
        """Verify Supabase PostgreSQL connectivity under current user's RLS context."""
        try:
            self.client.table("documents").select("id").limit(1).execute()
            return True, "Supabase PostgreSQL Connected (RLS Active)"
        except Exception as exc:
            _log_db_error("check_connection", self.user_id, exc)
            code = getattr(exc, "code", None)
            return False, f"Supabase error ({type(exc).__name__}{f', code={code}' if code else ''})"

    def _row_to_document(self, row: dict[str, Any]) -> DocumentRecord:
        storage_path = row.get("storage_path") or ""
        return DocumentRecord(
            id=str(row["id"]),
            filename=row["filename"],
            original_name=row["original_name"],
            file_hash=row["file_hash"],
            file_size_bytes=int(row["file_size_bytes"]),
            page_count=int(row["page_count"]),
            chunk_count=int(row["chunk_count"]),
            title=row.get("title") or "",
            author=row.get("author") or "",
            upload_path=storage_path,
            created_at=_format_display_ts(row.get("created_at")),
            user_id=str(row.get("user_id", self.user_id)),
            storage_path=storage_path,
        )
