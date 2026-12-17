"""Non-destructive migration utility: copies local SQLite data & PDFs into a user's Supabase account."""

from pathlib import Path
import uuid

from database.db import DatabaseManager
from database.models import (
    AssessmentResultRecord,
    DocumentChunkRecord,
    DocumentRecord,
    QuizQuestionRecord,
)
from database.supabase_db import SupabaseDatabaseManager
from utils.helpers import sanitize_filename


def _ensure_uuid(raw_id: str, id_map: dict[str, str]) -> str:
    """Return a valid UUID string, deterministically mapping legacy IDs if needed."""
    if raw_id in id_map:
        return id_map[raw_id]
    try:
        parsed = str(uuid.UUID(str(raw_id)))
        id_map[raw_id] = parsed
        return parsed
    except ValueError:
        generated = str(uuid.uuid4())
        id_map[raw_id] = generated
        return generated


def migrate_sqlite_to_supabase(
    sqlite_db: DatabaseManager,
    supabase_db: SupabaseDatabaseManager,
    upload_pdfs: bool = True,
) -> dict[str, int]:
    """
    Copy existing local SQLite documents, chunks, chat history, quizzes,
    and assessment results into the signed-in user's Supabase account.

    Does NOT delete the local SQLite database or local uploaded PDFs.
    """
    counts = {
        "documents_migrated": 0,
        "documents_skipped_duplicate": 0,
        "chunks_migrated": 0,
        "chats_migrated": 0,
        "quizzes_migrated": 0,
        "results_migrated": 0,
    }

    local_docs = sqlite_db.list_documents()
    if not local_docs:
        return counts

    id_map: dict[str, str] = {}

    for doc in local_docs:
        existing = supabase_db.get_document_by_hash(doc.file_hash)
        if existing is not None:
            id_map[doc.id] = existing.id
            counts["documents_skipped_duplicate"] += 1
            continue

        new_doc_id = _ensure_uuid(doc.id, id_map)
        safe_name = sanitize_filename(doc.original_name)
        storage_path = supabase_db.build_storage_path(new_doc_id, safe_name)

        # Upload local PDF file to private Storage bucket if it exists on disk
        if upload_pdfs and doc.upload_path:
            local_pdf = Path(doc.upload_path)
            if local_pdf.exists() and local_pdf.is_file():
                supabase_db.upload_pdf_to_storage(storage_path, local_pdf.read_bytes())

        local_chunks = sqlite_db.get_chunks_for_document(doc.id)
        supa_doc = DocumentRecord(
            id=new_doc_id,
            filename=doc.filename,
            original_name=doc.original_name,
            file_hash=doc.file_hash,
            file_size_bytes=doc.file_size_bytes,
            page_count=doc.page_count,
            chunk_count=len(local_chunks),
            title=doc.title,
            author=doc.author,
            upload_path=storage_path,
            storage_path=storage_path,
            user_id=supabase_db.user_id,
        )
        supa_chunks = [
            DocumentChunkRecord(
                id=_ensure_uuid(c.id, id_map),
                document_id=new_doc_id,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                content=c.content,
                char_count=c.char_count,
                user_id=supabase_db.user_id,
            )
            for c in local_chunks
        ]
        supabase_db.save_document_with_chunks(supa_doc, supa_chunks)
        counts["documents_migrated"] += 1
        counts["chunks_migrated"] += len(supa_chunks)

        # Migrate chat history for this document
        for msg in sqlite_db.get_chat_history(doc.id):
            supabase_db.add_chat_message(
                document_id=new_doc_id,
                session_id=msg.session_id,
                role=msg.role,
                message=msg.message,
                source_pages=msg.source_pages,
            )
            counts["chats_migrated"] += 1

    # Migrate quiz questions & assessment results
    all_results = sqlite_db.list_assessment_results()
    migrated_quizzes: set[str] = set()
    for res in all_results:
        mapped_doc_id = id_map.get(res["document_id"])
        if not mapped_doc_id:
            continue

        old_quiz_id = res["quiz_id"]
        new_quiz_id = _ensure_uuid(old_quiz_id, id_map)

        if old_quiz_id not in migrated_quizzes:
            local_qs = sqlite_db.get_quiz_questions(old_quiz_id)
            if local_qs:
                supa_qs = [
                    QuizQuestionRecord(
                        id=_ensure_uuid(q.id, id_map),
                        quiz_id=new_quiz_id,
                        document_id=mapped_doc_id,
                        difficulty=q.difficulty,
                        question_text=q.question_text,
                        options=q.options,
                        correct_answer=q.correct_answer,
                        explanation=q.explanation,
                        source_page=q.source_page,
                        user_id=supabase_db.user_id,
                    )
                    for q in local_qs
                ]
                supabase_db.save_quiz_questions(supa_qs)
                counts["quizzes_migrated"] += 1
            migrated_quizzes.add(old_quiz_id)

        supa_res = AssessmentResultRecord(
            id=_ensure_uuid(res["id"], id_map),
            quiz_id=new_quiz_id,
            document_id=mapped_doc_id,
            total_questions=res["total_questions"],
            correct_count=res["correct_count"],
            score_percentage=res["score_percentage"],
            feedback=res["feedback"],
            improvement_topics=res["improvement_topics"],
            answers=res["answers"],
            user_id=supabase_db.user_id,
        )
        supabase_db.save_assessment_result(supa_res)
        counts["results_migrated"] += 1

    return counts
