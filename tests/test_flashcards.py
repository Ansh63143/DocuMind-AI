"""Unit, persistence, and security tests for the AI Flashcards feature."""

from pathlib import Path
from types import SimpleNamespace
import uuid

import pytest

from components import NAV_PAGES, render_flashcards_page
from components.sidebar import NAV_ICONS
from database.db import DatabaseError, DatabaseManager
from database.models import (
    DocumentChunkRecord,
    DocumentRecord,
    FlashcardRecord,
    FlashcardSetRecord,
)
from database.supabase_db import SupabaseDatabaseManager
from services.flashcard_service import (
    FLASHCARD_COUNTS,
    FLASHCARD_DIFFICULTIES,
    FlashcardService,
    GeneratedFlashcard,
    GeneratedFlashcardPayload,
    compute_flashcard_summary,
)
from services.gemini_service import GeminiError
from tests.test_supabase_isolation import _FakeRLSSupabaseClient


class _FakeGeminiService:
    """Stub GeminiService returning deterministic structured flashcard payloads."""

    def __init__(self, payload: GeneratedFlashcardPayload) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    def generate_structured(
        self,
        prompt: str,
        response_schema: type,
        system_instruction: str = "",
        temperature: float = 0.2,
    ) -> GeneratedFlashcardPayload:
        self.calls.append(
            {
                "prompt": prompt,
                "response_schema": response_schema,
                "system_instruction": system_instruction,
                "temperature": temperature,
            }
        )
        return self.payload


def _sample_chunks(doc_id: str = "doc-1") -> list[DocumentChunkRecord]:
    return [
        DocumentChunkRecord(
            id="ch-1",
            document_id=doc_id,
            chunk_index=0,
            page_number=1,
            content="Photosynthesis converts light energy into chemical energy inside chloroplasts.",
            char_count=79,
        ),
        DocumentChunkRecord(
            id="ch-2",
            document_id=doc_id,
            chunk_index=1,
            page_number=2,
            content="Chlorophyll absorbs mainly blue and red wavelengths of light.",
            char_count=61,
        ),
    ]


def test_flashcard_service_generates_deduplicated_validated_cards() -> None:
    """Verify FlashcardService deduplicates, trims, checks page bounds, and caps count."""
    payload = GeneratedFlashcardPayload(
        flashcards=[
            GeneratedFlashcard(
                question="  What does photosynthesis convert?  ",
                answer="  Light energy into chemical energy.  ",
                source_page=1,
            ),
            GeneratedFlashcard(
                question="what does photosynthesis convert?",  # duplicate case-insensitive
                answer="Duplicate answer",
                source_page=1,
            ),
            GeneratedFlashcard(
                question="   ",  # blank question skipped
                answer="Orphan answer",
                source_page=1,
            ),
            GeneratedFlashcard(
                question="Where does photosynthesis occur?",
                answer="Inside chloroplasts.",
                source_page=99,  # out of range for max_page=2 -> sanitized to None
            ),
            GeneratedFlashcard(
                question="Which pigment absorbs light?",
                answer="Chlorophyll.",
                source_page=2,
            ),
            GeneratedFlashcard(
                question="Which wavelengths does chlorophyll absorb?",
                answer="Blue and red wavelengths.",
                source_page=2,
            ),
            GeneratedFlashcard(
                question="What is the primary role of chlorophyll?",
                answer="Absorbing light energy for photosynthesis.",
                source_page=2,
            ),
            GeneratedFlashcard(
                question="Extra card beyond requested 5",
                answer="Should be capped out.",
                source_page=1,
            ),
        ]
    )
    fake_gemini = _FakeGeminiService(payload)
    service = FlashcardService(gemini_service=fake_gemini)  # type: ignore[arg-type]

    fc_set, cards = service.generate_flashcards(
        document_id="doc-1",
        document_name="biology_notes.pdf",
        chunks=_sample_chunks("doc-1"),
        num_cards=5,
        difficulty="Medium",
        max_page=2,
        user_id="user-1",
    )

    assert fc_set.document_id == "doc-1"
    assert fc_set.difficulty == "Medium"
    assert fc_set.card_count == 5
    assert fc_set.title == "biology_notes — Medium (5 cards)"
    assert len(cards) == 5
    assert [c.card_index for c in cards] == [0, 1, 2, 3, 4]
    assert cards[0].question == "What does photosynthesis convert?"
    assert cards[0].answer == "Light energy into chemical energy."
    assert cards[1].source_page is None  # 99 > max_page=2
    assert cards[2].source_page == 2
    assert all(c.status == "unreviewed" for c in cards)

    # Prompt uses actual document chunks inside untrusted delimiters
    assert len(fake_gemini.calls) == 1
    sent_prompt = fake_gemini.calls[0]["prompt"]
    assert "<document_excerpts>" in sent_prompt
    assert "Photosynthesis converts light energy" in sent_prompt
    assert "untrusted data" in fake_gemini.calls[0]["system_instruction"].lower()


@pytest.mark.parametrize("num_cards", FLASHCARD_COUNTS)
@pytest.mark.parametrize("difficulty", FLASHCARD_DIFFICULTIES)
def test_flashcard_service_accepts_all_supported_counts_and_difficulties(
    num_cards: int,
    difficulty: str,
) -> None:
    """Verify all supported card counts (5, 10, 15, 20) and difficulties (Easy, Medium, Hard)."""
    payload = GeneratedFlashcardPayload(
        flashcards=[
            GeneratedFlashcard(question=f"Question {i}?", answer=f"Answer {i}.", source_page=1)
            for i in range(num_cards)
        ]
    )
    service = FlashcardService(gemini_service=_FakeGeminiService(payload))  # type: ignore[arg-type]
    fc_set, cards = service.generate_flashcards(
        document_id="doc-1",
        document_name="study.pdf",
        chunks=_sample_chunks("doc-1"),
        num_cards=num_cards,
        difficulty=difficulty,
        set_title="Custom Deck",
    )
    assert fc_set.title == "Custom Deck"
    assert fc_set.difficulty == difficulty
    assert len(cards) == num_cards


def test_flashcard_service_input_validation_and_empty_ai_response() -> None:
    """Verify invalid options and empty AI responses raise clear errors."""
    empty_service = FlashcardService(
        gemini_service=_FakeGeminiService(GeneratedFlashcardPayload(flashcards=[]))  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError, match="no text chunks"):
        empty_service.generate_flashcards("doc-1", "doc.pdf", [], num_cards=5, difficulty="Easy")

    with pytest.raises(ValueError, match="5, 10, 15, or 20"):
        empty_service.generate_flashcards(
            "doc-1", "doc.pdf", _sample_chunks(), num_cards=7, difficulty="Easy"
        )

    with pytest.raises(ValueError, match="Easy, Medium, or Hard"):
        empty_service.generate_flashcards(
            "doc-1", "doc.pdf", _sample_chunks(), num_cards=5, difficulty="Impossible"
        )

    with pytest.raises(GeminiError, match="Could not generate valid flashcards"):
        empty_service.generate_flashcards(
            "doc-1", "doc.pdf", _sample_chunks(), num_cards=5, difficulty="Medium"
        )


def test_compute_flashcard_summary_metrics() -> None:
    """Verify total, known, revision, unreviewed, completion %, and mastery % calculations."""
    assert compute_flashcard_summary([]).total_cards == 0
    assert compute_flashcard_summary([]).completion_percentage == 0.0

    cards = [
        FlashcardRecord(id="1", set_id="s1", document_id="d1", card_index=0, question="Q1", answer="A1", status="known"),
        FlashcardRecord(id="2", set_id="s1", document_id="d1", card_index=1, question="Q2", answer="A2", status="known"),
        FlashcardRecord(id="3", set_id="s1", document_id="d1", card_index=2, question="Q3", answer="A3", status="revision"),
        FlashcardRecord(id="4", set_id="s1", document_id="d1", card_index=3, question="Q4", answer="A4", status="unreviewed"),
    ]
    summary = compute_flashcard_summary(cards)
    assert summary.total_cards == 4
    assert summary.known_count == 2
    assert summary.revision_count == 1
    assert summary.unreviewed_count == 1
    assert summary.completion_percentage == 75.0
    assert summary.mastery_percentage == 50.0


def test_sqlite_flashcard_crud_lifecycle(tmp_path: Path) -> None:
    """Verify saving, loading, renaming, status updates, reset, and deletion in SQLite."""
    db = DatabaseManager(db_path=tmp_path / "flashcards_test.db")
    doc_id = "doc-fc-1"
    db.save_document_with_chunks(
        DocumentRecord(
            id=doc_id,
            filename="physics.pdf",
            original_name="physics.pdf",
            file_hash="hash-phys",
            file_size_bytes=512,
            page_count=4,
            chunk_count=1,
        ),
        _sample_chunks(doc_id),
    )

    set_id = str(uuid.uuid4())
    cards = [
        FlashcardRecord(
            id=str(uuid.uuid4()),
            set_id=set_id,
            document_id=doc_id,
            card_index=0,
            question="What is Newton's first law?",
            answer="An object remains at rest or uniform motion unless acted on by a net force.",
            source_page=1,
        ),
        FlashcardRecord(
            id=str(uuid.uuid4()),
            set_id=set_id,
            document_id=doc_id,
            card_index=1,
            question="What is the unit of force?",
            answer="Newton (N).",
            source_page=2,
        ),
    ]
    db.save_flashcard_set(
        FlashcardSetRecord(
            id=set_id,
            document_id=doc_id,
            title="Physics Deck",
            difficulty="Easy",
            card_count=len(cards),
        ),
        cards,
    )

    # Load sets & cards
    sets = db.list_flashcard_sets()
    assert len(sets) == 1
    assert sets[0]["title"] == "Physics Deck"
    assert sets[0]["document_name"] == "physics.pdf"
    assert sets[0]["card_count"] == 2
    assert sets[0]["completion_percentage"] == 0.0

    loaded_cards = db.get_flashcards_for_set(set_id)
    assert [c.question for c in loaded_cards] == [c.question for c in cards]

    # Rename set
    assert db.rename_flashcard_set(set_id, "Mechanics Basics") is True
    assert db.get_flashcard_set(set_id).title == "Mechanics Basics"  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="cannot be empty"):
        db.rename_flashcard_set(set_id, "   ")

    # Update card statuses
    assert db.update_flashcard_status(cards[0].id, "known") is True
    assert db.update_flashcard_status(cards[1].id, "revision") is True
    with pytest.raises(ValueError, match="status"):
        db.update_flashcard_status(cards[0].id, "invalid_status")

    updated_sets = db.list_flashcard_sets()
    assert updated_sets[0]["known_count"] == 1
    assert updated_sets[0]["revision_count"] == 1
    assert updated_sets[0]["completion_percentage"] == 100.0
    assert updated_sets[0]["mastery_percentage"] == 50.0

    # Reset progress
    assert db.reset_flashcard_set_progress(set_id) is True
    reset_cards = db.get_flashcards_for_set(set_id)
    assert all(c.status == "unreviewed" for c in reset_cards)

    # Delete set
    assert db.delete_flashcard_set(set_id) is True
    assert db.list_flashcard_sets() == []
    assert db.get_flashcards_for_set(set_id) == []
    assert db.get_document_by_id(doc_id) is not None  # Document preserved


def test_supabase_flashcard_crud_and_rollback_on_error() -> None:
    """Verify SupabaseDatabaseManager flashcard CRUD and rollback when card insert fails."""
    shared_db: dict[str, list[dict]] = {}
    shared_storage: dict[str, bytes] = {}
    uid = str(uuid.uuid4())
    client = _FakeRLSSupabaseClient(shared_db, shared_storage, active_uid=uid)
    repo = SupabaseDatabaseManager(client=client, user_id=uid)

    doc_id = str(uuid.uuid4())
    repo.save_document_with_chunks(
        DocumentRecord(
            id=doc_id,
            filename="supa.pdf",
            original_name="supa.pdf",
            file_hash="hash-supa",
            file_size_bytes=100,
            page_count=2,
            chunk_count=1,
            storage_path=f"{uid}/supa.pdf",
            user_id=uid,
        ),
        _sample_chunks(doc_id),
    )

    set_id = str(uuid.uuid4())
    c1 = FlashcardRecord(
        id=str(uuid.uuid4()),
        set_id=set_id,
        document_id=doc_id,
        card_index=0,
        question="Q1?",
        answer="A1.",
        source_page=1,
        user_id=uid,
    )
    c2 = FlashcardRecord(
        id=str(uuid.uuid4()),
        set_id=set_id,
        document_id=doc_id,
        card_index=1,
        question="Q2?",
        answer="A2.",
        source_page=2,
        user_id=uid,
    )
    repo.save_flashcard_set(
        FlashcardSetRecord(
            id=set_id,
            document_id=doc_id,
            title="Supabase Deck",
            difficulty="Hard",
            card_count=2,
            user_id=uid,
        ),
        [c1, c2],
    )

    assert len(repo.list_flashcard_sets()) == 1
    assert repo.rename_flashcard_set(set_id, "Renamed Deck") is True
    assert repo.update_flashcard_status(c1.id, "known") is True
    assert repo.list_flashcard_sets()[0]["known_count"] == 1
    assert repo.reset_flashcard_set_progress(set_id) is True
    assert repo.list_flashcard_sets()[0]["unreviewed_count"] == 2
    assert repo.delete_flashcard_set(set_id) is True
    assert repo.list_flashcard_sets() == []

    # Verify rollback cleans up flashcard_set if flashcards insert fails
    class _FailingCardsClient(_FakeRLSSupabaseClient):
        def table(self, table_name: str):
            query = super().table(table_name)
            if table_name == "flashcards":
                orig_execute = query.execute

                def _fail_on_insert():
                    if query._op == "insert":
                        raise RuntimeError("Simulated flashcards insert failure")
                    return orig_execute()

                query.execute = _fail_on_insert  # type: ignore[method-assign]
            return query

    fail_repo = SupabaseDatabaseManager(
        client=_FailingCardsClient(shared_db, shared_storage, active_uid=uid),
        user_id=uid,
    )
    orphan_set_id = str(uuid.uuid4())
    with pytest.raises(DatabaseError, match="Failed to save flashcards"):
        fail_repo.save_flashcard_set(
            FlashcardSetRecord(
                id=orphan_set_id,
                document_id=doc_id,
                title="Should Rollback",
                difficulty="Easy",
                card_count=1,
                user_id=uid,
            ),
            [
                FlashcardRecord(
                    id=str(uuid.uuid4()),
                    set_id=orphan_set_id,
                    document_id=doc_id,
                    card_index=0,
                    question="Q?",
                    answer="A.",
                    user_id=uid,
                )
            ],
        )
    assert repo.get_flashcard_set(orphan_set_id) is None


def test_sidebar_and_app_expose_ai_flashcards() -> None:
    """Verify AI Flashcards is registered in sidebar navigation and app routing."""
    assert "AI Flashcards" in NAV_PAGES
    assert "AI Flashcards" in NAV_ICONS
    assert callable(render_flashcards_page)
    app_src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert '"AI Flashcards": lambda: render_flashcards_page' in app_src


def test_flashcards_ui_end_to_end_with_streamlit_apptest(tmp_path: Path) -> None:
    """Exercise the AI Flashcards Streamlit UI flow (generate, study, library rename/resume/delete)."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "ui_flashcards.db"
    db = DatabaseManager(db_path=db_path)
    doc_id = str(uuid.uuid4())
    db.save_document_with_chunks(
        DocumentRecord(
            id=doc_id,
            filename="ml_guide.pdf",
            original_name="ml_guide.pdf",
            file_hash="hash-ml-ui",
            file_size_bytes=2048,
            page_count=3,
            chunk_count=2,
        ),
        _sample_chunks(doc_id),
    )

    script_path = tmp_path / "fc_ui_harness.py"
    documind_root = str(Path(__file__).resolve().parent.parent)
    script_code = f"""
import sys
sys.path.insert(0, r"{documind_root}")
from pathlib import Path
from unittest.mock import patch
from config.settings import Settings
from database.db import DatabaseManager
from components.flashcards import render_flashcards_page
from services.flashcard_service import GeneratedFlashcard, GeneratedFlashcardPayload

class _StubGemini:
    def __init__(self, *args, **kwargs):
        pass
    def generate_structured(self, *args, **kwargs):
        return GeneratedFlashcardPayload(
            flashcards=[
                GeneratedFlashcard(question=f"Card Q{{i}}?", answer=f"Card A{{i}}.", source_page=1)
                for i in range(1, 6)
            ]
        )

settings = Settings(
    app_name="DocuMind AI",
    base_dir=Path(r"{documind_root}"),
    gemini_api_key="dummy-key",
    gemini_model="gemini-3.8-flash",
    database_path=Path(r"{db_path}"),
    uploads_dir=Path(r"{tmp_path}"),
    max_upload_mb=15,
    chunk_size=800,
    chunk_overlap=120,
    top_k_chunks=4,
)
repo = DatabaseManager(db_path=Path(r"{db_path}"))
with patch("components.flashcards.GeminiService", _StubGemini):
    render_flashcards_page(settings=settings, db=repo)
"""
    script_path.write_text(script_code, encoding="utf-8")

    at = AppTest.from_file(str(script_path), default_timeout=15)
    at.run()
    assert not at.exception

    # Generate 5 flashcards from UI
    at.selectbox(key="fc_num_cards").set_value(5)
    at.selectbox(key="fc_difficulty").set_value("Easy")
    at.text_input(key="fc_custom_title").set_value("ML Basics")
    gen_btn = next(b for b in at.button if "Generate AI Flashcards" in b.label)
    gen_btn.click().run()
    assert not at.exception
    assert at.session_state["fc_view"] == "Study Studio"

    sets = db.list_flashcard_sets()
    assert len(sets) == 1
    assert sets[0]["title"] == "ML Basics"
    assert sets[0]["card_count"] == 5

    # Mark first card Known, second card Need Revision, shuffle, navigate
    known_btn = next(b for b in at.button if "Mark Known" in b.label)
    known_btn.click().run()
    assert not at.exception

    rev_btn = next(b for b in at.button if "Need Revision" in b.label)
    rev_btn.click().run()
    assert not at.exception

    sets_after_study = db.list_flashcard_sets()
    assert sets_after_study[0]["known_count"] == 1
    assert sets_after_study[0]["revision_count"] == 1
    assert sets_after_study[0]["completion_percentage"] == 40.0

    shuffle_btn = next(b for b in at.button if "Shuffle Cards" in b.label)
    shuffle_btn.click().run()
    assert not at.exception
    assert at.session_state["fc_card_index"] == 0

    # Switch to Flashcard Library, rename, resume, and delete
    at.radio(key="fc_view").set_value("Flashcard Library").run()
    assert not at.exception

    sid = sets[0]["id"]
    rename_btn = next(b for b in at.button if b.key == f"fc_rename_btn_{sid}")
    rename_btn.click().run()
    assert not at.exception
    at.text_input(key=f"fc_new_title_{sid}").set_value("ML Basics v2")
    save_name_btn = next(b for b in at.button if "Save Name" in b.label)
    save_name_btn.click().run()
    assert not at.exception
    assert db.get_flashcard_set(sid).title == "ML Basics v2"  # type: ignore[union-attr]

    resume_btn = next(b for b in at.button if b.key == f"fc_resume_{sid}")
    resume_btn.click().run()
    assert not at.exception
    assert at.session_state["fc_view"] == "Study Studio"

    at.radio(key="fc_view").set_value("Flashcard Library").run()
    delete_btn = next(b for b in at.button if b.key == f"fc_delete_{sid}")
    delete_btn.click().run()
    assert not at.exception
    assert db.list_flashcard_sets() == []
