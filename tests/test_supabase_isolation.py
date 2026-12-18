"""Multi-user isolation, RLS schema, and private Storage tests for Supabase integration."""

import base64
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import uuid

from postgrest.exceptions import APIError as PostgrestAPIError
import pytest

from config import settings as settings_module
from database.db import DatabaseError, DatabaseManager
from database.migrate_sqlite_to_supabase import migrate_sqlite_to_supabase
from database.models import (
    DocumentChunkRecord,
    DocumentRecord,
    FlashcardRecord,
    FlashcardSetRecord,
    QuizQuestionRecord,
)
from database.supabase_db import SupabaseDatabaseManager, _redact_secrets
from services.auth_service import AuthError, AuthService, is_token_expired


class _InMemoryTableQuery:
    """Minimal RLS-simulating in-memory table query for offline multi-user isolation tests."""

    def __init__(self, store: dict[str, list[dict]], table_name: str, active_uid: str) -> None:
        self._store = store
        self._table_name = table_name
        self._active_uid = active_uid
        self._op = "select"
        self._payload = None
        self._filters: list[tuple[str, object]] = []
        self._limit: int | None = None
        self._orders: list[tuple[str, bool]] = []

    def select(self, *_args: object) -> "_InMemoryTableQuery":
        self._op = "select"
        return self

    def insert(self, payload: object) -> "_InMemoryTableQuery":
        self._op = "insert"
        self._payload = payload
        return self

    def update(self, payload: dict) -> "_InMemoryTableQuery":
        self._op = "update"
        self._payload = payload
        return self

    def delete(self) -> "_InMemoryTableQuery":
        self._op = "delete"
        return self

    def eq(self, col: str, val: object) -> "_InMemoryTableQuery":
        self._filters.append((col, val))
        return self

    def order(self, col: str, desc: bool = False) -> "_InMemoryTableQuery":
        self._orders.append((col, desc))
        return self

    def limit(self, count: int) -> "_InMemoryTableQuery":
        self._limit = count
        return self

    def _rls_visible(self, row: dict) -> bool:
        # Enforces RLS policy: auth.uid() = user_id
        return str(row.get("user_id")) == self._active_uid

    def execute(self) -> SimpleNamespace:
        rows = self._store.setdefault(self._table_name, [])

        if self._op == "insert":
            items = self._payload if isinstance(self._payload, list) else [self._payload]
            inserted = []
            for item in items:
                row = dict(item)
                # Enforce RLS WITH CHECK (auth.uid() = user_id)
                if str(row.get("user_id")) != self._active_uid:
                    raise PermissionError("RLS violation: user_id != auth.uid()")
                if self._table_name != "documents":
                    doc_id = row.get("document_id")
                    owns_parent = any(
                        d["id"] == doc_id and d["user_id"] == self._active_uid
                        for d in self._store.get("documents", [])
                    )
                    if not owns_parent:
                        raise PermissionError("RLS violation: user does not own parent document")
                if self._table_name == "flashcards":
                    set_id = row.get("set_id")
                    owns_set = any(
                        s["id"] == set_id and s["user_id"] == self._active_uid
                        for s in self._store.get("flashcard_sets", [])
                    )
                    if not owns_set:
                        raise PermissionError("RLS violation: user does not own parent flashcard_set")
                rows.append(row)
                inserted.append(row)
            return SimpleNamespace(data=inserted)

        if self._op == "update":
            updated = []
            for row in rows:
                if self._rls_visible(row) and all(row.get(c) == v for c, v in self._filters):
                    candidate = {**row, **dict(self._payload or {})}
                    if str(candidate.get("user_id")) != self._active_uid:
                        raise PermissionError("RLS violation: user_id != auth.uid()")
                    row.update(dict(self._payload or {}))
                    updated.append(dict(row))
            return SimpleNamespace(data=updated)

        if self._op == "delete":
            kept, deleted = [], []
            deleted_ids: set[str] = set()
            for row in rows:
                if self._rls_visible(row) and all(row.get(c) == v for c, v in self._filters):
                    deleted.append(row)
                    if "id" in row:
                        deleted_ids.add(str(row["id"]))
                else:
                    kept.append(row)
            self._store[self._table_name] = kept
            # Simulate ON DELETE CASCADE from flashcard_sets -> flashcards
            if self._table_name == "flashcard_sets" and deleted_ids:
                self._store["flashcards"] = [
                    fc
                    for fc in self._store.get("flashcards", [])
                    if str(fc.get("set_id")) not in deleted_ids
                ]
            return SimpleNamespace(data=deleted)

        matched = [
            dict(row)
            for row in rows
            if self._rls_visible(row) and all(row.get(c) == v for c, v in self._filters)
        ]
        for col, desc in reversed(self._orders):
            matched.sort(key=lambda r: r.get(col, ""), reverse=desc)
        if self._limit is not None:
            matched = matched[: self._limit]
        return SimpleNamespace(data=matched)


class _InMemoryBucket:
    """Minimal RLS-simulating private bucket enforcing <auth.uid()>/... prefix isolation."""

    def __init__(self, files: dict[str, bytes], active_uid: str) -> None:
        self._files = files
        self._active_uid = active_uid

    def _check_rls_path(self, path: str) -> None:
        if not path.startswith(f"{self._active_uid}/"):
            raise PermissionError("Storage RLS violation: cross-user object access denied")

    def upload(self, path: str, file: bytes, file_options: dict | None = None) -> dict:
        self._check_rls_path(path)
        self._files[path] = file
        return {"path": path}

    def download(self, path: str) -> bytes:
        self._check_rls_path(path)
        if path not in self._files:
            raise FileNotFoundError(path)
        return self._files[path]

    def remove(self, paths: list[str]) -> list[str]:
        removed = []
        for path in paths:
            self._check_rls_path(path)
            if path in self._files:
                del self._files[path]
                removed.append(path)
        return removed


class _FakeRLSSupabaseClient:
    """Simulates a Supabase client authenticated as a single user_id."""

    def __init__(self, db_store: dict[str, list[dict]], storage_files: dict[str, bytes], active_uid: str) -> None:
        self._db_store = db_store
        self._storage_files = storage_files
        self._active_uid = active_uid
        self.storage = SimpleNamespace(from_=lambda _bucket: _InMemoryBucket(storage_files, active_uid))

    def table(self, table_name: str) -> _InMemoryTableQuery:
        return _InMemoryTableQuery(self._db_store, table_name, self._active_uid)


def test_schema_sql_enforces_rls_on_all_tables_and_private_storage() -> None:
    """Verify database/schema.sql defines RLS and policies for all 7 tables and private storage."""
    schema_path = Path(__file__).resolve().parent.parent / "database" / "schema.sql"
    sql = schema_path.read_text(encoding="utf-8")

    for table in (
        "documents",
        "document_chunks",
        "chat_history",
        "quiz_questions",
        "assessment_results",
        "flashcard_sets",
        "flashcards",
    ):
        assert f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY;" in sql
        assert f"ALTER TABLE public.{table} FORCE ROW LEVEL SECURITY;" in sql
        assert f"REVOKE ALL ON public.{table} FROM anon;" in sql
        assert f"GRANT SELECT, INSERT, UPDATE, DELETE ON public.{table} TO authenticated;" in sql

    assert "GRANT USAGE ON SCHEMA public TO authenticated;" in sql
    assert "CONSTRAINT uq_documents_user_hash UNIQUE (user_id, file_hash)" in sql
    assert "VALUES ('documents-private', 'documents-private', false)" in sql
    assert "(storage.foldername(name))[1] = auth.uid()::text" in sql


def test_flashcards_migration_sql_enforces_rls_and_grants() -> None:
    """Verify standalone flashcards_migration.sql enforces strict RLS, grants, and policies."""
    mig_path = Path(__file__).resolve().parent.parent / "database" / "flashcards_migration.sql"
    sql = mig_path.read_text(encoding="utf-8")

    for table in ("flashcard_sets", "flashcards"):
        assert f"CREATE TABLE IF NOT EXISTS public.{table}" in sql
        assert f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY;" in sql
        assert f"ALTER TABLE public.{table} FORCE ROW LEVEL SECURITY;" in sql
        assert f"REVOKE ALL ON public.{table} FROM anon;" in sql
        assert f"GRANT SELECT, INSERT, UPDATE, DELETE ON public.{table} TO authenticated;" in sql

    for policy in (
        "flashcard_sets_select_own",
        "flashcard_sets_insert_own",
        "flashcard_sets_update_own",
        "flashcard_sets_delete_own",
        "flashcards_select_own",
        "flashcards_insert_own",
        "flashcards_update_own",
        "flashcards_delete_own",
    ):
        assert f"CREATE POLICY {policy} ON public." in sql


def test_user_a_flashcards_isolated_from_user_b() -> None:
    """Verify User B cannot view, rename, update, reset, delete, or inject into User A's flashcards."""
    shared_db: dict[str, list[dict]] = {}
    shared_storage: dict[str, bytes] = {}

    user_a_id = str(uuid.uuid4())
    user_b_id = str(uuid.uuid4())

    repo_a = SupabaseDatabaseManager(
        client=_FakeRLSSupabaseClient(shared_db, shared_storage, active_uid=user_a_id),
        user_id=user_a_id,
    )
    repo_b = SupabaseDatabaseManager(
        client=_FakeRLSSupabaseClient(shared_db, shared_storage, active_uid=user_b_id),
        user_id=user_b_id,
    )

    doc_a_id = str(uuid.uuid4())
    repo_a.save_document_with_chunks(
        DocumentRecord(
            id=doc_a_id,
            filename="notes_a.pdf",
            original_name="notes_a.pdf",
            file_hash="fc_hash_a",
            file_size_bytes=128,
            page_count=3,
            chunk_count=1,
            storage_path=f"{user_a_id}/notes_a.pdf",
            user_id=user_a_id,
        ),
        [
            DocumentChunkRecord(
                id=str(uuid.uuid4()),
                document_id=doc_a_id,
                chunk_index=0,
                page_number=1,
                content="User A private study notes.",
                char_count=27,
                user_id=user_a_id,
            )
        ],
    )

    set_a_id = str(uuid.uuid4())
    card_a_id = str(uuid.uuid4())
    repo_a.save_flashcard_set(
        FlashcardSetRecord(
            id=set_a_id,
            document_id=doc_a_id,
            title="User A Private Deck",
            difficulty="Medium",
            card_count=1,
            user_id=user_a_id,
        ),
        [
            FlashcardRecord(
                id=card_a_id,
                set_id=set_a_id,
                document_id=doc_a_id,
                card_index=0,
                question="What is in User A notes?",
                answer="Private study notes.",
                source_page=1,
                user_id=user_a_id,
            )
        ],
    )

    # User A can read and study their deck
    assert len(repo_a.list_flashcard_sets()) == 1
    assert repo_a.get_flashcard_set(set_a_id) is not None
    assert len(repo_a.get_flashcards_for_set(set_a_id)) == 1

    # User B has zero visibility and cannot mutate User A's deck or cards
    assert repo_b.list_flashcard_sets() == []
    assert repo_b.get_flashcard_set(set_a_id) is None
    assert repo_b.get_flashcards_for_set(set_a_id) == []
    assert repo_b.rename_flashcard_set(set_a_id, "Hijacked Title") is False
    assert repo_b.update_flashcard_status(card_a_id, "known") is False
    assert repo_b.reset_flashcard_set_progress(set_a_id) is False
    assert repo_b.delete_flashcard_set(set_a_id) is False

    # User B cannot insert a flashcard set linked to User A's document_id
    with pytest.raises(DatabaseError):
        repo_b.save_flashcard_set(
            FlashcardSetRecord(
                id=str(uuid.uuid4()),
                document_id=doc_a_id,
                title="Cross-tenant Deck",
                difficulty="Easy",
                card_count=1,
                user_id=user_b_id,
            ),
            [
                FlashcardRecord(
                    id=str(uuid.uuid4()),
                    set_id="any",
                    document_id=doc_a_id,
                    card_index=0,
                    question="Q?",
                    answer="A.",
                    user_id=user_b_id,
                )
            ],
        )

    # Verify User A's deck remains intact and untouched
    a_set = repo_a.get_flashcard_set(set_a_id)
    assert a_set is not None
    assert a_set.title == "User A Private Deck"
    assert repo_a.get_flashcards_for_set(set_a_id)[0].status == "unreviewed"


def test_user_a_cannot_access_user_b_data_or_private_pdf() -> None:
    """Verify strict multi-user isolation across documents, chunks, chat, quizzes, results, and storage."""
    shared_db: dict[str, list[dict]] = {}
    shared_storage: dict[str, bytes] = {}

    user_a_id = str(uuid.uuid4())
    user_b_id = str(uuid.uuid4())

    client_a = _FakeRLSSupabaseClient(shared_db, shared_storage, active_uid=user_a_id)
    client_b = _FakeRLSSupabaseClient(shared_db, shared_storage, active_uid=user_b_id)

    repo_a = SupabaseDatabaseManager(client=client_a, user_id=user_a_id, bucket_name="documents-private")
    repo_b = SupabaseDatabaseManager(client=client_b, user_id=user_b_id, bucket_name="documents-private")

    # User A uploads a private PDF and saves chunks, chat, quiz, and result
    doc_a_id = str(uuid.uuid4())
    storage_path_a = repo_a.build_storage_path(doc_a_id, "secret_a.pdf")
    repo_a.upload_pdf_to_storage(storage_path_a, b"%PDF-1.4 User A Secret PDF")

    doc_a = DocumentRecord(
        id=doc_a_id,
        filename="secret_a.pdf",
        original_name="secret_a.pdf",
        file_hash="hash_a",
        file_size_bytes=26,
        page_count=1,
        chunk_count=1,
        storage_path=storage_path_a,
        user_id=user_a_id,
    )
    chunk_a = DocumentChunkRecord(
        id=str(uuid.uuid4()),
        document_id=doc_a_id,
        chunk_index=0,
        page_number=1,
        content="Confidential User A content.",
        char_count=28,
        user_id=user_a_id,
    )
    repo_a.save_document_with_chunks(doc_a, [chunk_a])
    repo_a.add_chat_message(doc_a_id, "sess-a", "user", "What is in User A PDF?")

    quiz_a_id = str(uuid.uuid4())
    repo_a.save_quiz_questions(
        [
            QuizQuestionRecord(
                id=str(uuid.uuid4()),
                quiz_id=quiz_a_id,
                document_id=doc_a_id,
                difficulty="Easy",
                question_text="User A quiz question?",
                options=["A", "B", "C", "D"],
                correct_answer="A",
                explanation="Because A.",
                source_page=1,
                user_id=user_a_id,
            )
        ]
    )

    # User B must see ZERO documents, chunks, chats, quizzes, or results from User A
    assert len(repo_a.list_documents()) == 1
    assert repo_b.list_documents() == []
    assert repo_b.get_document_by_id(doc_a_id) is None
    assert repo_b.get_chunks_for_document(doc_a_id) == []
    assert repo_b.get_chat_history(doc_a_id) == []
    assert repo_b.get_quiz_questions(quiz_a_id) == []
    assert repo_b.list_assessment_results() == []

    # User B cannot download or delete User A's private PDF
    with pytest.raises(DatabaseError):
        repo_b.download_pdf_from_storage(storage_path_a)
    assert repo_b.delete_document(doc_a_id) is False
    assert storage_path_a in shared_storage

    # User B cannot inject chat messages into User A's document_id
    with pytest.raises(DatabaseError):
        repo_b.add_chat_message(doc_a_id, "sess-b", "user", "Cross-tenant injection")


def test_non_destructive_sqlite_to_supabase_migration(tmp_path: Path) -> None:
    """Verify existing SQLite data copies to Supabase without deleting SQLite or local PDFs."""
    local_pdf = tmp_path / "legacy.pdf"
    local_pdf.write_bytes(b"%PDF-1.4 Legacy Content")

    sqlite_db_path = tmp_path / "local.db"
    sqlite_db = DatabaseManager(db_path=sqlite_db_path)

    doc_id = "legacy-doc-1"
    sqlite_db.save_document_with_chunks(
        DocumentRecord(
            id=doc_id,
            filename="legacy.pdf",
            original_name="legacy.pdf",
            file_hash="legacyhash123",
            file_size_bytes=23,
            page_count=1,
            chunk_count=1,
            upload_path=str(local_pdf),
        ),
        [
            DocumentChunkRecord(
                id="legacy-chunk-1",
                document_id=doc_id,
                chunk_index=0,
                page_number=1,
                content="Legacy chunk content.",
                char_count=21,
            )
        ],
    )
    sqlite_db.add_chat_message(doc_id, "s1", "user", "Legacy question")

    shared_db: dict[str, list[dict]] = {}
    shared_storage: dict[str, bytes] = {}
    user_id = str(uuid.uuid4())
    supa_client = _FakeRLSSupabaseClient(shared_db, shared_storage, active_uid=user_id)
    supa_repo = SupabaseDatabaseManager(client=supa_client, user_id=user_id, bucket_name="documents-private")

    summary = migrate_sqlite_to_supabase(sqlite_db, supa_repo, upload_pdfs=True)
    assert summary["documents_migrated"] == 1
    assert summary["chunks_migrated"] == 1
    assert summary["chats_migrated"] == 1
    assert len(supa_repo.list_documents()) == 1
    assert len(shared_storage) == 1

    # Local SQLite database and local PDF file must remain intact
    assert sqlite_db_path.exists()
    assert local_pdf.exists()
    assert len(sqlite_db.list_documents()) == 1


def test_auth_service_validation_and_supabase_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify auth input checks, JWT expiry check, secret redaction, and settings loading."""
    auth = AuthService("https://example.supabase.co", "sb_publishable_test")
    with pytest.raises(AuthError, match="valid email"):
        auth.sign_in("not-an-email", "secret123")
    with pytest.raises(AuthError, match="at least 6 characters"):
        auth.sign_up("user@example.com", "123")
    with pytest.raises(AuthError, match="valid email"):
        auth.resend_confirmation_email("bad-email")

    # Verify local JWT expiry helper without network call
    def _make_jwt(exp: int) -> str:
        header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
        body = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).decode().rstrip("=")
        return f"{header}.{body}.sig"

    assert is_token_expired(_make_jwt(int(time.time()) + 3600)) is False
    assert is_token_expired(_make_jwt(int(time.time()) - 10)) is True
    assert is_token_expired("not.a.jwt") is True

    # Verify log redaction masks tokens and keys
    redacted = _redact_secrets("Authorization: Bearer abc.def.ghi sb_publishable_12345 AIzaSyDummyKey123")
    assert "abc.def.ghi" not in redacted
    assert "sb_publishable_12345" not in redacted
    assert "AIzaSyDummyKey123" not in redacted

    monkeypatch.setattr(settings_module, "BASE_DIR", tmp_path)
    monkeypatch.setenv("SUPABASE_URL", "https://abc.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "sb_publishable_abc")
    loaded = settings_module.get_settings()
    assert loaded.has_supabase_config is True
    assert loaded.supabase_bucket == "documents-private"


def test_quiz_questions_deterministic_ordering() -> None:
    """Verify quiz questions sharing the same created_at timestamp return deterministically by id."""
    shared_db: dict[str, list[dict]] = {}
    shared_storage: dict[str, bytes] = {}
    uid = str(uuid.uuid4())
    client = _FakeRLSSupabaseClient(shared_db, shared_storage, active_uid=uid)
    repo = SupabaseDatabaseManager(client=client, user_id=uid)

    doc_id = str(uuid.uuid4())
    repo.save_document_with_chunks(
        DocumentRecord(
            id=doc_id,
            filename="q.pdf",
            original_name="q.pdf",
            file_hash="hash-q",
            file_size_bytes=10,
            page_count=1,
            chunk_count=0,
            storage_path=f"{uid}/q.pdf",
            user_id=uid,
        ),
        [],
    )

    quiz_id = str(uuid.uuid4())
    same_ts = "2026-12-17T10:00:00+00:00"
    repo.save_quiz_questions(
        [
            QuizQuestionRecord(
                id="00000000-0000-0000-0000-000000000002",
                quiz_id=quiz_id,
                document_id=doc_id,
                difficulty="Easy",
                question_text="Second by ID",
                options=["A", "B", "C", "D"],
                correct_answer="A",
                explanation="A",
                created_at=same_ts,
                user_id=uid,
            ),
            QuizQuestionRecord(
                id="00000000-0000-0000-0000-000000000001",
                quiz_id=quiz_id,
                document_id=doc_id,
                difficulty="Easy",
                question_text="First by ID",
                options=["A", "B", "C", "D"],
                correct_answer="A",
                explanation="A",
                created_at=same_ts,
                user_id=uid,
            ),
        ]
    )

    fetched = repo.get_quiz_questions(quiz_id)
    assert [q.id for q in fetched] == [
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000002",
    ]


def _assert_anon_cannot_read_document(anon_client: object, doc_id: str) -> None:
    """Verify anonymous SELECT is blocked with 42501 permission denied or returns zero rows."""
    try:
        resp = anon_client.table("documents").select("id").eq("id", doc_id).execute()
    except PostgrestAPIError as exc:
        if str(getattr(exc, "code", "")) == "42501":
            return
        raise
    assert (resp.data or []) == []


def test_anon_isolation_check_accepts_42501_and_empty_rows() -> None:
    """Verify anonymous check treats 42501 permission denied and empty results as secure."""
    class _Deny42501:
        def table(self, _name: str) -> "_Deny42501":
            return self
        def select(self, *_cols: str) -> "_Deny42501":
            return self
        def eq(self, *_args: object) -> "_Deny42501":
            return self
        def execute(self) -> object:
            raise PostgrestAPIError({"code": "42501", "message": "permission denied for table documents"})

    class _EmptyData:
        def table(self, _name: str) -> "_EmptyData":
            return self
        def select(self, *_cols: str) -> "_EmptyData":
            return self
        def eq(self, *_args: object) -> "_EmptyData":
            return self
        def execute(self) -> SimpleNamespace:
            return SimpleNamespace(data=[])

    class _LeakedData(_EmptyData):
        def execute(self) -> SimpleNamespace:
            return SimpleNamespace(data=[{"id": "leaked-doc"}])

    _assert_anon_cannot_read_document(_Deny42501(), "doc-1")
    _assert_anon_cannot_read_document(_EmptyData(), "doc-1")
    with pytest.raises(AssertionError):
        _assert_anon_cannot_read_document(_LeakedData(), "doc-1")


def test_signup_error_mapping_and_redirect_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AuthService maps Supabase signup errors clearly and passes email_redirect_to."""
    captured_payloads: list[dict] = []

    class _FakeAuthClient:
        def __init__(self, behavior: object) -> None:
            self._behavior = behavior

        def sign_up(self, payload: dict) -> object:
            captured_payloads.append(payload)
            if isinstance(self._behavior, Exception):
                raise self._behavior
            return self._behavior

    auth = AuthService(
        "https://example.supabase.co",
        "sb_publishable_test",
        redirect_url="https://documind-aipowered.streamlit.app/",
    )

    # 1. Duplicate email obfuscated by Supabase (empty identities)
    monkeypatch.setattr(
        auth,
        "create_anon_client",
        lambda: SimpleNamespace(
            auth=_FakeAuthClient(SimpleNamespace(user=SimpleNamespace(id="u1", identities=[]), session=None))
        ),
    )
    with pytest.raises(AuthError, match="already exist"):
        auth.sign_up("dup@example.com", "Password123!")
    assert captured_payloads[-1]["options"] == {"email_redirect_to": "https://documind-aipowered.streamlit.app/"}

    # 2. Email send rate limit (429 over_email_send_rate_limit)
    class _RateLimitErr(Exception):
        code = "over_email_send_rate_limit"
        status = 429
        message = "email rate limit exceeded"

    monkeypatch.setattr(
        auth,
        "create_anon_client",
        lambda: SimpleNamespace(auth=_FakeAuthClient(_RateLimitErr("email rate limit exceeded"))),
    )
    with pytest.raises(AuthError, match="Custom SMTP"):
        auth.sign_up("new@example.com", "Password123!")

    # 3. Successful pending-confirmation signup
    monkeypatch.setattr(
        auth,
        "create_anon_client",
        lambda: SimpleNamespace(
            auth=_FakeAuthClient(
                SimpleNamespace(
                    user=SimpleNamespace(id="u2", identities=[{"id": "i1"}]),
                    session=None,
                )
            )
        ),
    )
    sess, msg = auth.sign_up("fresh@example.com", "Password123!")
    assert sess is None
    assert "verification link" in msg


def test_toolbar_seo_and_no_service_role_in_repo() -> None:
    """Verify Streamlit toolbarMode, static SEO files, and absence of service_role secrets."""
    root = Path(__file__).resolve().parent.parent
    config_toml = (root / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'toolbarMode = "minimal"' in config_toml
    assert "enableStaticServing = true" in config_toml
    assert (root / "static" / "robots.txt").exists()
    assert (root / "static" / "sitemap.xml").exists()

    for py_file in root.rglob("*.py"):
        if ".venv" in py_file.parts or "tests" in py_file.parts:
            continue
        text = py_file.read_text(encoding="utf-8")
        assert "sb_secret_" not in text
        assert "service_role" not in text


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_SUPABASE_TESTS") != "1",
    reason="Set RUN_LIVE_SUPABASE_TESTS=1 with SUPABASE_URL, SUPABASE_KEY, and test users to run live RLS verification.",
)
def test_live_supabase_rls_and_private_storage_isolation() -> None:
    """
    Live end-to-end RLS & private storage isolation test against real Supabase.
    Requires SUPABASE_URL, SUPABASE_KEY, TEST_USER_A_EMAIL/PASSWORD, TEST_USER_B_EMAIL/PASSWORD.
    """
    settings = settings_module.get_settings()
    assert settings.has_supabase_config, "SUPABASE_URL and SUPABASE_KEY must be configured."

    email_a = os.environ["TEST_USER_A_EMAIL"]
    pw_a = os.environ["TEST_USER_A_PASSWORD"]
    email_b = os.environ["TEST_USER_B_EMAIL"]
    pw_b = os.environ["TEST_USER_B_PASSWORD"]

    auth = AuthService(settings.supabase_url, settings.supabase_key)
    sess_a = auth.sign_in(email_a, pw_a)
    sess_b = auth.sign_in(email_b, pw_b)

    client_a = auth.create_authenticated_client(sess_a.access_token, sess_a.refresh_token)
    client_b = auth.create_authenticated_client(sess_b.access_token, sess_b.refresh_token)
    anon_client = auth.create_anon_client()

    repo_a = SupabaseDatabaseManager(client_a, sess_a.user_id, settings.supabase_bucket)
    repo_b = SupabaseDatabaseManager(client_b, sess_b.user_id, settings.supabase_bucket)

    doc_id = str(uuid.uuid4())
    storage_path = repo_a.build_storage_path(doc_id, "rls_probe.pdf")
    pdf_bytes = b"%PDF-1.4\n% Live RLS isolation test\n"

    try:
        repo_a.upload_pdf_to_storage(storage_path, pdf_bytes)
        repo_a.save_document_with_chunks(
            DocumentRecord(
                id=doc_id,
                filename="rls_probe.pdf",
                original_name="rls_probe.pdf",
                file_hash=f"rls-probe-{doc_id}",
                file_size_bytes=len(pdf_bytes),
                page_count=1,
                chunk_count=1,
                storage_path=storage_path,
                user_id=sess_a.user_id,
            ),
            [
                DocumentChunkRecord(
                    id=str(uuid.uuid4()),
                    document_id=doc_id,
                    chunk_index=0,
                    page_number=1,
                    content="User A private RLS probe chunk.",
                    char_count=31,
                    user_id=sess_a.user_id,
                )
            ],
        )

        # User B & Anonymous must not see User A's row or download User A's private PDF
        assert repo_b.get_document_by_id(doc_id) is None
        assert repo_b.get_chunks_for_document(doc_id) == []
        _assert_anon_cannot_read_document(anon_client, doc_id)
        with pytest.raises(DatabaseError):
            repo_b.download_pdf_from_storage(storage_path)
    finally:
        deleted = repo_a.delete_document(doc_id)
        if not deleted:
            repo_a.delete_pdf_from_storage(storage_path)
