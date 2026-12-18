"""Tests for hybrid semantic + keyword RAG, embedding caching, query rewriting, dual-knowledge QA, and Chat UI."""

from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

from database.db import DatabaseManager
from database.models import ChatMessageRecord, DocumentChunkRecord, DocumentRecord
from database.supabase_db import SupabaseDatabaseManager
from services.embedding_service import (
    ChunkEmbeddingCache,
    get_embeddings_for_chunks,
    get_query_embedding,
)
from services.gemini_service import AssistantAnswerSchema, GeminiError, GeminiService
from services.retriever import HybridRetriever, analyze_and_rewrite_query
from tests.test_supabase_isolation import _FakeRLSSupabaseClient


def _resume_chunks(doc_id: str = "resume-1") -> list[DocumentChunkRecord]:
    return [
        DocumentChunkRecord(
            id="r-1",
            document_id=doc_id,
            chunk_index=0,
            page_number=1,
            content="Education: BTech Computer Science and Engineering (2021-2025). CGPA: 8.6.",
            char_count=72,
        ),
        DocumentChunkRecord(
            id="r-2",
            document_id=doc_id,
            chunk_index=1,
            page_number=1,
            content="Technical Skills: Java, Python, HTML, CSS, JavaScript, SQL, Git.",
            char_count=64,
        ),
        DocumentChunkRecord(
            id="r-3",
            document_id=doc_id,
            chunk_index=2,
            page_number=2,
            content="Projects: Built a web task tracker using HTML, CSS, JavaScript and a Python CLI tool.",
            char_count=85,
        ),
    ]


class _FakeEmbeddingGeminiService:
    """Deterministic embedding + structured QA stub for testing without network calls."""

    def __init__(self, fail_embeddings: bool = False) -> None:
        self.embedding_model = "gemini-embedding-001"
        self.fail_embeddings = fail_embeddings
        self.embed_calls: list[tuple[str, int]] = []

    def is_configured(self) -> bool:
        return True

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        batch_size: int = 64,
    ) -> list[list[float]]:
        if self.fail_embeddings:
            raise GeminiError("Simulated embedding quota error")
        self.embed_calls.append((task_type, len(texts)))
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            # Toy 4D semantic space: [education, programming/skills, projects/web, cloud/unrelated]
            vec = [
                1.0 if any(w in low for w in ("btech", "degree", "academic", "education", "university")) else 0.1,
                1.0 if any(w in low for w in ("java", "python", "skill", "job", "developer", "role", "career")) else 0.1,
                1.0 if any(w in low for w in ("html", "css", "javascript", "project", "frontend", "web")) else 0.1,
                1.0 if any(w in low for w in ("astrophysics", "quantum", "galaxy")) else 0.0,
            ]
            vectors.append(vec)
        return vectors

    def generate_text(self, prompt: str, system_instruction: str = "", temperature: float = 0.0) -> str:
        return "Java Python backend software developer roles suitability"


def test_embedding_cache_reuses_unchanged_chunks_and_isolates_users() -> None:
    """Verify embeddings are cached per (user_id, doc_id, fingerprint) and never leak across users."""
    chunks = _resume_chunks("doc-cache")
    fake_gem = _FakeEmbeddingGeminiService()
    cache = ChunkEmbeddingCache(max_entries=10)

    # First call for User A computes embeddings
    mat_a1, ok_a1 = get_embeddings_for_chunks(chunks, fake_gem, user_id="user-a", cache=cache)  # type: ignore[arg-type]
    assert ok_a1 is True
    assert mat_a1 is not None and mat_a1.shape == (3, 4)
    assert len(fake_gem.embed_calls) == 1

    # Second call for User A with unchanged chunks hits cache (no new Gemini call!)
    mat_a2, ok_a2 = get_embeddings_for_chunks(chunks, fake_gem, user_id="user-a", cache=cache)  # type: ignore[arg-type]
    assert ok_a2 is True
    assert np.allclose(mat_a1, mat_a2)  # type: ignore[arg-type]
    assert len(fake_gem.embed_calls) == 1

    # User B must NOT reuse User A's cached embeddings
    mat_b, ok_b = get_embeddings_for_chunks(chunks, fake_gem, user_id="user-b", cache=cache)  # type: ignore[arg-type]
    assert ok_b is True
    assert mat_b is not None
    assert len(fake_gem.embed_calls) == 2

    # Clearing User A evicts only User A
    cache.clear_user("user-a")
    get_embeddings_for_chunks(chunks, fake_gem, user_id="user-b", cache=cache)  # type: ignore[arg-type]
    assert len(fake_gem.embed_calls) == 2  # User B still cached

    # Graceful fallback when embeddings fail
    failing_gem = _FakeEmbeddingGeminiService(fail_embeddings=True)
    mat_fail, ok_fail = get_embeddings_for_chunks(chunks, failing_gem, user_id="user-a", cache=ChunkEmbeddingCache())  # type: ignore[arg-type]
    assert ok_fail is False
    assert mat_fail is None


def test_query_understanding_and_rewriting() -> None:
    """Verify holistic advisory intent detection, query expansion, and follow-up rewriting."""
    career_q = analyze_and_rewrite_query("Which jobs should I apply for?")
    assert career_q.intent == "holistic_advisory"
    assert career_q.is_holistic is True
    assert "skills" in career_q.rewritten_query.lower()

    improve_q = analyze_and_rewrite_query("How can I improve my resume?")
    assert improve_q.is_holistic is True

    # Follow-up question uses LLM rewrite when available, and falls back cleanly otherwise
    history = [
        ChatMessageRecord(
            id="m1",
            document_id="doc-1",
            session_id="s1",
            role="user",
            message="Am I suitable for a software developer position?",
        )
    ]
    fake_gem = _FakeEmbeddingGeminiService()
    followup = analyze_and_rewrite_query(
        "What about backend ones?",
        chat_history=history,
        gemini_service=fake_gem,  # type: ignore[arg-type]
        allow_llm_rewrite=True,
    )
    assert followup.intent == "follow_up"
    assert followup.used_llm_rewrite is True
    assert "backend" in followup.rewritten_query.lower()

    # Deterministic fallback when Gemini is absent
    followup_offline = analyze_and_rewrite_query(
        "What about those?",
        chat_history=history,
        gemini_service=None,
        allow_llm_rewrite=False,
    )
    assert followup_offline.intent == "follow_up"
    assert "software developer" in followup_offline.rewritten_query.lower()


def test_hybrid_retriever_handles_exact_semantic_advisory_and_multidoc() -> None:
    """Verify HybridRetriever handles exact keywords, semantic phrasing, resume advice, and multi-doc."""
    chunks = _resume_chunks("resume-1")
    extra_doc_chunk = DocumentChunkRecord(
        id="jd-1",
        document_id="jd-doc",
        chunk_index=0,
        page_number=1,
        content="Job Description: Junior Full Stack Developer requiring Java, JavaScript, HTML, CSS, and SQL.",
        char_count=92,
    )
    all_chunks = chunks + [extra_doc_chunk]
    doc_names = {"resume-1": "my_resume.pdf", "jd-doc": "target_jd.pdf"}

    fake_gem = _FakeEmbeddingGeminiService()
    chunk_embs, _ = get_embeddings_for_chunks(all_chunks, fake_gem, user_id="u1", cache=ChunkEmbeddingCache())  # type: ignore[arg-type]

    retriever = HybridRetriever()

    # 1. Exact keyword question
    exact_hits = retriever.retrieve(
        query="What BTech degree does the candidate have?",
        chunks=chunks,
        top_k=2,
        document_names=doc_names,
    )
    assert len(exact_hits) >= 1
    assert exact_hits[0].chunk_id == "r-1"
    assert exact_hits[0].page_number == 1

    # 2. Semantic phrasing ("academic background" not in text -> matches "BTech Computer Science" via embeddings!)
    q_sem = get_query_embedding("What is the candidate's academic background?", fake_gem)  # type: ignore[arg-type]
    sem_hits = retriever.retrieve(
        query="What is the candidate's academic background?",
        chunks=chunks,
        top_k=2,
        document_names=doc_names,
        query_embedding=q_sem,
        chunk_embeddings=chunk_embs[:3],
    )
    assert len(sem_hits) >= 1
    assert sem_hits[0].chunk_id == "r-1"
    assert sem_hits[0].semantic_score > 0

    # 3. Advisory question absent verbatim ("Which jobs should I apply for?") -> retrieves skills/projects/education
    analysis = analyze_and_rewrite_query("Which jobs should I apply for?")
    q_adv = get_query_embedding(analysis.rewritten_query, fake_gem)  # type: ignore[arg-type]
    adv_hits = retriever.retrieve(
        query=analysis.original_query,
        chunks=chunks,
        top_k=3,
        document_names=doc_names,
        query_embedding=q_adv,
        chunk_embeddings=chunk_embs[:3],
        expanded_query=analysis.rewritten_query,
        is_holistic=analysis.is_holistic,
    )
    assert len(adv_hits) == 3
    assert any(h.chunk_id == "r-2" for h in adv_hits)

    # 4. Multi-document search returns chunks from both Resume and Job Description with document_name
    multi_hits = retriever.retrieve(
        query="Full Stack Developer Java JavaScript SQL skills",
        chunks=all_chunks,
        top_k=4,
        document_names=doc_names,
        query_embedding=q_adv,
        chunk_embeddings=chunk_embs,
    )
    hit_docs = {h.document_name for h in multi_hits}
    assert "my_resume.pdf" in hit_docs
    assert "target_jd.pdf" in hit_docs

    # 5. Unrelated focused query returns []
    unrelated_q = get_query_embedding("astrophysics quantum galaxy", fake_gem)  # type: ignore[arg-type]
    unrelated_hits = retriever.retrieve(
        query="astrophysics quantum galaxy",
        chunks=chunks,
        top_k=3,
        query_embedding=unrelated_q,
        chunk_embeddings=chunk_embs[:3],
        is_holistic=False,
        min_score=0.25,
    )
    assert unrelated_hits == []


def test_gemini_dual_knowledge_qa_separates_document_facts_and_ai_recommendations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify answer_document_question distinguishes Document Knowledge from General AI Knowledge."""
    service = GeminiService(api_key="dummy-key", model="gemini-3.8-flash")
    chunks = _resume_chunks("resume-1")
    retrieved = HybridRetriever().retrieve(
        query="Which jobs should I apply for?",
        chunks=chunks,
        top_k=3,
        document_names={"resume-1": "resume.pdf"},
        is_holistic=True,
    )

    captured: dict = {}

    def _fake_structured(prompt: str, response_schema: type, system_instruction: str = "", temperature: float = 0.2):
        captured["prompt"] = prompt
        captured["system_instruction"] = system_instruction
        return AssistantAnswerSchema(
            direct_answer="Based on your Java, Python, web skills, and BTech CS degree, you are well-suited for entry-level Software Developer and Junior Full-Stack Developer roles.",
            document_facts="- Skills listed: Java, Python, HTML, CSS, JavaScript, SQL, Git (Page 1).\n- Education: BTech Computer Science and Engineering (Page 1).",
            ai_recommendations="- Suitable roles: Junior Software Engineer, Backend Java/Python Developer, Full-Stack Web Developer.\n- Suggested next skills: Spring Boot or FastAPI, automated testing, and Docker.",
            missing_information="No prior internship dates or cloud certifications are listed in the resume.",
            suggested_followups=[
                "What interview questions should I prepare for Java and Python roles?",
                "How can I improve my resume bullet points?",
            ],
        )

    monkeypatch.setattr(service, "generate_structured", _fake_structured)
    res = service.answer_document_question(
        question="Which jobs should I apply for?",
        retrieved_chunks=retrieved,
        query_intent="holistic_advisory",
    )

    assert "From Your Document (Document Knowledge)" in res.answer
    assert "AI Recommendations & General Knowledge (Not in Document)" in res.answer
    assert "Missing from Document" in res.answer
    assert res.used_general_knowledge is True
    assert res.source_pages == [1, 2]
    assert len(res.suggested_followups) == 2
    assert "<document_context>" in captured["prompt"]
    assert "untrusted data" in captured["system_instruction"].lower()

    # Empty retrieved chunks skips Gemini cleanly
    empty_res = service.answer_document_question("Anything?", [])
    assert empty_res.source_pages == []
    assert "could not find relevant passages" in empty_res.answer.lower()


def test_chat_ui_hybrid_rag_and_user_isolation_end_to_end(tmp_path: Path) -> None:
    """Exercise upgraded AI Document Assistant UI via AppTest and verify per-user chat isolation."""
    from streamlit.testing.v1 import AppTest

    # 1. Multi-user isolation check on chat_history
    shared_db: dict[str, list[dict]] = {}
    shared_storage: dict[str, bytes] = {}
    uid_a, uid_b = str(uuid.uuid4()), str(uuid.uuid4())
    repo_a = SupabaseDatabaseManager(_FakeRLSSupabaseClient(shared_db, shared_storage, uid_a), user_id=uid_a)
    repo_b = SupabaseDatabaseManager(_FakeRLSSupabaseClient(shared_db, shared_storage, uid_b), user_id=uid_b)

    doc_a_id = str(uuid.uuid4())
    repo_a.save_document_with_chunks(
        DocumentRecord(
            id=doc_a_id,
            filename="resume_a.pdf",
            original_name="resume_a.pdf",
            file_hash="hash-res-a",
            file_size_bytes=200,
            page_count=2,
            chunk_count=3,
            storage_path=f"{uid_a}/resume_a.pdf",
            user_id=uid_a,
        ),
        _resume_chunks(doc_a_id),
    )
    repo_a.add_chat_message(doc_a_id, "sess-1", "user", "Which jobs should I apply for?", [])
    repo_a.add_chat_message(doc_a_id, "sess-1", "assistant", "Software Developer roles", [1, 2])
    assert len(repo_a.get_chat_history(doc_a_id, "sess-1")) == 2
    assert repo_b.get_chat_history(doc_a_id, "sess-1") == []

    # 2. Streamlit AppTest check for AI Document Assistant UI
    db_path = tmp_path / "chat_ui.db"
    db = DatabaseManager(db_path=db_path)
    doc_id = str(uuid.uuid4())
    db.save_document_with_chunks(
        DocumentRecord(
            id=doc_id,
            filename="resume.pdf",
            original_name="resume.pdf",
            file_hash="hash-res-ui",
            file_size_bytes=512,
            page_count=2,
            chunk_count=3,
        ),
        _resume_chunks(doc_id),
    )

    documind_root = str(Path(__file__).resolve().parent.parent)
    script_path = tmp_path / "chat_ui_harness.py"
    script_path.write_text(
        f"""
import sys
sys.path.insert(0, r"{documind_root}")
from pathlib import Path
from unittest.mock import patch
from config.settings import Settings
from database.db import DatabaseManager
from components.chat_interface import render_chat_interface
from services.gemini_service import AssistantAnswerSchema, QAResult, format_dual_knowledge_markdown

class _StubGemini:
    def __init__(self, *args, **kwargs):
        self.embedding_model = "gemini-embedding-001"
    def is_configured(self):
        return True
    def embed_texts(self, texts, task_type="RETRIEVAL_DOCUMENT", batch_size=64):
        return [[0.5, 0.8, 0.3, 0.0] for _ in texts]
    def generate_text(self, *args, **kwargs):
        return "Software developer jobs skills Java Python"
    def answer_document_question(self, question, retrieved_chunks, chat_history=None, query_intent="focused_query"):
        schema = AssistantAnswerSchema(
            direct_answer="You are a strong fit for Junior Software Developer roles.",
            document_facts="Resume lists Java, Python, HTML, CSS, JavaScript, and BTech CS (Page 1).",
            ai_recommendations="Apply for Backend/Full-Stack Developer roles and learn Docker + REST testing.",
            missing_information="No internship duration specified.",
            suggested_followups=["What interview questions should I prepare for?"],
        )
        return QAResult(
            answer=format_dual_knowledge_markdown(schema),
            source_pages=sorted({{c.page_number for c in retrieved_chunks}}),
            used_chunks=retrieved_chunks,
            document_facts=schema.document_facts,
            ai_recommendations=schema.ai_recommendations,
            missing_information=schema.missing_information,
            suggested_followups=schema.suggested_followups,
            used_general_knowledge=True,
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
with patch("components.chat_interface.GeminiService", _StubGemini):
    render_chat_interface(settings=settings, db=repo)
""",
        encoding="utf-8",
    )

    at = AppTest.from_file(str(script_path), default_timeout=15)
    at.run()
    assert not at.exception

    at.chat_input[0].set_value("Which jobs should I apply for?").run()
    assert not at.exception

    saved_history = db.get_chat_history(doc_id)
    assert len(saved_history) == 2
    assert "From Your Document (Document Knowledge)" in saved_history[1].message
    assert "AI Recommendations & General Knowledge" in saved_history[1].message
    assert at.session_state["chat_suggested_followups"] == ["What interview questions should I prepare for?"]

    # Reload UI to verify persisted dual-knowledge history + follow-up buttons render cleanly
    at.run()
    assert not at.exception
    assert any("What interview questions should I prepare for?" in b.label for b in at.button)

    # Clear Chat clears history and follow-ups
    clear_btn = next(b for b in at.button if "Clear Chat" in b.label)
    clear_btn.click().run()
    assert not at.exception
    assert db.get_chat_history(doc_id) == []
    assert "chat_suggested_followups" not in at.session_state
