"""Conversational AI Document Assistant UI component with hybrid RAG and dual-knowledge display."""

import html
import logging
import re
import time
from typing import Any
import uuid

import streamlit as st

from config.settings import Settings
from database.db import DatabaseError
from database.models import DocumentChunkRecord
from database.supabase_db import SupabaseDatabaseManager
from services.embedding_service import (
    get_embeddings_for_chunks,
    get_process_embedding_cache,
    get_query_embedding,
)
from services.gemini_service import GeminiError, GeminiService
from services.retriever import HybridRetriever, analyze_and_rewrite_query
from utils.validators import ValidationError, validate_user_question

logger = logging.getLogger("documind.chat")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

SAMPLE_QUESTIONS: list[str] = [
    "What is this document about?",
    "Explain the main concepts.",
    "What roles or next steps fit this?",
    "What skills or details are missing?",
]

_DOC_HEADING = "### 📄 From Your Document (Document Knowledge)"
_AI_HEADING = "### 💡 AI Recommendations & General Knowledge (Not in Document)"
_MISSING_HEADING = "### ℹ️ Missing from Document"


def _parse_persisted_sections(message_text: str) -> dict[str, str]:
    """Parse structured dual-knowledge Markdown headings from persisted chat history."""
    if _DOC_HEADING not in message_text and _AI_HEADING not in message_text:
        return {"plain": message_text}

    pattern = re.compile(
        r"(### 📄 From Your Document \(Document Knowledge\)|"
        r"### 💡 AI Recommendations & General Knowledge \(Not in Document\)|"
        r"### ℹ️ Missing from Document)"
    )
    parts = pattern.split(message_text)
    parsed: dict[str, str] = {"direct": parts[0].strip()}

    idx = 1
    while idx + 1 < len(parts):
        heading = parts[idx]
        body = parts[idx + 1].strip()
        if heading == _DOC_HEADING:
            parsed["document"] = body
        elif heading == _AI_HEADING:
            parsed["ai"] = body
        elif heading == _MISSING_HEADING:
            parsed["missing"] = body
        idx += 2
    return parsed


def _render_assistant_sections(message_text: str) -> None:
    """Render an assistant message with distinct badges for document facts vs AI recommendations."""
    sections = _parse_persisted_sections(message_text)
    if "plain" in sections:
        st.markdown(sections["plain"])
        return

    if sections.get("direct"):
        st.markdown(sections["direct"])

    if sections.get("document"):
        with st.container(border=True):
            st.markdown(
                '<span class="dm-knowledge-pill-doc">📄 Document Knowledge (Grounded in PDF)</span>',
                unsafe_allow_html=True,
            )
            st.markdown(sections["document"])

    if sections.get("ai"):
        with st.container(border=True):
            st.markdown(
                '<span class="dm-knowledge-pill-ai">💡 AI Recommendations &amp; General Knowledge (Not in Document)</span>',
                unsafe_allow_html=True,
            )
            st.markdown(sections["ai"])

    if sections.get("missing"):
        with st.container(border=True):
            st.markdown(
                '<span class="dm-knowledge-pill-missing">ℹ️ Missing from Document</span>',
                unsafe_allow_html=True,
            )
            st.markdown(sections["missing"])


def render_chat_interface(settings: Settings, db: Any) -> None:
    """Render the hybrid RAG-powered conversational AI Document Assistant."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>AI Document Assistant</h1>
            <p>Semantic + keyword hybrid RAG assistant combining grounded document facts with clearly labeled AI recommendations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    documents = db.list_documents()
    if not documents:
        st.info("No processed documents found. Go to **Upload Documents** to upload a PDF first.")
        return

    if not settings.has_api_key:
        st.warning(
            "Gemini API key is missing. Add your `GEMINI_API_KEY` to `.env` or Streamlit Secrets to enable AI answers & semantic embeddings."
        )

    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = str(uuid.uuid4())

    doc_map = {doc.id: doc for doc in documents}
    doc_ids = [doc.id for doc in documents]

    valid_prev = [
        did for did in st.session_state.get("chat_selected_doc_ids", []) if did in doc_map
    ]
    if not valid_prev:
        st.session_state["chat_selected_doc_ids"] = [doc_ids[0]]
    else:
        st.session_state["chat_selected_doc_ids"] = valid_prev

    ctrl_col1, ctrl_col2 = st.columns([3.2, 1])
    with ctrl_col1:
        selected_doc_ids = st.multiselect(
            "Select Document(s) to Query",
            options=doc_ids,
            default=st.session_state["chat_selected_doc_ids"],
            format_func=lambda did: f"{doc_map[did].original_name} ({doc_map[did].page_count} pages)",
            key="chat_doc_multiselect",
            help="Select one PDF or multiple PDFs (e.g., resume + job description) for cross-document reasoning.",
        )
        st.session_state["chat_selected_doc_ids"] = selected_doc_ids
    with ctrl_col2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", width="stretch"):
            if selected_doc_ids:
                db.clear_chat_history(selected_doc_ids[0], st.session_state["chat_session_id"])
            st.session_state.pop("chat_suggested_followups", None)
            st.rerun()

    if not selected_doc_ids:
        st.info("Select at least one document above to ask questions.")
        return

    primary_doc_id = selected_doc_ids[0]

    # Quick-try sample prompts
    st.caption("Suggested prompts:")
    sample_cols = st.columns(len(SAMPLE_QUESTIONS))
    queued_prompt: str | None = None
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        with sample_cols[idx]:
            if st.button(sample, key=f"sample_q_{idx}", width="stretch"):
                queued_prompt = sample

    # Display persisted session chat history
    history = db.get_chat_history(primary_doc_id, st.session_state["chat_session_id"])
    for entry in history:
        with st.chat_message(entry.role):
            if entry.role == "assistant":
                _render_assistant_sections(entry.message)
                if entry.source_pages:
                    badges = "".join(
                        f'<span class="dm-badge">Page {p}</span>' for p in sorted(set(entry.source_pages))
                    )
                    st.markdown(f"<div style='margin-top:0.35rem;'>Sources: {badges}</div>", unsafe_allow_html=True)
            else:
                st.markdown(entry.message)

    # Suggested follow-up buttons from the latest turn
    followups: list[str] = st.session_state.get("chat_suggested_followups", [])
    if followups and history:
        st.caption("Suggested follow-up questions:")
        f_cols = st.columns(len(followups))
        for idx, fq in enumerate(followups):
            with f_cols[idx]:
                if st.button(fq, key=f"followup_q_{idx}", width="stretch"):
                    queued_prompt = fq

    user_input = st.chat_input("Ask about your document, related roles, missing skills, or follow-ups...")
    prompt_to_run = queued_prompt or user_input

    if prompt_to_run is None:
        return

    try:
        cleaned_question = validate_user_question(prompt_to_run)
    except ValidationError as exc:
        st.error(str(exc))
        return

    logger.info(
        "[chat] Question submitted across %d doc(s) (%d chars)",
        len(selected_doc_ids),
        len(cleaned_question),
    )
    with st.chat_message("user"):
        st.markdown(cleaned_question)

    with st.chat_message("assistant"):
        status_box = st.status("Analyzing question and searching document(s)...", expanded=True)
        qa_result = None
        completed_ok = False

        try:
            gemini = GeminiService(
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
                timeout_seconds=settings.gemini_timeout_seconds,
                max_retries=settings.gemini_max_retries,
                embedding_model=settings.gemini_embedding_model,
            )

            # Stage 1: Load chunks across selected documents
            status_box.write("1/4 Understanding query & resolving conversation context...")
            all_chunks: list[DocumentChunkRecord] = []
            doc_names: dict[str, str] = {}
            for did in selected_doc_ids:
                doc_names[did] = doc_map[did].original_name
                all_chunks.extend(db.get_chunks_for_document(did))

            query_analysis = analyze_and_rewrite_query(
                cleaned_question,
                chat_history=history,
                gemini_service=gemini,
                allow_llm_rewrite=True,
            )

            # Stage 2: Hybrid semantic + keyword retrieval with cached document embeddings
            status_box.write("2/4 Running hybrid semantic + keyword retrieval...")
            t_ret_start = time.perf_counter()
            active_user_id = (
                db.user_id
                if isinstance(db, SupabaseDatabaseManager)
                else st.session_state.get("auth_user_id", "local")
            )
            chunk_embeddings, used_gemini_emb = get_embeddings_for_chunks(
                all_chunks,
                gemini_service=gemini,
                user_id=active_user_id,
                cache=get_process_embedding_cache(),
            )
            query_embedding = (
                get_query_embedding(query_analysis.rewritten_query, gemini)
                if used_gemini_emb
                else None
            )

            top_k = max(int(st.session_state.get("runtime_top_k", settings.top_k_chunks)), 5)
            retrieved = HybridRetriever().retrieve(
                query=cleaned_question,
                chunks=all_chunks,
                top_k=top_k,
                document_names=doc_names,
                query_embedding=query_embedding,
                chunk_embeddings=chunk_embeddings,
                expanded_query=query_analysis.rewritten_query,
                is_holistic=query_analysis.is_holistic,
            )
            ret_ms = (time.perf_counter() - t_ret_start) * 1000.0
            retrieval_mode = "Gemini Semantic + Keyword Hybrid" if query_embedding is not None else "Local LSA + Keyword Hybrid"
            status_box.write(
                f"Retrieved {len(retrieved)} passage(s) via {retrieval_mode} in {ret_ms:.0f} ms."
            )

            # Stage 3: Contextual dual-knowledge reasoning with Gemini
            status_box.write(
                f"3/4 Generating grounded facts & AI insights with `{settings.gemini_model}`..."
            )
            qa_result = gemini.answer_document_question(
                question=cleaned_question,
                retrieved_chunks=retrieved,
                chat_history=history,
                query_intent=query_analysis.intent,
            )

            # Stage 4: Persist conversation turn
            status_box.write("4/4 Saving response to private conversation history...")
            db.add_chat_message(
                document_id=primary_doc_id,
                session_id=st.session_state["chat_session_id"],
                role="user",
                message=cleaned_question,
            )
            db.add_chat_message(
                document_id=primary_doc_id,
                session_id=st.session_state["chat_session_id"],
                role="assistant",
                message=qa_result.answer,
                source_pages=qa_result.source_pages,
            )
            st.session_state["chat_suggested_followups"] = qa_result.suggested_followups
            completed_ok = True
            status_box.update(label="Response ready", state="complete", expanded=False)
        except GeminiError as exc:
            logger.warning("[chat] GeminiError handled: %s", exc)
            status_box.update(label="Could not get AI response", state="error", expanded=False)
            st.error(str(exc))
        except DatabaseError as exc:
            logger.error("[chat] DatabaseError handled: %s", exc)
            status_box.update(label="Database error", state="error", expanded=False)
            st.error(f"Could not save chat history: {exc}")
        except Exception as exc:
            logger.exception("[chat] Unexpected assistant error: %s", type(exc).__name__)
            status_box.update(label="Unexpected error", state="error", expanded=False)
            st.error("Unable to answer right now. Please check your configuration and try again.")

        if completed_ok and qa_result is not None:
            _render_assistant_sections(qa_result.answer)

            if qa_result.source_pages:
                badges = "".join(
                    f'<span class="dm-badge">Page {p}</span>' for p in qa_result.source_pages
                )
                st.markdown(
                    f"<div style='margin-top:0.35rem;'>Sources: {badges}</div>",
                    unsafe_allow_html=True,
                )

            if qa_result.used_chunks:
                with st.expander("View retrieved supporting excerpts"):
                    for item in qa_result.used_chunks:
                        doc_prefix = f"{html.escape(item.document_name)} • " if item.document_name else ""
                        st.markdown(
                            f"**{doc_prefix}Page {item.page_number}** "
                            f"(Hybrid: `{item.score:.3f}` | Semantic: `{item.semantic_score:.3f}` | Keyword: `{item.keyword_score:.3f}`)"
                        )
                        st.caption(html.escape(item.content))
