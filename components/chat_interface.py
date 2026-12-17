"""Conversational AI Document Assistant UI component."""

import html
import logging
import time
import uuid

import streamlit as st

from config.settings import Settings
from database.db import DatabaseError, DatabaseManager
from services.gemini_service import GeminiError, GeminiService
from services.retriever import TFIDFRetriever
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
    "What are the important points?",
    "What are the key definitions?",
]


def render_chat_interface(settings: Settings, db: DatabaseManager) -> None:
    """Render the RAG-powered conversational Q&A assistant."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>AI Document Assistant</h1>
            <p>Ask questions grounded strictly in your uploaded PDF using TF-IDF retrieval and Google Gemini.</p>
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
            "Gemini API key is missing. Add your `GEMINI_API_KEY` to the `.env` file to enable AI answers. "
            "Local retrieval still runs once configured."
        )

    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = str(uuid.uuid4())

    doc_map = {doc.id: doc for doc in documents}
    doc_ids = [doc.id for doc in documents]

    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        selected_doc_id = st.selectbox(
            "Select Document",
            options=doc_ids,
            format_func=lambda did: f"{doc_map[did].original_name} ({doc_map[did].page_count} pages)",
        )
    with ctrl_col2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", use_container_width=True):
            db.clear_chat_history(selected_doc_id, st.session_state["chat_session_id"])
            st.rerun()

    # Quick-try sample prompts
    st.caption("Suggested questions:")
    sample_cols = st.columns(len(SAMPLE_QUESTIONS))
    queued_prompt: str | None = None
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        with sample_cols[idx]:
            if st.button(sample, key=f"sample_q_{idx}", use_container_width=True):
                queued_prompt = sample

    # Display persisted session chat history
    history = db.get_chat_history(selected_doc_id, st.session_state["chat_session_id"])
    for entry in history:
        with st.chat_message(entry.role):
            st.markdown(entry.message)
            if entry.role == "assistant" and entry.source_pages:
                badges = "".join(
                    f'<span class="dm-badge">Page {p}</span>' for p in sorted(set(entry.source_pages))
                )
                st.markdown(f"<div style='margin-top:0.35rem;'>Sources: {badges}</div>", unsafe_allow_html=True)

    user_input = st.chat_input("Ask a question about the selected document...")
    prompt_to_run = queued_prompt or user_input

    if prompt_to_run is None:
        return

    try:
        cleaned_question = validate_user_question(prompt_to_run)
    except ValidationError as exc:
        st.error(str(exc))
        return

    logger.info("[chat] Question submitted for doc=%s (%d chars)", selected_doc_id[:8], len(cleaned_question))
    with st.chat_message("user"):
        st.markdown(cleaned_question)

    with st.chat_message("assistant"):
        status_box = st.status("Processing your question...", expanded=True)
        qa_result = None
        completed_ok = False

        try:
            # Stage 1: Load chunks and run TF-IDF retrieval
            status_box.write("1/3 Searching document chunks with TF-IDF...")
            t_ret_start = time.perf_counter()
            chunks = db.get_chunks_for_document(selected_doc_id)
            top_k = st.session_state.get("runtime_top_k", settings.top_k_chunks)
            retrieved = TFIDFRetriever().retrieve(cleaned_question, chunks, top_k=top_k)
            ret_ms = (time.perf_counter() - t_ret_start) * 1000.0
            logger.info(
                "[chat] TF-IDF retrieval completed in %.1fms (total_chunks=%d, retrieved=%d)",
                ret_ms,
                len(chunks),
                len(retrieved),
            )
            status_box.write(f"Found {len(retrieved)} relevant excerpt(s) in {ret_ms:.0f} ms.")

            # Stage 2: Request grounded answer from Gemini with bounded timeout & retries
            if retrieved:
                status_box.write(
                    f"2/3 Requesting grounded answer from `{settings.gemini_model}` "
                    f"(timeout: {settings.gemini_timeout_seconds}s, max retries: {settings.gemini_max_retries})..."
                )
            else:
                status_box.write("2/3 No matching passages found in document; preparing notice...")

            gemini = GeminiService(
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
                timeout_seconds=settings.gemini_timeout_seconds,
                max_retries=settings.gemini_max_retries,
            )
            qa_result = gemini.answer_document_question(
                question=cleaned_question,
                retrieved_chunks=retrieved,
                chat_history=history,
            )

            # Stage 3: Save conversation to SQLite
            status_box.write("3/3 Saving response to conversation history...")
            db.add_chat_message(
                document_id=selected_doc_id,
                session_id=st.session_state["chat_session_id"],
                role="user",
                message=cleaned_question,
            )
            db.add_chat_message(
                document_id=selected_doc_id,
                session_id=st.session_state["chat_session_id"],
                role="assistant",
                message=qa_result.answer,
                source_pages=qa_result.source_pages,
            )
            completed_ok = True
            status_box.update(label="Response ready", state="complete", expanded=False)
            logger.info("[chat] Pipeline finished successfully.")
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
        finally:
            if not completed_ok:
                logger.info("[chat] Assistant turn ended with an error message (spinner closed).")

        if completed_ok and qa_result is not None:
            st.markdown(qa_result.answer)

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
                        st.markdown(
                            f"**Page {item.page_number}** (Similarity: `{item.score:.3f}`)"
                        )
                        st.caption(html.escape(item.content))
