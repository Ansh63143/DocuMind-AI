"""Document upload, library, summary, quiz, assessment, and settings UI views."""

import html
from pathlib import Path
import uuid

import pandas as pd
import streamlit as st

from config.settings import Settings
from database.db import DatabaseError, DatabaseManager
from database.models import DocumentChunkRecord, DocumentRecord
from services.assessment_service import AssessmentService
from services.gemini_service import GeminiError, GeminiService
from services.pdf_processor import PDFProcessingError, ScannedPDFError, extract_text_from_pdf
from services.quiz_service import QuizService, evaluate_quiz_submission
from services.summary_service import SUMMARY_MODES, SummaryService
from services.text_chunker import chunk_document_pages
from utils.helpers import format_file_size, sanitize_filename
from utils.validators import ValidationError, compute_file_hash, validate_pdf_file


def render_upload_page(settings: Settings, db: DatabaseManager) -> None:
    """Render Module 1: Multi-PDF upload, validation, extraction, and chunking."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>Upload Documents</h1>
            <p>Upload one or more PDF documents to extract text, preserve page numbers, and index for RAG.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chunk_size = st.session_state.get("runtime_chunk_size", settings.chunk_size)
    chunk_overlap = st.session_state.get("runtime_chunk_overlap", settings.chunk_overlap)

    st.caption(
        f"Accepted format: **PDF (.pdf)** | Max file size: **{settings.max_upload_mb} MB** per file | "
        f"Chunking: **{chunk_size} chars** ({chunk_overlap} overlap)"
    )

    uploaded_files = st.file_uploader(
        "Drag and drop PDF files here",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Maximum {settings.max_upload_mb} MB per PDF file. Scanned image-only PDFs without selectable text are not supported.",
    )

    if uploaded_files:
        preview_rows = [
            {
                "File Name": f.name,
                "Size": format_file_size(f.size),
                "Type": f.type or "application/pdf",
            }
            for f in uploaded_files
        ]
        st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

        if st.button("⚙️ Process Documents", type="primary", use_container_width=True):
            settings.uploads_dir.mkdir(parents=True, exist_ok=True)
            progress = st.progress(0, text="Starting PDF processing...")
            total = len(uploaded_files)

            for idx, uploaded in enumerate(uploaded_files, start=1):
                progress.progress(
                    int(((idx - 1) / total) * 100),
                    text=f"Processing {uploaded.name} ({idx}/{total})...",
                )
                file_bytes = uploaded.getvalue()

                try:
                    validate_pdf_file(
                        filename=uploaded.name,
                        file_bytes=file_bytes,
                        max_upload_mb=settings.max_upload_mb,
                    )

                    file_hash = compute_file_hash(file_bytes)
                    existing = db.get_document_by_hash(file_hash)
                    if existing is not None:
                        st.warning(
                            f"Skipped **{uploaded.name}**: duplicate of already uploaded document "
                            f"**{existing.original_name}**."
                        )
                        continue

                    extracted = extract_text_from_pdf(file_bytes)
                    chunks = chunk_document_pages(
                        pages=extracted.pages,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    if not chunks:
                        st.warning(f"Skipped **{uploaded.name}**: no text chunks could be created.")
                        continue

                    doc_id = str(uuid.uuid4())
                    safe_name = sanitize_filename(uploaded.name)
                    stored_filename = f"{doc_id[:8]}_{safe_name}"
                    stored_path = settings.uploads_dir / stored_filename
                    stored_path.write_bytes(file_bytes)

                    doc_record = DocumentRecord(
                        id=doc_id,
                        filename=stored_filename,
                        original_name=uploaded.name,
                        file_hash=file_hash,
                        file_size_bytes=len(file_bytes),
                        page_count=extracted.page_count,
                        chunk_count=len(chunks),
                        title=extracted.title,
                        author=extracted.author,
                        upload_path=str(stored_path),
                    )
                    chunk_records = [
                        DocumentChunkRecord(
                            id=str(uuid.uuid4()),
                            document_id=doc_id,
                            chunk_index=c.chunk_index,
                            page_number=c.page_number,
                            content=c.content,
                            char_count=c.char_count,
                        )
                        for c in chunks
                    ]
                    db.save_document_with_chunks(doc_record, chunk_records)

                    st.success(
                        f"Processed **{uploaded.name}** — {extracted.page_count} pages, "
                        f"{len(chunk_records)} RAG chunks indexed."
                    )
                except ValidationError as exc:
                    st.error(f"**{uploaded.name}**: {exc}")
                except ScannedPDFError as exc:
                    st.warning(f"**{uploaded.name}**: {exc}")
                except PDFProcessingError as exc:
                    st.error(f"**{uploaded.name}**: {exc}")
                except DatabaseError as exc:
                    st.error(f"Database error while saving **{uploaded.name}**: {exc}")
                except Exception:
                    st.error(f"An unexpected error occurred while processing **{uploaded.name}**.")

            progress.progress(100, text="Processing complete.")


def render_document_library_page(db: DatabaseManager) -> None:
    """Render Document Library: view metadata, inspect extracted chunks, or delete documents."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>Document Library</h1>
            <p>Browse uploaded PDFs, inspect extracted page chunks, or remove documents from storage.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    documents = db.list_documents()
    if not documents:
        st.info("Your library is empty. Upload a PDF from **Upload Documents** to get started.")
        return

    summary_df = pd.DataFrame(
        [
            {
                "File Name": doc.original_name,
                "Pages": doc.page_count,
                "Chunks": doc.chunk_count,
                "Size": format_file_size(doc.file_size_bytes),
                "Title": doc.title or "—",
                "Uploaded (UTC)": doc.created_at,
            }
            for doc in documents
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Manage Documents")
    for doc in documents:
        with st.expander(f"📄 {doc.original_name}  •  {doc.page_count} pages  •  {format_file_size(doc.file_size_bytes)}"):
            meta_col1, meta_col2, action_col = st.columns([2, 2, 1])
            with meta_col1:
                st.write(f"**Document ID:** `{doc.id[:12]}...`")
                st.write(f"**Title:** {doc.title or 'Not specified'}")
                st.write(f"**Author:** {doc.author or 'Not specified'}")
            with meta_col2:
                st.write(f"**Pages:** {doc.page_count}")
                st.write(f"**Indexed Chunks:** {doc.chunk_count}")
                st.write(f"**Uploaded:** {doc.created_at} UTC")
            with action_col:
                if st.button("🗑️ Delete", key=f"del_{doc.id}", use_container_width=True):
                    if doc.upload_path:
                        file_path = Path(doc.upload_path)
                        if file_path.exists():
                            try:
                                file_path.unlink()
                            except OSError:
                                pass
                    db.delete_document(doc.id)
                    st.success(f"Deleted {doc.original_name}.")
                    st.rerun()

            chunks = db.get_chunks_for_document(doc.id)
            if chunks:
                st.markdown("**Extracted Chunk Preview (first 5 chunks):**")
                for ch in chunks[:5]:
                    st.markdown(
                        f"<span class='dm-badge'>Chunk #{ch.chunk_index + 1} | Page {ch.page_number} | {ch.char_count} chars</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(html.escape(ch.content[:350] + ("..." if len(ch.content) > 350 else "")))


def render_summary_page(settings: Settings, db: DatabaseManager) -> None:
    """Render Module 4: Multi-mode AI Document Summary."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>Document Summary</h1>
            <p>Generate structured summaries, key concepts, definitions, or chapter-wise breakdowns.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    documents = db.list_documents()
    if not documents:
        st.info("Upload a PDF document first to generate AI summaries.")
        return

    if not settings.has_api_key:
        st.warning("Gemini API key is missing. Add `GEMINI_API_KEY` to `.env` to generate summaries.")

    doc_map = {doc.id: doc for doc in documents}
    col1, col2 = st.columns(2)
    with col1:
        selected_doc_id = st.selectbox(
            "Select Document",
            options=[d.id for d in documents],
            format_func=lambda did: f"{doc_map[did].original_name} ({doc_map[did].page_count} pages)",
            key="summary_doc_select",
        )
    with col2:
        selected_mode = st.selectbox(
            "Summary Type",
            options=SUMMARY_MODES,
            key="summary_mode_select",
        )

    if st.button("✨ Generate Summary", type="primary"):
        chunks = db.get_chunks_for_document(selected_doc_id)
        doc = doc_map[selected_doc_id]
        with st.spinner(f"Generating {selected_mode} for {doc.original_name}..."):
            try:
                gemini = GeminiService(api_key=settings.gemini_api_key, model=settings.gemini_model)
                service = SummaryService(gemini_service=gemini)
                summary_text = service.generate_summary(
                    document_name=doc.original_name,
                    chunks=chunks,
                    summary_mode=selected_mode,
                )
                st.session_state["last_summary"] = {
                    "doc_name": doc.original_name,
                    "mode": selected_mode,
                    "content": summary_text,
                }
            except (GeminiError, ValueError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("Failed to generate summary. Please try again.")

    last_summary = st.session_state.get("last_summary")
    if last_summary:
        st.markdown(
            f"""
            <div class="dm-card">
                <div class="dm-card-title">{html.escape(last_summary['mode'])} — {html.escape(last_summary['doc_name'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(last_summary["content"])
        st.download_button(
            "⬇️ Download Summary (.md)",
            data=last_summary["content"],
            file_name=f"{sanitize_filename(last_summary['doc_name'])}_{last_summary['mode'].lower().replace(' ', '_')}.md",
            mime="text/markdown",
        )


def render_quiz_page(settings: Settings, db: DatabaseManager) -> None:
    """Render Modules 5 & 6: AI Quiz Generator and Python-based Answer Evaluation."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>Generate Quiz</h1>
            <p>Create AI-generated MCQs strictly from your PDF content and evaluate your understanding.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    documents = db.list_documents()
    if not documents:
        st.info("Upload a PDF document first to generate a knowledge quiz.")
        return

    if not settings.has_api_key:
        st.warning("Gemini API key is missing. Add `GEMINI_API_KEY` to `.env` to generate quizzes.")

    doc_map = {doc.id: doc for doc in documents}

    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
    with c1:
        selected_doc_id = st.selectbox(
            "Select Document",
            options=[d.id for d in documents],
            format_func=lambda did: f"{doc_map[did].original_name} ({doc_map[did].page_count} pages)",
            key="quiz_doc_select",
        )
    with c2:
        num_questions = st.selectbox("Questions", options=[5, 10, 15], index=0)
    with c3:
        difficulty = st.selectbox("Difficulty", options=["Easy", "Medium", "Hard"], index=1)
    with c4:
        st.selectbox("Type", options=["MCQ"], disabled=True)

    if st.button("🎯 Generate Quiz", type="primary"):
        doc = doc_map[selected_doc_id]
        chunks = db.get_chunks_for_document(selected_doc_id)
        with st.spinner(f"Creating {num_questions} {difficulty} MCQs from {doc.original_name}..."):
            try:
                gemini = GeminiService(api_key=settings.gemini_api_key, model=settings.gemini_model)
                quiz_service = QuizService(gemini_service=gemini)
                quiz_id, questions = quiz_service.generate_quiz(
                    document_id=doc.id,
                    document_name=doc.original_name,
                    chunks=chunks,
                    num_questions=num_questions,
                    difficulty=difficulty,
                    max_page=doc.page_count,
                )
                db.save_quiz_questions(questions)
                st.session_state["active_quiz_id"] = quiz_id
                st.session_state["active_quiz_doc_id"] = doc.id
                st.session_state.pop("latest_quiz_evaluation", None)
                st.success(f"Generated {len(questions)} questions! Answer below and submit to view your score.")
            except (GeminiError, ValueError, DatabaseError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("Unable to generate quiz right now. Please try again.")

    active_quiz_id = st.session_state.get("active_quiz_id")
    if not active_quiz_id:
        return

    questions = db.get_quiz_questions(active_quiz_id)
    if not questions:
        return

    st.divider()
    st.subheader(f"Quiz ({len(questions)} Questions • {questions[0].difficulty} Difficulty)")

    latest_eval = st.session_state.get("latest_quiz_evaluation")
    if latest_eval and latest_eval.result_record.quiz_id == active_quiz_id:
        _render_evaluation_breakdown(latest_eval.result_record.score_percentage, latest_eval.result_record.correct_count, latest_eval.result_record.total_questions, latest_eval.result_record.feedback, latest_eval.result_record.improvement_topics, latest_eval.result_record.answers)
        return

    with st.form(key=f"quiz_form_{active_quiz_id}"):
        user_answers: dict[str, str] = {}
        for idx, q in enumerate(questions, start=1):
            st.markdown(f"**Q{idx}. {q.question_text}**")
            selected_opt = st.radio(
                label=f"Select answer for Q{idx}",
                options=q.options,
                index=None,
                key=f"q_opt_{q.id}",
                label_visibility="collapsed",
            )
            if selected_opt is not None:
                user_answers[q.id] = selected_opt
            st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

        submitted = st.form_submit_button("✅ Submit Quiz", type="primary", use_container_width=True)

    if submitted:
        if len(user_answers) < len(questions):
            st.warning("Please answer all questions before submitting the quiz.")
            return
        evaluation = evaluate_quiz_submission(
            quiz_id=active_quiz_id,
            document_id=questions[0].document_id,
            questions=questions,
            user_answers=user_answers,
        )
        db.save_assessment_result(evaluation.result_record)
        st.session_state["latest_quiz_evaluation"] = evaluation
        st.rerun()


def _render_evaluation_breakdown(
    score_percentage: float,
    correct_count: int,
    total_questions: int,
    feedback: str,
    improvement_topics: list[str],
    answers: list[dict],
) -> None:
    """Shared display helper for quiz scorecards and answer reviews."""
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Score", f"{score_percentage:.1f}%")
    with m2:
        st.metric("Correct Answers", f"{correct_count} / {total_questions}")
    with m3:
        status = "Passed" if score_percentage >= 70.0 else "Needs Review"
        st.metric("Assessment Status", status)

    st.info(f"**Performance Feedback:** {feedback}")

    if improvement_topics:
        with st.expander("Topics Requiring Improvement", expanded=True):
            for topic in improvement_topics:
                st.markdown(f"- {topic}")

    st.subheader("Question-by-Question Review")
    for idx, ans in enumerate(answers, start=1):
        icon = "✅" if ans["is_correct"] else "❌"
        page_label = f" (Source: Page {ans['source_page']})" if ans.get("source_page") else ""
        with st.expander(f"{icon} Q{idx}: {ans['question_text']}{page_label}", expanded=not ans["is_correct"]):
            st.write(f"**Your Answer:** {ans['selected_answer']}")
            st.write(f"**Correct Answer:** {ans['correct_answer']}")
            st.write(f"**Explanation:** {ans['explanation']}")


def render_assessment_results_page(settings: Settings, db: DatabaseManager) -> None:
    """Render Module 6 history and Module 7 AI Document Intelligence Assessment."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>Assessment Results &amp; Intelligence Profile</h1>
            <p>Review your evaluated quiz scores and explore AI-estimated document intelligence insights.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_quizzes, tab_intel = st.tabs(["📊 Quiz Assessment Results", "🧠 Document Intelligence Assessment"])

    with tab_quizzes:
        results = db.list_assessment_results()
        if not results:
            st.info("No completed quizzes yet. Go to **Generate Quiz** to take your first assessment.")
        else:
            history_df = pd.DataFrame(
                [
                    {
                        "Document": r["document_name"],
                        "Score (%)": r["score_percentage"],
                        "Correct": f"{r['correct_count']}/{r['total_questions']}",
                        "Submitted (UTC)": r["created_at"],
                    }
                    for r in results
                ]
            )
            st.dataframe(history_df, use_container_width=True, hide_index=True)

            selected_idx = st.selectbox(
                "Inspect Detailed Scorecard",
                options=list(range(len(results))),
                format_func=lambda i: (
                    f"{results[i]['document_name']} — {results[i]['score_percentage']:.1f}% ({results[i]['created_at']})"
                ),
            )
            chosen = results[selected_idx]
            _render_evaluation_breakdown(
                score_percentage=chosen["score_percentage"],
                correct_count=chosen["correct_count"],
                total_questions=chosen["total_questions"],
                feedback=chosen["feedback"],
                improvement_topics=chosen["improvement_topics"],
                answers=chosen["answers"],
            )

    with tab_intel:
        documents = db.list_documents()
        if not documents:
            st.info("Upload a PDF document first to run a Document Intelligence Assessment.")
            return

        if not settings.has_api_key:
            st.warning("Gemini API key is missing. Add `GEMINI_API_KEY` to `.env` to run this assessment.")

        doc_map = {doc.id: doc for doc in documents}
        selected_doc_id = st.selectbox(
            "Select Document for Intelligence Profile",
            options=[d.id for d in documents],
            format_func=lambda did: f"{doc_map[did].original_name} ({doc_map[did].page_count} pages)",
            key="intel_doc_select",
        )

        if st.button("🔍 Analyze Document Intelligence", type="primary"):
            doc = doc_map[selected_doc_id]
            chunks = db.get_chunks_for_document(selected_doc_id)
            with st.spinner(f"Analyzing topics, terminology, and estimated complexity for {doc.original_name}..."):
                try:
                    gemini = GeminiService(api_key=settings.gemini_api_key, model=settings.gemini_model)
                    service = AssessmentService(gemini_service=gemini)
                    report = service.assess_document(doc.original_name, chunks)
                    st.session_state["last_intel_report"] = report
                except (GeminiError, ValueError) as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Unable to complete document intelligence assessment right now.")

        report = st.session_state.get("last_intel_report")
        if report:
            st.warning(report.disclaimer)
            st.subheader(f"Intelligence Profile: {report.document_name}")

            col_a, col_b = st.columns([1, 2])
            with col_a:
                st.metric("Estimated Complexity (AI Estimate)", report.complexity_estimate)
            with col_b:
                st.info(f"**Estimated Complexity Rationale:** {report.complexity_rationale}")

            t_col1, t_col2 = st.columns(2)
            with t_col1:
                st.markdown("#### Main Topics")
                for topic in report.main_topics:
                    st.markdown(f"- {topic}")
            with t_col2:
                st.markdown("#### Important Concepts")
                for concept in report.important_concepts:
                    st.markdown(f"- {concept}")

            st.markdown("#### Key Terminology")
            if report.key_terminology:
                term_df = pd.DataFrame(report.key_terminology)
                term_df.columns = ["Term", "Document-Grounded Definition"]
                st.dataframe(term_df, use_container_width=True, hide_index=True)

            st.markdown("#### Learning Recommendations (AI Estimate)")
            for rec in report.learning_recommendations:
                st.markdown(f"- {rec}")

            st.markdown("#### Knowledge Assessment Overview")
            st.write(report.knowledge_assessment)


def render_settings_page(settings: Settings, db: DatabaseManager) -> None:
    """Render Settings: model info, RAG tuning, API status (masked), and DB health."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>Settings &amp; System Status</h1>
            <p>Inspect AI model configuration, tune RAG chunking/retrieval parameters, and verify database health.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("AI & API Configuration")
        api_status = "Configured (key loaded securely from .env)" if settings.has_api_key else "Not Configured"
        st.write(f"**Active Gemini Model:** `{settings.gemini_model}`")
        st.write(f"**API Key Status:** {api_status}")
        st.write(f"**Max Upload Limit:** `{settings.max_upload_mb} MB`")
        if not settings.has_api_key:
            st.info(
                "To enable Gemini features, open `.env`, set `GEMINI_API_KEY=your_actual_key`, "
                "and restart Streamlit."
            )

    with col2:
        st.subheader("Database Status")
        db_ok, db_msg = db.check_connection()
        st.write(f"**SQLite Status:** {'Connected' if db_ok else 'Error'} — {db_msg}")
        st.write(f"**Database File:** `{settings.database_path.name}`")
        metrics = db.get_dashboard_metrics()
        st.write(f"**Stored Documents:** {metrics['total_documents']} | **Total Chunks:** {metrics['total_chunks']}")

    st.divider()
    st.subheader("RAG Pipeline Configuration (Session Overrides)")
    st.caption("Defaults come from `.env`. Changes below apply immediately to new uploads and queries in this session.")

    c1, c2, c3 = st.columns(3)
    with c1:
        new_chunk_size = st.number_input(
            "Chunk Size (characters)",
            min_value=200,
            max_value=3000,
            value=int(st.session_state.get("runtime_chunk_size", settings.chunk_size)),
            step=50,
        )
    with c2:
        max_overlap = max(0, int(new_chunk_size) - 50)
        current_overlap = min(
            int(st.session_state.get("runtime_chunk_overlap", settings.chunk_overlap)),
            max_overlap,
        )
        new_overlap = st.number_input(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=max_overlap,
            value=current_overlap,
            step=20,
        )
    with c3:
        new_top_k = st.number_input(
            "Top-K Retrieved Chunks",
            min_value=1,
            max_value=12,
            value=int(st.session_state.get("runtime_top_k", settings.top_k_chunks)),
            step=1,
        )

    if st.button("💾 Apply Session RAG Settings", type="primary"):
        st.session_state["runtime_chunk_size"] = int(new_chunk_size)
        st.session_state["runtime_chunk_overlap"] = int(new_overlap)
        st.session_state["runtime_top_k"] = int(new_top_k)
        st.success("Updated RAG settings for this session.")
