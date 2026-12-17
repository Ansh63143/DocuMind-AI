"""Dashboard analytics page powered by live SQLite metrics and Pandas."""

import html

import pandas as pd
import streamlit as st

from database.db import DatabaseManager
from utils.helpers import format_file_size


def _navigate_to(page_name: str) -> None:
    """Update active page in session state and trigger rerun."""
    st.session_state["current_page"] = page_name
    st.rerun()


def render_dashboard(db: DatabaseManager) -> None:
    """Render the SaaS Dashboard with real database metrics and charts."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>Welcome to DocuMind AI</h1>
            <p>Upload PDFs, ask grounded questions via RAG, generate summaries, and test your knowledge.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = db.get_dashboard_metrics()

    # KPI Row
    col1, col2, col3, col4, col5 = st.columns(5)
    kpi_items = [
        (col1, "Documents", str(metrics["total_documents"]), "Stored PDFs"),
        (col2, "Pages Processed", str(metrics["total_pages"]), f"{metrics['total_chunks']} RAG chunks"),
        (col3, "Questions Asked", str(metrics["total_questions_asked"]), "AI Assistant turns"),
        (col4, "Quizzes Created", str(metrics["total_quizzes"]), f"{metrics['total_attempts']} submitted"),
        (col5, "Avg Quiz Score", f"{metrics['avg_quiz_score']:.1f}%", "Python-evaluated"),
    ]
    for col, label, value, sub in kpi_items:
        with col:
            st.markdown(
                f"""
                <div class="dm-metric-card">
                    <div class="dm-metric-label">{html.escape(label)}</div>
                    <div class="dm-metric-value">{html.escape(value)}</div>
                    <div class="dm-metric-sub">{html.escape(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Quick Action Buttons
    st.subheader("Quick Actions")
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        if st.button("📤 Upload PDF", use_container_width=True, type="primary"):
            _navigate_to("Upload Documents")
    with qa2:
        if st.button("💬 Ask AI Assistant", use_container_width=True):
            _navigate_to("AI Document Assistant")
    with qa3:
        if st.button("📝 Summarize PDF", use_container_width=True):
            _navigate_to("Document Summary")
    with qa4:
        if st.button("🎯 Generate Quiz", use_container_width=True):
            _navigate_to("Generate Quiz")

    st.divider()

    # Analytics Charts powered by Pandas and live SQLite data
    all_docs = db.list_documents()
    all_results = db.list_assessment_results()

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Pages & Chunks per Document")
        if all_docs:
            doc_df = pd.DataFrame(
                [
                    {
                        "Document": d.original_name[:22] + ("..." if len(d.original_name) > 22 else ""),
                        "Pages": d.page_count,
                        "Chunks": d.chunk_count,
                    }
                    for d in all_docs[:10]
                ]
            ).set_index("Document")
            st.bar_chart(doc_df, color=["#1E3A8A", "#60A5FA"])
        else:
            st.info("Upload your first PDF document to visualize page and chunk analytics.")

    with chart_col2:
        st.subheader("Quiz Score Progression (%)")
        if all_results:
            ordered_results = list(reversed(all_results[-15:]))
            score_df = pd.DataFrame(
                [
                    {
                        "Attempt": f"#{idx}",
                        "Score (%)": r["score_percentage"],
                    }
                    for idx, r in enumerate(ordered_results, start=1)
                ]
            ).set_index("Attempt")
            st.line_chart(score_df, color="#2563EB")
        else:
            st.info("Complete a generated quiz to track your assessment scores over time.")

    st.divider()

    # Recent Documents & Recent Activity
    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Recent Documents")
        if metrics["recent_documents"]:
            recent_df = pd.DataFrame(
                [
                    {
                        "Document": d["original_name"],
                        "Pages": d["page_count"],
                        "Chunks": d["chunk_count"],
                        "Size": format_file_size(d["file_size_bytes"]),
                        "Uploaded (UTC)": d["created_at"],
                    }
                    for d in metrics["recent_documents"]
                ]
            )
            st.dataframe(recent_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No documents uploaded yet.")

    with right_col:
        st.subheader("Recent Activity")
        has_activity = False
        if metrics["recent_chats"]:
            has_activity = True
            st.markdown("**Latest Questions**")
            for chat in metrics["recent_chats"]:
                st.markdown(
                    f"- *{html.escape(chat['original_name'])}*: {html.escape(chat['message'][:90])}"
                )
        if metrics["recent_results"]:
            has_activity = True
            st.markdown("**Latest Quiz Scores**")
            for res in metrics["recent_results"]:
                st.markdown(
                    f"- **{res['score_percentage']:.1f}%** ({res['correct_count']}/{res['total_questions']}) on *{html.escape(res['original_name'])}*"
                )
        if not has_activity:
            st.caption("Ask a question or take a quiz to see recent activity here.")
