"""Sidebar navigation and status indicator component."""

import streamlit as st

from config.settings import Settings
from database.db import DatabaseManager

NAV_PAGES: list[str] = [
    "Dashboard",
    "Upload Documents",
    "Document Library",
    "AI Document Assistant",
    "Document Summary",
    "Generate Quiz",
    "Assessment Results",
    "Settings",
]

NAV_ICONS: dict[str, str] = {
    "Dashboard": "📊",
    "Upload Documents": "📤",
    "Document Library": "📚",
    "AI Document Assistant": "💬",
    "Document Summary": "📝",
    "Generate Quiz": "🎯",
    "Assessment Results": "📈",
    "Settings": "⚙️",
}


def render_sidebar(settings: Settings, db: DatabaseManager) -> str:
    """Render the DocuMind AI sidebar and return the selected page name."""
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"

    with st.sidebar:
        st.markdown(
            """
            <div class="dm-brand">
                <div class="dm-brand-icon">DM</div>
                <div>
                    <div class="dm-brand-title">DocuMind AI</div>
                    <div class="dm-brand-sub">Document Intelligence &amp; RAG</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=NAV_PAGES.index(st.session_state["current_page"]),
            format_func=lambda page: f"{NAV_ICONS.get(page, '')}  {page}",
            label_visibility="collapsed",
        )
        st.session_state["current_page"] = selected

        st.divider()

        # Compact system status indicators (never displays secret key values)
        api_badge = (
            '<span class="dm-status-ok">Gemini API Ready</span>'
            if settings.has_api_key
            else '<span class="dm-status-warn">API Key Missing</span>'
        )
        db_ok, _ = db.check_connection()
        db_badge = (
            '<span class="dm-status-ok">SQLite Connected</span>'
            if db_ok
            else '<span class="dm-status-warn">DB Issue</span>'
        )

        st.markdown(
            f"""
            <div style="font-size: 0.8rem; color: #475569; line-height: 1.8;">
                <div><strong>Model:</strong> <code>{settings.gemini_model}</code></div>
                <div style="margin-top: 0.35rem;">{api_badge}</div>
                <div style="margin-top: 0.35rem;">{db_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
