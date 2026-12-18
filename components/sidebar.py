"""Sidebar navigation, user profile card, and system status component."""

import html

import streamlit as st

from components.auth_ui import clear_auth_session
from config.settings import Settings
from services.auth_service import AuthService

NAV_PAGES: list[str] = [
    "Dashboard",
    "Upload Documents",
    "Document Library",
    "AI Document Assistant",
    "Document Summary",
    "AI Flashcards",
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
    "AI Flashcards": "🃏",
    "Generate Quiz": "🎯",
    "Assessment Results": "📈",
    "Settings": "⚙️",
}


def render_sidebar(settings: Settings, db: object, user_email: str = "") -> str:
    """Render the DocuMind AI sidebar, user profile card, and return selected page."""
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

        if user_email:
            initials = (user_email[:2] if len(user_email) >= 2 else user_email[:1]).upper()
            st.markdown(
                f"""
                <div class="dm-user-pill">
                    <div class="dm-user-avatar">{html.escape(initials)}</div>
                    <div class="dm-user-meta">
                        <div class="dm-user-label">Private Account</div>
                        <div class="dm-user-email" title="{html.escape(user_email)}">{html.escape(user_email)}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("🚪 Sign Out", width="stretch"):
                if settings.has_supabase_config:
                    AuthService(
                        settings.supabase_url,
                        settings.supabase_key,
                        redirect_url=settings.auth_redirect_url,
                    ).sign_out(
                        st.session_state.get("auth_access_token", ""),
                        st.session_state.get("auth_refresh_token", ""),
                    )
                clear_auth_session(clear_cookie=True)
                st.rerun()
            st.divider()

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
            '<span class="dm-status-ok">Supabase RLS Connected</span>'
            if db_ok and settings.has_supabase_config
            else ('<span class="dm-status-ok">DB Connected</span>' if db_ok else '<span class="dm-status-warn">DB Issue</span>')
        )

        st.markdown(
            f"""
            <div style="font-size: 0.8rem; color: #475569; line-height: 1.8;">
                <div><strong>Model:</strong> <code>{html.escape(settings.gemini_model)}</code></div>
                <div style="margin-top: 0.35rem;">{api_badge}</div>
                <div style="margin-top: 0.35rem;">{db_badge}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
