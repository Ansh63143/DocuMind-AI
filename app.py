"""Main entry point for DocuMind AI multi-user Streamlit application."""

from pathlib import Path

import streamlit as st

from components import (
    clear_auth_session,
    render_assessment_results_page,
    render_auth_page,
    render_chat_interface,
    render_dashboard,
    render_document_library_page,
    render_quiz_page,
    render_settings_page,
    render_sidebar,
    render_summary_page,
    render_upload_page,
)
from config.settings import get_settings
from database.db import DatabaseError
from database.supabase_db import SupabaseDatabaseManager
from services.auth_service import AuthError, AuthService, is_token_expired


def _load_custom_css(css_path: Path) -> None:
    """Inject custom CSS theme if the stylesheet exists."""
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def main() -> None:
    """Configure page, enforce Supabase authentication, and route navigation."""
    st.set_page_config(
        page_title="DocuMind AI — Document Intelligence & Assessment",
        page_icon="📘",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    settings = get_settings()
    _load_custom_css(settings.base_dir / "assets" / "style.css")

    if not settings.has_supabase_config:
        render_auth_page(settings)
        return

    user_id = st.session_state.get("auth_user_id", "")
    user_email = st.session_state.get("auth_user_email", "")
    access_token = st.session_state.get("auth_access_token", "")
    refresh_token = st.session_state.get("auth_refresh_token", "")

    if not user_id or not access_token or not refresh_token:
        render_auth_page(settings)
        return

    try:
        cached_client = st.session_state.get("supabase_client")
        cached_token = st.session_state.get("supabase_client_token")

        if (
            cached_client is not None
            and cached_token == access_token
            and not is_token_expired(access_token, leeway_seconds=60)
        ):
            client = cached_client
        else:
            auth_service = AuthService(
                supabase_url=settings.supabase_url,
                supabase_key=settings.supabase_key,
            )
            client = auth_service.create_authenticated_client(access_token, refresh_token)

            try:
                current_session = client.auth.get_session()
                if current_session and getattr(current_session, "access_token", None):
                    access_token = current_session.access_token
                    st.session_state["auth_access_token"] = access_token
                    if getattr(current_session, "refresh_token", None):
                        st.session_state["auth_refresh_token"] = current_session.refresh_token
            except Exception:
                pass

            st.session_state["supabase_client"] = client
            st.session_state["supabase_client_token"] = access_token

        db = SupabaseDatabaseManager(
            client=client,
            user_id=user_id,
            bucket_name=settings.supabase_bucket,
        )
    except AuthError as exc:
        clear_auth_session()
        st.warning(str(exc))
        render_auth_page(settings)
        return
    except DatabaseError as exc:
        st.error(f"Could not connect to Supabase database: {exc}")
        st.stop()

    selected_page = render_sidebar(settings=settings, db=db, user_email=user_email)

    page_routes = {
        "Dashboard": lambda: render_dashboard(db=db),
        "Upload Documents": lambda: render_upload_page(settings=settings, db=db),
        "Document Library": lambda: render_document_library_page(db=db),
        "AI Document Assistant": lambda: render_chat_interface(settings=settings, db=db),
        "Document Summary": lambda: render_summary_page(settings=settings, db=db),
        "Generate Quiz": lambda: render_quiz_page(settings=settings, db=db),
        "Assessment Results": lambda: render_assessment_results_page(settings=settings, db=db),
        "Settings": lambda: render_settings_page(settings=settings, db=db),
    }

    handler = page_routes.get(selected_page, page_routes["Dashboard"])
    handler()


if __name__ == "__main__":
    main()
