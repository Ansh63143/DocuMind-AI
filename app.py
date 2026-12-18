"""Main entry point for DocuMind AI multi-user Streamlit application."""

import importlib
from pathlib import Path
import sys

import streamlit as st

import services.auth_service as _auth_service_mod

if not hasattr(_auth_service_mod, "AuthConnectionError"):
    _auth_service_mod = importlib.reload(_auth_service_mod)
    if "services.session_persistence" in sys.modules:
        importlib.reload(sys.modules["services.session_persistence"])

from components import (
    clear_auth_session,
    render_assessment_results_page,
    render_auth_page,
    render_chat_interface,
    render_dashboard,
    render_document_library_page,
    render_flashcards_page,
    render_quiz_page,
    render_settings_page,
    render_sidebar,
    render_summary_page,
    render_upload_page,
    store_auth_session,
)
from config.settings import Settings, get_settings
from database.db import DatabaseError
from database.supabase_db import SupabaseDatabaseManager
from services.auth_service import (
    AuthConnectionError,
    AuthError,
    AuthService,
    AuthenticatedSession,
    is_token_expired,
)
from services.session_persistence import (
    SessionCookieManager,
    read_browser_auth_cookie,
    sync_browser_auth_cookie,
)


def _load_custom_css(css_path: Path) -> None:
    """Inject custom CSS theme if the stylesheet exists."""
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def _inject_seo_and_privacy_tags(is_authenticated: bool) -> None:
    """
    Configure descriptive metadata for the public landing page and prevent
    search indexing of authenticated private workspaces.
    """
    if is_authenticated:
        st.markdown(
            '<meta name="robots" content="noindex, nofollow">',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <meta name="description" content="DocuMind AI — Upload PDFs, ask grounded RAG questions with page citations, generate 6 summary formats, and take AI-generated quizzes secured with Supabase RLS.">
            <meta name="robots" content="index, follow">
            <meta property="og:title" content="DocuMind AI — AI-Powered Document Intelligence & Assessment">
            <meta property="og:description" content="Turn complex PDFs into page-cited RAG answers, structured summaries, and assessments with per-user Supabase isolation.">
            <meta property="og:type" content="website">
            <meta property="og:url" content="https://documind-aipowered.streamlit.app/">
            """,
            unsafe_allow_html=True,
        )


def _try_restore_persisted_session(settings: Settings) -> bool:
    """
    Attempt to restore an authenticated Supabase session from an encrypted browser cookie
    after a browser refresh or temporary disconnection.
    """
    if st.session_state.pop("_suppress_cookie_restore", False):
        return False

    raw_cookie = read_browser_auth_cookie()
    if not raw_cookie:
        return False

    cookie_mgr = SessionCookieManager(
        secret_material=settings.effective_session_secret,
        remember_me_ttl_days=settings.session_ttl_days,
    )
    sealed = cookie_mgr.unseal(raw_cookie)
    if sealed is None:
        st.session_state["_auth_cookie_action"] = "clear"
        st.session_state["_auth_restore_notice"] = (
            "Your saved session expired or was invalid. Please sign in again."
        )
        return False

    auth_service = AuthService(
        supabase_url=settings.supabase_url,
        supabase_key=settings.supabase_key,
        redirect_url=settings.auth_redirect_url,
    )
    try:
        restored, was_refreshed = auth_service.restore_session(
            access_token=sealed.access_token,
            refresh_token=sealed.refresh_token,
            expected_user_id=sealed.user_id,
            expected_email=sealed.email,
        )
        store_auth_session(
            restored,
            remember_me=sealed.remember_me,
            sync_cookie=was_refreshed,
        )
        return True
    except AuthConnectionError as exc:
        st.session_state["_auth_restore_notice"] = str(exc)
        return False
    except AuthError:
        clear_auth_session(clear_cookie=True)
        st.session_state["_auth_restore_notice"] = (
            "Your saved session expired. Please sign in again."
        )
        return False


def _on_auth_cookie_synced() -> None:
    """Callback triggered when browser JS confirms encrypted cookie persistence."""
    st.session_state["_auth_cookie_confirmed"] = True
    st.session_state.pop("_auth_cookie_action", None)
    st.session_state.pop("_auth_cookie_write_attempts", None)


def _flush_pending_auth_cookie_write(settings: Settings) -> None:
    """Persist encrypted auth cookie to browser when newly signed in or tokens rotated."""
    if st.session_state.get("_auth_cookie_action") != "set":
        return

    if st.session_state.get("_auth_cookie_confirmed"):
        st.session_state.pop("_auth_cookie_action", None)
        return

    uid = st.session_state.get("auth_user_id", "")
    email = st.session_state.get("auth_user_email", "")
    at = st.session_state.get("auth_access_token", "")
    rt = st.session_state.get("auth_refresh_token", "")
    remember_me = bool(st.session_state.get("auth_remember_me", True))

    if not uid or not at or not rt:
        st.session_state.pop("_auth_cookie_action", None)
        return

    cookie_mgr = SessionCookieManager(
        secret_material=settings.effective_session_secret,
        remember_me_ttl_days=settings.session_ttl_days,
    )
    sealed_val = cookie_mgr.seal(
        AuthenticatedSession(
            user_id=uid,
            email=email,
            access_token=at,
            refresh_token=rt,
        ),
        remember_me=remember_me,
    )

    # If the browser already sent this exact cookie in request headers, sync is complete
    if read_browser_auth_cookie() == sealed_val:
        st.session_state["_auth_cookie_confirmed"] = True
        st.session_state.pop("_auth_cookie_action", None)
        st.session_state.pop("_auth_cookie_write_attempts", None)
        return

    attempts = int(st.session_state.get("_auth_cookie_write_attempts", 0)) + 1
    st.session_state["_auth_cookie_write_attempts"] = attempts

    max_age = cookie_mgr.remember_me_ttl_seconds if remember_me else None
    sync_browser_auth_cookie(
        "set",
        value=sealed_val,
        max_age_seconds=max_age,
        on_synced=_on_auth_cookie_synced,
        use_iframe_fallback=True,
    )
    if attempts >= 3:
        st.session_state.pop("_auth_cookie_action", None)


def main() -> None:
    """Configure page, enforce Supabase authentication, and route navigation."""
    st.set_page_config(
        page_title="DocuMind AI — AI-Powered Document Intelligence & Assessment",
        page_icon="📘",
        layout="wide",
        initial_sidebar_state="auto",
        menu_items=None,
    )

    settings = get_settings()
    _load_custom_css(settings.base_dir / "assets" / "style.css")

    if not settings.has_supabase_config:
        _inject_seo_and_privacy_tags(is_authenticated=False)
        render_auth_page(settings)
        return

    user_id = st.session_state.get("auth_user_id", "")
    user_email = st.session_state.get("auth_user_email", "")
    access_token = st.session_state.get("auth_access_token", "")
    refresh_token = st.session_state.get("auth_refresh_token", "")

    if not user_id or not access_token or not refresh_token:
        if _try_restore_persisted_session(settings):
            user_id = st.session_state.get("auth_user_id", "")
            user_email = st.session_state.get("auth_user_email", "")
            access_token = st.session_state.get("auth_access_token", "")
            refresh_token = st.session_state.get("auth_refresh_token", "")
        else:
            _inject_seo_and_privacy_tags(is_authenticated=False)
            render_auth_page(settings)
            return

    _inject_seo_and_privacy_tags(is_authenticated=True)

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
                redirect_url=settings.auth_redirect_url,
            )
            client = auth_service.create_authenticated_client(access_token, refresh_token)

            try:
                current_session = client.auth.get_session()
                if current_session and getattr(current_session, "access_token", None):
                    new_at = current_session.access_token
                    new_rt = getattr(current_session, "refresh_token", None) or refresh_token
                    if new_at != access_token or new_rt != refresh_token:
                        st.session_state["_auth_cookie_action"] = "set"
                    access_token = new_at
                    refresh_token = new_rt
                    st.session_state["auth_access_token"] = access_token
                    st.session_state["auth_refresh_token"] = refresh_token
            except Exception:
                pass

            st.session_state["supabase_client"] = client
            st.session_state["supabase_client_token"] = access_token

        _flush_pending_auth_cookie_write(settings)

        db = SupabaseDatabaseManager(
            client=client,
            user_id=user_id,
            bucket_name=settings.supabase_bucket,
        )
    except AuthError as exc:
        clear_auth_session(clear_cookie=True)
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
        "AI Flashcards": lambda: render_flashcards_page(settings=settings, db=db),
        "Generate Quiz": lambda: render_quiz_page(settings=settings, db=db),
        "Assessment Results": lambda: render_assessment_results_page(settings=settings, db=db),
        "Settings": lambda: render_settings_page(settings=settings, db=db),
    }

    handler = page_routes.get(selected_page, page_routes["Dashboard"])
    handler()


if __name__ == "__main__":
    main()
