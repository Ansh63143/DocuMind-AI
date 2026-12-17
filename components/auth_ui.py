"""Authentication UI component (Sign In / Create Account) for DocuMind AI."""

import streamlit as st

from config.settings import Settings
from services.auth_service import AuthError, AuthService, AuthenticatedSession

AUTH_SESSION_KEYS: tuple[str, ...] = (
    "auth_user_id",
    "auth_user_email",
    "auth_access_token",
    "auth_refresh_token",
    "supabase_client",
    "supabase_client_token",
    "chat_session_id",
    "active_quiz_id",
    "active_quiz_doc_id",
    "latest_quiz_evaluation",
    "last_summary",
    "last_intel_report",
    "current_page",
)


def store_auth_session(auth_session: AuthenticatedSession) -> None:
    """Persist the authenticated user's session tokens inside Streamlit session_state."""
    st.session_state["auth_user_id"] = auth_session.user_id
    st.session_state["auth_user_email"] = auth_session.email
    st.session_state["auth_access_token"] = auth_session.access_token
    st.session_state["auth_refresh_token"] = auth_session.refresh_token
    st.session_state.pop("supabase_client", None)
    st.session_state.pop("supabase_client_token", None)


def clear_auth_session() -> None:
    """Clear all authentication tokens and per-user cached UI state."""
    for key in AUTH_SESSION_KEYS:
        st.session_state.pop(key, None)


def render_auth_page(settings: Settings) -> None:
    """Render the multi-user login and registration screen."""
    left_pad, center_col, right_pad = st.columns([1, 1.8, 1])

    with center_col:
        st.markdown(
            """
            <div class="dm-page-header" style="margin-top: 2rem;">
                <h1>DocuMind AI</h1>
                <p>Sign in or create an account to securely manage your private PDFs, RAG chats, summaries, and assessments.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not settings.has_supabase_config:
            st.error(
                "Supabase credentials are not configured yet. Add `SUPABASE_URL` and "
                "`SUPABASE_KEY` (your Publishable Key) to `.env` locally or to **App Settings → Secrets** "
                "on Streamlit Community Cloud, and run `database/schema.sql` in your Supabase SQL Editor."
            )
            return

        auth_service = AuthService(
            supabase_url=settings.supabase_url,
            supabase_key=settings.supabase_key,
        )

        tab_login, tab_signup = st.tabs(["🔐 Sign In", "📝 Create Account"])

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                login_email = st.text_input("Email", placeholder="you@example.com")
                login_password = st.text_input("Password", type="password", placeholder="Enter your password")
                submit_login = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submit_login:
                try:
                    session = auth_service.sign_in(login_email, login_password)
                    store_auth_session(session)
                    st.rerun()
                except AuthError as exc:
                    st.error(str(exc))

            with st.expander("Didn't receive your confirmation email?"):
                with st.form("resend_confirmation_form", clear_on_submit=False):
                    resend_email = st.text_input(
                        "Registered Email",
                        value=login_email,
                        placeholder="you@example.com",
                        key="resend_email_input",
                    )
                    submit_resend = st.form_submit_button("Resend Confirmation Email", use_container_width=True)

                if submit_resend:
                    try:
                        msg = auth_service.resend_confirmation_email(resend_email)
                        st.success(msg)
                    except AuthError as exc:
                        st.error(str(exc))

        with tab_signup:
            with st.form("signup_form", clear_on_submit=False):
                signup_email = st.text_input("Email", placeholder="you@example.com", key="signup_email")
                signup_password = st.text_input(
                    "Password (min 6 characters)",
                    type="password",
                    placeholder="Create a password",
                    key="signup_pw",
                )
                signup_confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter your password",
                    key="signup_pw_confirm",
                )
                submit_signup = st.form_submit_button("Create Account", type="primary", use_container_width=True)

            if submit_signup:
                if signup_password != signup_confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        session, message = auth_service.sign_up(signup_email, signup_password)
                        if session is not None:
                            store_auth_session(session)
                            st.rerun()
                        else:
                            st.success(message)
                    except AuthError as exc:
                        st.error(str(exc))
