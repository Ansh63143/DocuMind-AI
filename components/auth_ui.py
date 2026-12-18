"""Public SaaS landing page and authentication UI (Sign In / Create Account) for DocuMind AI."""

import streamlit as st

from config.settings import Settings
from services.auth_service import AuthError, AuthService, AuthenticatedSession
from services.session_persistence import sync_browser_auth_cookie

AUTH_SESSION_KEYS: tuple[str, ...] = (
    "auth_user_id",
    "auth_user_email",
    "auth_access_token",
    "auth_refresh_token",
    "auth_remember_me",
    "supabase_client",
    "supabase_client_token",
    "chat_session_id",
    "chat_selected_doc_ids",
    "chat_suggested_followups",
    "rag_embedding_cache",
    "active_quiz_id",
    "active_quiz_doc_id",
    "latest_quiz_evaluation",
    "last_summary",
    "last_intel_report",
    "active_flashcard_set_id",
    "fc_pending_active_set_id",
    "fc_active_set_selector",
    "fc_order_set_id",
    "fc_card_order",
    "fc_card_index",
    "fc_pending_revision_only",
    "fc_revision_toggle",
    "fc_pending_view",
    "fc_view",
    "fc_rename_target_id",
    "current_page",
)


def store_auth_session(
    auth_session: AuthenticatedSession,
    remember_me: bool = True,
    sync_cookie: bool = True,
) -> None:
    """Persist the authenticated user's session tokens inside Streamlit session_state."""
    # Clear any prior user's cached state before hydrating the new identity
    clear_auth_session(clear_cookie=False)
    st.session_state["auth_user_id"] = auth_session.user_id
    st.session_state["auth_user_email"] = auth_session.email
    st.session_state["auth_access_token"] = auth_session.access_token
    st.session_state["auth_refresh_token"] = auth_session.refresh_token
    st.session_state["auth_remember_me"] = bool(remember_me)
    st.session_state.pop("_suppress_cookie_restore", None)
    st.session_state.pop("_auth_cookie_confirmed", None)
    st.session_state.pop("_auth_cookie_write_attempts", None)
    if sync_cookie:
        st.session_state["_auth_cookie_action"] = "set"


def clear_auth_session(clear_cookie: bool = False) -> None:
    """Clear all authentication tokens and per-user cached UI state."""
    uid = st.session_state.get("auth_user_id", "")
    if uid:
        try:
            from services.embedding_service import get_process_embedding_cache

            get_process_embedding_cache().clear_user(uid)
        except Exception:
            pass
    for key in AUTH_SESSION_KEYS:
        st.session_state.pop(key, None)
    st.session_state.pop("_auth_cookie_confirmed", None)
    st.session_state.pop("_auth_cookie_write_attempts", None)
    if clear_cookie:
        st.session_state["_auth_cookie_action"] = "clear"
        st.session_state["_suppress_cookie_restore"] = True


def _render_public_landing_sections() -> None:
    """Render SEO-friendly SaaS workflow, capabilities, and security overview sections."""
    st.markdown(
        """
        <div class="dm-section-heading">
            <h2>How DocuMind AI Works</h2>
            <p>A grounded Retrieval-Augmented Generation (RAG) workflow built for accuracy and privacy.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    step1, step2, step3 = st.columns(3)
    steps = [
        (
            step1,
            "1️⃣",
            "Upload Private PDFs",
            "PDFs are validated, stored in your private Supabase Storage bucket, and split into page-preserving chunks.",
        ),
        (
            step2,
            "2️⃣",
            "Retrieve Relevant Context",
            "TF-IDF vectorization and cosine similarity pinpoint exact supporting passages with page references.",
        ),
        (
            step3,
            "3️⃣",
            "Ask, Summarize & Assess",
            "Google Gemini answers strictly from retrieved document context and generates structured summaries and MCQs.",
        ),
    ]
    for col, icon, title, desc in steps:
        with col:
            st.markdown(
                f"""
                <div class="dm-feature-card">
                    <div class="dm-feature-icon">{icon}</div>
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="dm-section-heading">
            <h2>Enterprise-Grade Features</h2>
            <p>Everything needed to understand dense manuals, research papers, and study guides.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    row1 = st.columns(3)
    row2 = st.columns(3)
    features = [
        (
            row1[0],
            "💬",
            "Grounded AI Assistant",
            "Ask natural-language questions and inspect retrieved excerpts alongside page citations.",
        ),
        (
            row1[1],
            "📝",
            "6 Intelligent Summary Modes",
            "Generate Short, Detailed, Bullet-Point, Key Concepts, Key Definitions, or Chapter-wise summaries.",
        ),
        (
            row1[2],
            "🎯",
            "MCQ Quiz & Python Grading",
            "Create 5, 10, or 15 Easy/Medium/Hard quizzes evaluated deterministically in Python.",
        ),
        (
            row2[0],
            "🧠",
            "Document Intelligence Profile",
            "Inspect main topics, key terminology tables, estimated complexity, and study recommendations.",
        ),
        (
            row2[1],
            "🔒",
            "Row Level Security Isolation",
            "Every user account is isolated at the PostgreSQL and Storage layer using Supabase Auth JWTs.",
        ),
        (
            row2[2],
            "📊",
            "Live Learning Analytics",
            "Track processed pages, indexed RAG chunks, question activity, and quiz score trends.",
        ),
    ]
    for col, icon, title, desc in features:
        with col:
            st.markdown(
                f"""
                <div class="dm-feature-card" style="margin-bottom: 0.9rem;">
                    <div class="dm-feature-icon">{icon}</div>
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="dm-footer">
            <span><strong>DocuMind AI</strong> — AI-Powered Document Intelligence &amp; Assessment System</span>
            <span>Secured with Supabase Auth, PostgreSQL RLS &amp; Private Storage • Powered by Google Gemini</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _on_cookie_cleared() -> None:
    """Mark cookie clear confirmed when browser reports completion."""
    st.session_state.pop("_auth_cookie_action", None)


def render_auth_page(settings: Settings) -> None:
    """Render the public SaaS landing page paired with Sign In / Create Account."""
    if st.session_state.get("_auth_cookie_action") == "clear":
        sync_browser_auth_cookie(
            "clear",
            on_synced=_on_cookie_cleared,
            use_iframe_fallback=True,
        )
        st.session_state.pop("_auth_cookie_action", None)

    # Top brand bar
    st.markdown(
        """
        <div class="dm-navbar">
            <div style="display:flex; align-items:center; gap:0.75rem;">
                <div class="dm-brand-icon">DM</div>
                <div>
                    <div class="dm-brand-title">DocuMind AI</div>
                    <div class="dm-brand-sub">AI-Powered Document Intelligence &amp; Assessment Platform</div>
                </div>
            </div>
            <div class="dm-nav-pill">RAG-Grounded • Supabase RLS Isolated • Gemini Powered</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hero_col, auth_col = st.columns([1.25, 1], gap="large")

    with hero_col:
        st.markdown(
            """
            <div class="dm-hero">
                <div class="dm-hero-kicker">Document Intelligence Platform</div>
                <h1>Turn Complex PDFs into Grounded Answers, Summaries &amp; Quizzes</h1>
                <p class="dm-hero-lead">
                    DocuMind AI combines TF-IDF Retrieval-Augmented Generation (RAG) with Google Gemini
                    and private Supabase workspaces so your answers stay strictly grounded in your uploaded documents.
                </p>
                <ul class="dm-hero-list">
                    <li><span class="dm-check">✓</span> Page-cited answers with expandable source excerpts</li>
                    <li><span class="dm-check">✓</span> 6 structured summary formats including Chapter-wise &amp; Definitions</li>
                    <li><span class="dm-check">✓</span> Automated MCQ quizzes with deterministic Python scoring</li>
                    <li><span class="dm-check">✓</span> Private per-user PDF storage and PostgreSQL Row Level Security</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with auth_col:
        st.markdown(
            """
            <div class="dm-card" style="margin-bottom: 0.75rem;">
                <div class="dm-card-title">Access Your Private Workspace</div>
                <div style="font-size:0.86rem; color:#475569;">
                    Sign in to an existing account or register with email verification.
                </div>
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
            _render_public_landing_sections()
            return

        auth_service = AuthService(
            supabase_url=settings.supabase_url,
            supabase_key=settings.supabase_key,
            redirect_url=settings.auth_redirect_url,
        )

        tab_login, tab_signup = st.tabs(["🔐 Sign In", "📝 Create Account"])

        restore_notice = st.session_state.pop("_auth_restore_notice", "")
        if restore_notice:
            st.info(restore_notice)

        with tab_login:
            with st.form("login_form", clear_on_submit=False):
                login_email = st.text_input("Email Address", placeholder="you@example.com")
                login_password = st.text_input("Password", type="password", placeholder="Enter your password")
                remember_me = st.checkbox(
                    "Remember me on this browser (7 days)",
                    value=True,
                    help="Keeps your encrypted session across browser refreshes and restarts until sign out.",
                )
                submit_login = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submit_login:
                with st.spinner("Signing in securely..."):
                    try:
                        session = auth_service.sign_in(login_email, login_password)
                        store_auth_session(session, remember_me=remember_me, sync_cookie=True)
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))

            with st.expander("Need a new confirmation email?"):
                st.caption("If you registered recently and haven't confirmed your email yet, enter your address below.")
                with st.form("resend_confirmation_form", clear_on_submit=False):
                    resend_email = st.text_input(
                        "Registered Email",
                        value=login_email,
                        placeholder="you@example.com",
                        key="resend_email_input",
                    )
                    submit_resend = st.form_submit_button("Resend Confirmation Email", use_container_width=True)

                if submit_resend:
                    with st.spinner("Requesting confirmation email..."):
                        try:
                            msg = auth_service.resend_confirmation_email(resend_email)
                            st.success(msg)
                        except AuthError as exc:
                            st.error(str(exc))

        with tab_signup:
            with st.form("signup_form", clear_on_submit=False):
                signup_email = st.text_input("Work or Personal Email", placeholder="you@example.com", key="signup_email")
                signup_password = st.text_input(
                    "Password (minimum 6 characters)",
                    type="password",
                    placeholder="Create a strong password",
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
                    with st.spinner("Creating your private account..."):
                        try:
                            session, message = auth_service.sign_up(signup_email, signup_password)
                            if session is not None:
                                store_auth_session(session, remember_me=True, sync_cookie=True)
                                st.rerun()
                            else:
                                st.success(message)
                        except AuthError as exc:
                            st.error(str(exc))

    _render_public_landing_sections()
