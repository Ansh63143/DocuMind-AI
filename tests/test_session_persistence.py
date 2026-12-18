"""Tests for encrypted persistent authentication, token refresh, logout, and session isolation."""

import base64
import json
from pathlib import Path
import time
from types import SimpleNamespace
import uuid

import pytest

import app as app_module
from config.settings import Settings
from services.auth_service import (
    AuthConnectionError,
    AuthError,
    AuthService,
    AuthenticatedSession,
    get_token_subject,
)
from services.session_persistence import (
    AUTH_COOKIE_NAME,
    SessionCookieManager,
    _COOKIE_SYNC_JS,
    _normalize_cookie_value,
    read_browser_auth_cookie,
    sync_browser_auth_cookie,
)


def _make_jwt(sub: str, exp_offset_seconds: int) -> str:
    """Create a syntactically valid unsigned test JWT with sub and exp claims."""
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(
        json.dumps({"sub": sub, "exp": int(time.time()) + exp_offset_seconds}).encode()
    ).decode().rstrip("=")
    return f"{header}.{payload}.test_sig"


def _make_test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_name="DocuMind AI",
        base_dir=tmp_path,
        gemini_api_key="test-gemini-key",
        gemini_model="gemini-3.8-flash",
        database_path=tmp_path / "test.db",
        uploads_dir=tmp_path / "uploads",
        max_upload_mb=15,
        chunk_size=800,
        chunk_overlap=120,
        top_k_chunks=4,
        supabase_url="https://example.supabase.co",
        supabase_key="sb_publishable_test_key",
        session_secret_key="super-strong-test-session-secret-key-32bytes!",
        session_ttl_days=7,
    )


def test_cookie_seal_unseal_encryption_and_tamper_protection() -> None:
    """Verify cookies are encrypted/authenticated, hide tokens, and reject tampering or wrong keys."""
    uid = str(uuid.uuid4())
    at = _make_jwt(uid, 3600)
    rt = "refresh-token-secret-xyz"
    sess = AuthenticatedSession(
        user_id=uid,
        email="alice@example.com",
        access_token=at,
        refresh_token=rt,
    )

    mgr = SessionCookieManager(secret_material="test-secret-material-1", remember_me_ttl_days=7)
    sealed = mgr.seal(sess, remember_me=True)

    # Must not contain plaintext tokens, email, or user_id
    assert at not in sealed
    assert rt not in sealed
    assert "alice@example.com" not in sealed
    assert uid not in sealed

    unsealed = mgr.unseal(sealed)
    assert unsealed is not None
    assert unsealed.user_id == uid
    assert unsealed.email == "alice@example.com"
    assert unsealed.access_token == at
    assert unsealed.refresh_token == rt
    assert unsealed.remember_me is True

    # Tampered cookie rejected
    tampered = sealed[:-4] + ("AAAA" if not sealed.endswith("AAAA") else "BBBB")
    assert mgr.unseal(tampered) is None

    # Different key rejected
    other_mgr = SessionCookieManager(secret_material="different-secret-material", remember_me_ttl_days=7)
    assert other_mgr.unseal(sealed) is None


def test_cookie_rejects_expired_payload_and_subject_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify expired cookies and mismatched JWT sub claims are rejected."""
    uid = str(uuid.uuid4())
    other_uid = str(uuid.uuid4())
    mgr = SessionCookieManager(secret_material="test-secret-material-2", remember_me_ttl_days=7)

    # Expired TTL: seal at t0 with 60s TTL, unseal at t0 + 120s
    t0 = 1_800_000_000
    monkeypatch.setattr("services.session_persistence.time.time", lambda: t0)
    sess = AuthenticatedSession(
        user_id=uid,
        email="bob@example.com",
        access_token=_make_jwt(uid, 3600),
        refresh_token="rt-1",
    )
    short_cookie = mgr.seal(sess, remember_me=True, ttl_seconds=60)
    assert mgr.unseal(short_cookie) is not None

    monkeypatch.setattr("services.session_persistence.time.time", lambda: t0 + 120)
    assert mgr.unseal(short_cookie) is None

    # JWT subject != session user_id
    mismatched_sess = AuthenticatedSession(
        user_id=uid,
        email="bob@example.com",
        access_token=_make_jwt(other_uid, 3600),
        refresh_token="rt-2",
    )
    mismatched_cookie = mgr.seal(mismatched_sess, remember_me=True)
    assert mgr.unseal(mismatched_cookie) is None


def test_auth_service_restore_session_valid_and_expired_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify valid tokens restore without refresh, while expired access tokens rotate via refresh_token."""
    uid = str(uuid.uuid4())
    auth = AuthService("https://example.supabase.co", "sb_publishable_test")

    valid_at = _make_jwt(uid, 3600)
    assert get_token_subject(valid_at) == uid

    class _FakeAuthClientValid:
        def __init__(self) -> None:
            self.auth = SimpleNamespace(
                get_user=lambda jwt: SimpleNamespace(user=SimpleNamespace(id=uid, email="u@example.com"))
            )

    monkeypatch.setattr(auth, "create_anon_client", lambda: _FakeAuthClientValid())
    restored, refreshed = auth.restore_session(valid_at, "rt-old", expected_user_id=uid)
    assert refreshed is False
    assert restored.user_id == uid
    assert restored.access_token == valid_at

    # Expired access token -> uses refresh_session and returns rotated tokens
    expired_at = _make_jwt(uid, -120)
    rotated_at = _make_jwt(uid, 3600)

    class _FakeAuthClientRefresh:
        def __init__(self) -> None:
            self.auth = SimpleNamespace(
                refresh_session=lambda rt: SimpleNamespace(
                    user=SimpleNamespace(id=uid, email="u@example.com"),
                    session=SimpleNamespace(access_token=rotated_at, refresh_token="rt-rotated"),
                )
            )

    monkeypatch.setattr(auth, "create_anon_client", lambda: _FakeAuthClientRefresh())
    restored_2, refreshed_2 = auth.restore_session(expired_at, "rt-old", expected_user_id=uid)
    assert refreshed_2 is True
    assert restored_2.access_token == rotated_at
    assert restored_2.refresh_token == "rt-rotated"

    # Cross-user mismatch fails immediately
    with pytest.raises(AuthError, match="mismatch"):
        auth.restore_session(valid_at, "rt-old", expected_user_id=str(uuid.uuid4()))

    # Invalid/expired refresh token raises AuthError
    class _FakeAuthClientExpiredRT:
        def __init__(self) -> None:
            def _fail(_rt: str):
                raise RuntimeError("Invalid Refresh Token: Already Used")

            self.auth = SimpleNamespace(refresh_session=_fail)

    monkeypatch.setattr(auth, "create_anon_client", lambda: _FakeAuthClientExpiredRT())
    with pytest.raises(AuthError, match="expired"):
        auth.restore_session(expired_at, "rt-bad", expected_user_id=uid)


def test_app_session_restoration_after_browser_refresh_logout_and_user_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate full Streamlit session_state wipe on browser refresh, token rotation, logout, and user switch."""
    import streamlit as st
    from components.auth_ui import clear_auth_session, store_auth_session

    fake_state: dict = {}
    monkeypatch.setattr(st, "session_state", fake_state)

    settings = _make_test_settings(tmp_path)
    uid_a = str(uuid.uuid4())
    uid_b = str(uuid.uuid4())

    expired_at_a = _make_jwt(uid_a, -30)
    fresh_at_a = _make_jwt(uid_a, 3600)

    cookie_mgr = SessionCookieManager(
        secret_material=settings.effective_session_secret,
        remember_me_ttl_days=settings.session_ttl_days,
    )
    sealed_a = cookie_mgr.seal(
        AuthenticatedSession(
            user_id=uid_a,
            email="usera@example.com",
            access_token=expired_at_a,
            refresh_token="rt-a-1",
        ),
        remember_me=True,
    )

    monkeypatch.setattr(app_module, "read_browser_auth_cookie", lambda: sealed_a)
    monkeypatch.setattr(
        AuthService,
        "restore_session",
        lambda self, access_token, refresh_token, expected_user_id="", expected_email="": (
            AuthenticatedSession(
                user_id=uid_a,
                email="usera@example.com",
                access_token=fresh_at_a,
                refresh_token="rt-a-2",
            ),
            True,
        ),
    )

    # Browser refresh: session_state is empty -> restored from encrypted cookie & rotated
    assert app_module._try_restore_persisted_session(settings) is True
    assert fake_state["auth_user_id"] == uid_a
    assert fake_state["auth_access_token"] == fresh_at_a
    assert fake_state["auth_refresh_token"] == "rt-a-2"
    assert fake_state.get("_auth_cookie_action") == "set"

    # Populate User A workspace state
    fake_state["active_quiz_id"] = "quiz-user-a"
    fake_state["active_flashcard_set_id"] = "fc-user-a"
    fake_state["chat_session_id"] = "chat-user-a"

    # Explicit logout clears state, suppresses stale cookie re-read, and schedules cookie clear
    clear_auth_session(clear_cookie=True)
    assert "auth_user_id" not in fake_state
    assert "active_quiz_id" not in fake_state
    assert "active_flashcard_set_id" not in fake_state
    assert fake_state.get("_auth_cookie_action") == "clear"
    assert app_module._try_restore_persisted_session(settings) is False

    # User B logs in -> User A's keys cannot leak
    fake_state["active_quiz_id"] = "stale-quiz"
    store_auth_session(
        AuthenticatedSession(
            user_id=uid_b,
            email="userb@example.com",
            access_token=_make_jwt(uid_b, 3600),
            refresh_token="rt-b-1",
        ),
        remember_me=False,
        sync_cookie=True,
    )
    assert fake_state["auth_user_id"] == uid_b
    assert fake_state["auth_remember_me"] is False
    assert "stale-quiz" not in fake_state


def test_auth_ui_remember_me_login_with_streamlit_apptest(tmp_path: Path) -> None:
    """Verify login form renders Remember Me and persists session on Sign In via AppTest."""
    from streamlit.testing.v1 import AppTest

    documind_root = str(Path(__file__).resolve().parent.parent)
    uid = str(uuid.uuid4())
    jwt_at = _make_jwt(uid, 3600)
    script_path = tmp_path / "auth_ui_harness.py"
    script_path.write_text(
        f"""
import sys
sys.path.insert(0, r"{documind_root}")
from pathlib import Path
from unittest.mock import patch
from config.settings import Settings
from components.auth_ui import render_auth_page
from services.auth_service import AuthenticatedSession

settings = Settings(
    app_name="DocuMind AI",
    base_dir=Path(r"{documind_root}"),
    gemini_api_key="dummy-key",
    gemini_model="gemini-3.8-flash",
    database_path=Path(r"{tmp_path / 'db.sqlite'}"),
    uploads_dir=Path(r"{tmp_path}"),
    max_upload_mb=15,
    chunk_size=800,
    chunk_overlap=120,
    top_k_chunks=4,
    supabase_url="https://example.supabase.co",
    supabase_key="sb_publishable_test",
)
with patch(
    "services.auth_service.AuthService.sign_in",
    return_value=AuthenticatedSession(
        user_id="{uid}",
        email="alice@example.com",
        access_token="{jwt_at}",
        refresh_token="rt-alice",
    ),
):
    render_auth_page(settings)
""",
        encoding="utf-8",
    )

    at = AppTest.from_file(str(script_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.checkbox) >= 1
    assert at.checkbox[0].value is True

    at.text_input[0].set_value("alice@example.com")
    at.text_input[1].set_value("Password123!")
    sign_in_btn = next(b for b in at.button if b.label == "Sign In")
    sign_in_btn.click().run()
    assert not at.exception
    assert at.session_state["auth_user_id"] == uid
    assert at.session_state["auth_remember_me"] is True
    assert at.session_state["_auth_cookie_action"] == "set"


def test_percent_encoded_cookie_normalization_and_iframe_samesite() -> None:
    """Verify Starlette-style %3D cookie values unseal cleanly and JS handles iframe SameSite."""
    uid = str(uuid.uuid4())
    mgr = SessionCookieManager(secret_material="test-secret-material-3", remember_me_ttl_days=7)
    sess = AuthenticatedSession(
        user_id=uid,
        email="carol@example.com",
        access_token=_make_jwt(uid, 3600),
        refresh_token="rt-carol",
    )
    sealed = mgr.seal(sess, remember_me=True)
    # Simulate Starlette cookie_parser receiving percent-encoded '=' (%3D) and quotes
    percent_encoded = '"' + sealed.replace("=", "%3D") + '"'
    assert _normalize_cookie_value(percent_encoded) == sealed

    unsealed = mgr.unseal(percent_encoded)
    assert unsealed is not None
    assert unsealed.user_id == uid
    assert unsealed.email == "carol@example.com"

    # Verify JS handles embedded HTTPS (SameSite=None; Secure) and avoids encodeURIComponent on token value
    assert "SameSite=None; Secure" in _COOKIE_SYNC_JS
    assert "encodeURIComponent(data.value)" not in _COOKIE_SYNC_JS
    assert 'setTriggerValue("synced"' in _COOKIE_SYNC_JS


def test_read_browser_auth_cookie_decodes_st_context_cookies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify read_browser_auth_cookie reads and URL-decodes from st.context.cookies."""
    import streamlit as st

    fake_ctx = SimpleNamespace(cookies={AUTH_COOKIE_NAME: "gAAAAAB_test%3D%3D"})
    monkeypatch.setattr(st, "context", fake_ctx, raising=False)
    assert read_browser_auth_cookie() == "gAAAAAB_test=="


def test_transient_connection_error_does_not_clear_valid_cookie(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify temporary disconnection during restore does not wipe a valid saved cookie."""
    import streamlit as st

    fake_state: dict = {}
    monkeypatch.setattr(st, "session_state", fake_state)
    settings = _make_test_settings(tmp_path)

    uid = str(uuid.uuid4())
    mgr = SessionCookieManager(
        secret_material=settings.effective_session_secret,
        remember_me_ttl_days=settings.session_ttl_days,
    )
    sealed = mgr.seal(
        AuthenticatedSession(
            user_id=uid,
            email="dave@example.com",
            access_token=_make_jwt(uid, 3600),
            refresh_token="rt-dave",
        ),
        remember_me=True,
    )
    monkeypatch.setattr(app_module, "read_browser_auth_cookie", lambda: sealed)

    def _raise_conn(*_args, **_kwargs):
        raise AuthConnectionError("Temporary network outage")

    monkeypatch.setattr(AuthService, "restore_session", _raise_conn)
    assert app_module._try_restore_persisted_session(settings) is False
    assert fake_state.get("_auth_cookie_action") != "clear"
    assert "Temporary network outage" in fake_state.get("_auth_restore_notice", "")


def test_cookie_write_sync_runs_in_streamlit_apptest(tmp_path: Path) -> None:
    """Verify sync_browser_auth_cookie executes cleanly inside Streamlit AppTest across reruns."""
    from streamlit.testing.v1 import AppTest

    documind_root = str(Path(__file__).resolve().parent.parent)
    uid = str(uuid.uuid4())
    jwt_at = _make_jwt(uid, 3600)
    script_path = tmp_path / "cookie_sync_harness.py"
    script_path.write_text(
        f"""
import sys
sys.path.insert(0, r"{documind_root}")
import streamlit as st
from services.auth_service import AuthenticatedSession
from services.session_persistence import SessionCookieManager, sync_browser_auth_cookie

mgr = SessionCookieManager(secret_material="apptest-cookie-secret", remember_me_ttl_days=7)
sealed = mgr.seal(
    AuthenticatedSession(
        user_id="{uid}",
        email="sync@example.com",
        access_token="{jwt_at}",
        refresh_token="rt-sync",
    ),
    remember_me=True,
)
sync_browser_auth_cookie("set", value=sealed, max_age_seconds=604800, use_iframe_fallback=True)
st.write("ok")
""",
        encoding="utf-8",
    )
    at = AppTest.from_file(str(script_path), default_timeout=15)
    at.run()
    assert not at.exception
    at.run()
    assert not at.exception


def test_auth_connection_error_import_inheritance_and_stale_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm AuthConnectionError imports cleanly, inherits AuthError, and handles stale hot-reloads."""
    import importlib
    import types

    from services import AuthConnectionError as PackageAuthConnectionError
    from services.auth_service import AuthConnectionError, AuthError

    assert AuthConnectionError is PackageAuthConnectionError
    assert issubclass(AuthConnectionError, AuthError)
    assert issubclass(AuthConnectionError, Exception)

    # Verify transient network failure in refresh_session_tokens raises AuthConnectionError
    auth = AuthService("https://example.supabase.co", "sb_publishable_test")

    class _TimeoutClient:
        def __init__(self) -> None:
            def _raise_timeout(_rt: str):
                raise TimeoutError("timed out connecting to Supabase")

            self.auth = SimpleNamespace(refresh_session=_raise_timeout)

    monkeypatch.setattr(auth, "create_anon_client", lambda: _TimeoutClient())
    with pytest.raises(AuthConnectionError, match="Unable to reach authentication server"):
        auth.refresh_session_tokens("rt-valid")

    # Simulate stale pre-update services.auth_service in sys.modules missing AuthConnectionError
    import sys

    real_mod = sys.modules["services.auth_service"]
    stale_mod = types.ModuleType("services.auth_service")
    stale_mod.__file__ = real_mod.__file__
    stale_mod.__spec__ = real_mod.__spec__
    stale_mod.AuthError = AuthError  # type: ignore[attr-defined]
    stale_mod.AuthService = AuthService  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "services.auth_service", stale_mod)

    reloaded = importlib.reload(sys.modules["services.auth_service"])
    assert hasattr(reloaded, "AuthConnectionError")
    assert issubclass(reloaded.AuthConnectionError, reloaded.AuthError)
