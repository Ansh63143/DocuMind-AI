"""Supabase email/password authentication and session management service."""

import base64
from dataclasses import dataclass
import json
import logging
import re
import time

from supabase import Client, create_client

logger = logging.getLogger("documind.auth")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(Exception):
    """Raised when authentication or session validation fails."""


class AuthConnectionError(AuthError):
    """Raised when Supabase Auth cannot be reached due to a transient network/timeout issue."""


__all__ = [
    "AuthConnectionError",
    "AuthError",
    "AuthService",
    "AuthenticatedSession",
    "get_token_subject",
    "is_token_expired",
]


@dataclass
class AuthenticatedSession:
    """Represents a signed-in user's identity and JWT session tokens."""

    user_id: str
    email: str
    access_token: str
    refresh_token: str


def _decode_jwt_payload(access_token: str) -> dict:
    """Decode a JWT payload locally without network calls; returns {} if malformed."""
    if not access_token or access_token.count(".") != 2:
        return {}
    try:
        payload_b64 = access_token.split(".")[1]
        padding = "=" * (-len(payload_b64) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(payload_b64 + padding).decode("utf-8"))
        return decoded if isinstance(decoded, dict) else {}
    except Exception:
        return {}


def get_token_subject(access_token: str) -> str:
    """Return the JWT 'sub' (user ID) claim if present, else empty string."""
    payload = _decode_jwt_payload(access_token)
    return str(payload.get("sub") or "").strip()


def is_token_expired(access_token: str, leeway_seconds: int = 60) -> bool:
    """
    Check JWT expiration locally without making a network request.

    Returns True if the token is missing, malformed, or within leeway_seconds of expiry.
    """
    payload = _decode_jwt_payload(access_token)
    if not payload:
        return True
    try:
        exp = int(payload.get("exp", 0))
        return time.time() >= (exp - leeway_seconds)
    except Exception:
        return True


def _extract_auth_error_details(exc: Exception) -> tuple[str, int | None, str]:
    """Extract normalized error code, HTTP status, and lowercase message safely."""
    code = str(getattr(exc, "code", "") or "").lower()
    status = getattr(exc, "status", None)
    msg = str(getattr(exc, "message", "") or str(exc)).lower()
    return code, status, msg


class AuthService:
    """Handles Supabase Auth signup, login, logout, confirmation resend, and JWT hydration."""

    def __init__(
        self,
        supabase_url: str,
        supabase_key: str,
        redirect_url: str = "",
    ) -> None:
        self.supabase_url = (supabase_url or "").strip()
        self.supabase_key = (supabase_key or "").strip()
        self.redirect_url = (redirect_url or "").strip()

    def _ensure_configured(self) -> None:
        if (
            not self.supabase_url
            or not self.supabase_key
            or "your-project-id" in self.supabase_url
            or "your_key_here" in self.supabase_key
        ):
            raise AuthError(
                "Supabase is not configured. Set SUPABASE_URL and SUPABASE_KEY (Publishable Key) "
                "in .env or Streamlit Secrets."
            )

    def create_anon_client(self) -> Client:
        """Create an unauthenticated Supabase client using the Publishable Key."""
        self._ensure_configured()
        return create_client(self.supabase_url, self.supabase_key)

    def create_authenticated_client(self, access_token: str, refresh_token: str) -> Client:
        """
        Create a Supabase client hydrated with the user's JWT session.

        When the access token is still valid (verified locally via exp claim),
        applies the Bearer header without making an extra /auth/v1/user call.
        When expired or near expiry, uses set_session() to refresh tokens cleanly.
        """
        self._ensure_configured()
        if not access_token or not refresh_token:
            raise AuthError("Your session has expired. Please sign in again.")

        client = create_client(self.supabase_url, self.supabase_key)
        if not is_token_expired(access_token, leeway_seconds=60):
            client.options.headers["Authorization"] = f"Bearer {access_token}"
            client._postgrest = None
            client._storage = None
            return client

        try:
            client.auth.set_session(access_token, refresh_token)
            return client
        except Exception as exc:
            logger.warning("Failed to refresh Supabase session (%s)", type(exc).__name__)
            raise AuthError("Your session expired or is invalid. Please sign in again.") from exc

    def refresh_session_tokens(
        self,
        refresh_token: str,
        expected_user_id: str = "",
    ) -> AuthenticatedSession:
        """
        Rotate and refresh an expired Supabase access token using a valid refresh token.

        Verifies that the refreshed session matches expected_user_id if provided.
        """
        self._ensure_configured()
        cleaned_rt = (refresh_token or "").strip()
        if not cleaned_rt:
            raise AuthError("Your session has expired. Please sign in again.")

        client = self.create_anon_client()
        try:
            response = client.auth.refresh_session(cleaned_rt)
            user = getattr(response, "user", None)
            session = getattr(response, "session", None)
            if not user or not session or not getattr(session, "access_token", None):
                raise AuthError("Your session has expired. Please sign in again.")

            uid = str(user.id)
            if expected_user_id and uid != expected_user_id:
                logger.warning("Session user mismatch during token refresh")
                raise AuthError("Session identity mismatch. Please sign in again.")

            new_at = session.access_token
            new_rt = getattr(session, "refresh_token", None) or cleaned_rt
            logger.info("Refreshed Supabase session tokens (user=%s)", uid[:8])
            return AuthenticatedSession(
                user_id=uid,
                email=str(getattr(user, "email", "") or ""),
                access_token=new_at,
                refresh_token=new_rt,
            )
        except AuthError:
            raise
        except Exception as exc:
            code, status, msg = _extract_auth_error_details(exc)
            if isinstance(exc, (OSError, TimeoutError, ConnectionError)) or any(
                tok in msg for tok in ("timed out", "timeout", "connect", "getaddrinfo", "network")
            ):
                logger.warning("Transient network failure refreshing session (%s)", type(exc).__name__)
                raise AuthConnectionError(
                    "Unable to reach authentication server. Please check your connection and reload."
                ) from exc
            logger.warning("Refresh token rejected by Supabase (type=%s, code=%s, status=%s)", type(exc).__name__, code, status)
            raise AuthError("Your session has expired. Please sign in again.") from exc

    def restore_session(
        self,
        access_token: str,
        refresh_token: str,
        expected_user_id: str = "",
        expected_email: str = "",
    ) -> tuple[AuthenticatedSession, bool]:
        """
        Restore a persisted user session after browser refresh or temporary disconnection.

        Returns:
            (AuthenticatedSession, was_refreshed)
        """
        self._ensure_configured()
        cleaned_at = (access_token or "").strip()
        cleaned_rt = (refresh_token or "").strip()
        if not cleaned_at or not cleaned_rt:
            raise AuthError("Saved session is incomplete. Please sign in again.")

        token_sub = get_token_subject(cleaned_at)
        if expected_user_id and token_sub and token_sub != expected_user_id:
            raise AuthError("Session identity mismatch. Please sign in again.")

        if not is_token_expired(cleaned_at, leeway_seconds=60):
            client = self.create_anon_client()
            try:
                user_resp = client.auth.get_user(cleaned_at)
                user = getattr(user_resp, "user", None)
                if user and getattr(user, "id", None):
                    uid = str(user.id)
                    if expected_user_id and uid != expected_user_id:
                        raise AuthError("Session identity mismatch. Please sign in again.")
                    return (
                        AuthenticatedSession(
                            user_id=uid,
                            email=str(getattr(user, "email", "") or expected_email),
                            access_token=cleaned_at,
                            refresh_token=cleaned_rt,
                        ),
                        False,
                    )
            except AuthError:
                raise
            except Exception as exc:
                _, status, msg = _extract_auth_error_details(exc)
                # Explicit auth rejection -> try refresh token; transient network error -> still try refresh or fail cleanly
                logger.info(
                    "Access token validation via get_user failed (status=%s, msg=%s); attempting refresh",
                    status,
                    msg[:80],
                )

        refreshed = self.refresh_session_tokens(cleaned_rt, expected_user_id=expected_user_id)
        if not refreshed.email and expected_email:
            refreshed.email = expected_email
        return refreshed, True

    def sign_in(self, email: str, password: str) -> AuthenticatedSession:
        """Authenticate an existing user with email and password."""
        cleaned_email = (email or "").strip().lower()
        if not EMAIL_PATTERN.match(cleaned_email):
            raise AuthError("Please enter a valid email address.")
        if not password:
            raise AuthError("Please enter your password.")

        client = self.create_anon_client()
        try:
            response = client.auth.sign_in_with_password(
                {"email": cleaned_email, "password": password}
            )
            user = getattr(response, "user", None)
            session = getattr(response, "session", None)
            if not user or not session or not session.access_token:
                raise AuthError("Unable to sign in. Please verify your email and password.")
            logger.info("User signed in successfully (user=%s)", str(user.id)[:8])
            return AuthenticatedSession(
                user_id=str(user.id),
                email=str(user.email or cleaned_email),
                access_token=session.access_token,
                refresh_token=session.refresh_token or "",
            )
        except AuthError:
            raise
        except Exception as exc:
            code, status, msg = _extract_auth_error_details(exc)
            if "invalid login credentials" in msg or code == "invalid_credentials":
                raise AuthError("Invalid email or password.") from exc
            if "email not confirmed" in msg or code == "email_not_confirmed":
                raise AuthError(
                    "Your email is not confirmed yet. Check your inbox or use 'Resend Confirmation Email' below."
                ) from exc
            if status == 429 or "rate limit" in msg or "too many requests" in msg:
                raise AuthError("Too many login attempts. Please wait a moment and try again.") from exc
            logger.warning("Supabase sign-in failed (type=%s, code=%s, status=%s)", type(exc).__name__, code, status)
            raise AuthError("Sign-in failed. Please check your credentials and connection.") from exc

    def sign_up(self, email: str, password: str) -> tuple[AuthenticatedSession | None, str]:
        """
        Register a new user with email and password.

        Returns:
            (AuthenticatedSession, message) if immediately signed in, or
            (None, confirmation_message) if email verification is required.
        """
        cleaned_email = (email or "").strip().lower()
        if not EMAIL_PATTERN.match(cleaned_email):
            raise AuthError("Please enter a valid email address.")
        if not password or len(password) < 6:
            raise AuthError("Password must be at least 6 characters long.")

        client = self.create_anon_client()
        payload: dict[str, object] = {"email": cleaned_email, "password": password}
        if self.redirect_url:
            payload["options"] = {"email_redirect_to": self.redirect_url}

        try:
            response = client.auth.sign_up(payload)
            user = getattr(response, "user", None)
            session = getattr(response, "session", None)
            if user is None:
                raise AuthError("Could not create account. Please try again.")

            # When email confirmation is enabled and the email already exists,
            # Supabase returns a user object with an empty identities list.
            identities = getattr(user, "identities", None)
            if session is None and isinstance(identities, list) and len(identities) == 0:
                raise AuthError(
                    "An account with this email may already exist. Try signing in or resending your confirmation email."
                )

            if session and getattr(session, "access_token", None):
                auth_session = AuthenticatedSession(
                    user_id=str(user.id),
                    email=str(user.email or cleaned_email),
                    access_token=session.access_token,
                    refresh_token=session.refresh_token or "",
                )
                logger.info("New user registered and signed in (user=%s)", str(user.id)[:8])
                return auth_session, "Account created! You are now signed in."

            logger.info("New user registered awaiting email confirmation (user=%s)", str(user.id)[:8])
            return None, (
                "Account created! We sent a verification link to your email address. "
                "Please confirm your email, then sign in on the Sign In tab."
            )
        except AuthError:
            raise
        except Exception as exc:
            code, status, msg = _extract_auth_error_details(exc)
            logger.warning("Supabase sign-up failed (type=%s, code=%s, status=%s)", type(exc).__name__, code, status)

            if code == "over_email_send_rate_limit" or (status == 429 and "email" in msg):
                raise AuthError(
                    "Signup email limit reached on Supabase's default email server (HTTP 429). "
                    "Please wait before trying again, or configure a Custom SMTP provider in your Supabase Auth settings."
                ) from exc
            if status == 429 or "rate limit" in msg or "too many requests" in msg:
                raise AuthError("Too many signup attempts. Please wait a few minutes and try again.") from exc
            if code == "signup_disabled" or "signups not allowed" in msg:
                raise AuthError("New user registration is currently disabled in Supabase Auth settings.") from exc
            if code == "email_address_invalid" or "invalid email" in msg or "unable to validate email" in msg:
                raise AuthError("Please enter a valid, deliverable email address.") from exc
            if "already registered" in msg or "already exists" in msg or code == "user_already_exists":
                raise AuthError("An account with this email already exists. Please sign in instead.") from exc
            if "sending confirmation" in msg or "smtp" in msg or "mailer" in msg:
                raise AuthError(
                    "Account registration could not send the confirmation email (SMTP error). "
                    "Please verify your Supabase SMTP configuration or try again shortly."
                ) from exc
            if "password" in msg and ("weak" in msg or "short" in msg):
                raise AuthError("Please choose a stronger password (at least 6 characters).") from exc

            raise AuthError(
                f"Could not register account ({code or f'HTTP {status}' if status else 'Auth error'}). Please try again."
            ) from exc

    def resend_confirmation_email(self, email: str) -> str:
        """Resend the Supabase signup verification email for an unconfirmed account."""
        cleaned_email = (email or "").strip().lower()
        if not EMAIL_PATTERN.match(cleaned_email):
            raise AuthError("Please enter a valid email address to resend confirmation.")

        client = self.create_anon_client()
        payload: dict[str, object] = {"type": "signup", "email": cleaned_email}
        if self.redirect_url:
            payload["options"] = {"email_redirect_to": self.redirect_url}

        try:
            client.auth.resend(payload)
            return "Confirmation email sent! Please check your inbox and spam folder."
        except Exception as exc:
            code, status, msg = _extract_auth_error_details(exc)
            logger.warning("Resend confirmation failed (type=%s, code=%s, status=%s)", type(exc).__name__, code, status)
            if code == "over_email_send_rate_limit" or (status == 429 and "email" in msg):
                raise AuthError(
                    "Email sending limit reached on Supabase's default email server. "
                    "Please wait or configure Custom SMTP in Supabase."
                ) from exc
            if status == 429 or "rate limit" in msg or "too many requests" in msg or "security purposes" in msg:
                raise AuthError("Please wait briefly before requesting another confirmation email.") from exc
            raise AuthError("Unable to resend confirmation email right now. Please try again later.") from exc

    def sign_out(self, access_token: str, refresh_token: str) -> None:
        """Best-effort sign-out of the current Supabase session."""
        if not access_token or not refresh_token:
            return
        try:
            client = create_client(self.supabase_url, self.supabase_key)
            client.auth.set_session(access_token, refresh_token)
            client.auth.sign_out()
        except Exception:
            pass
