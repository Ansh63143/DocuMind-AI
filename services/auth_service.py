"""Supabase email/password authentication and session management service."""

import base64
from dataclasses import dataclass
import json
import logging
import re
import time

from supabase import Client, create_client

logger = logging.getLogger("documind.auth")

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(Exception):
    """Raised when authentication or session validation fails."""


@dataclass
class AuthenticatedSession:
    """Represents a signed-in user's identity and JWT session tokens."""

    user_id: str
    email: str
    access_token: str
    refresh_token: str


def is_token_expired(access_token: str, leeway_seconds: int = 60) -> bool:
    """
    Check JWT expiration locally without making a network request.

    Returns True if the token is missing, malformed, or within leeway_seconds of expiry.
    """
    if not access_token or access_token.count(".") != 2:
        return True
    try:
        payload_b64 = access_token.split(".")[1]
        padding = "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64 + padding).decode("utf-8"))
        exp = int(payload.get("exp", 0))
        return time.time() >= (exp - leeway_seconds)
    except Exception:
        return True


class AuthService:
    """Handles Supabase Auth signup, login, logout, confirmation resend, and JWT hydration."""

    def __init__(self, supabase_url: str, supabase_key: str) -> None:
        self.supabase_url = (supabase_url or "").strip()
        self.supabase_key = (supabase_key or "").strip()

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
            logger.warning("Failed to refresh Supabase session: %s", type(exc).__name__)
            raise AuthError("Your session expired or is invalid. Please sign in again.") from exc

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
            return AuthenticatedSession(
                user_id=str(user.id),
                email=str(user.email or cleaned_email),
                access_token=session.access_token,
                refresh_token=session.refresh_token or "",
            )
        except AuthError:
            raise
        except Exception as exc:
            msg = str(exc).lower()
            if "invalid login credentials" in msg or "invalid_credentials" in msg:
                raise AuthError("Invalid email or password.") from exc
            if "email not confirmed" in msg:
                raise AuthError(
                    "Please confirm your email address using the link sent by Supabase before signing in."
                ) from exc
            if "rate limit" in msg or "too many requests" in msg:
                raise AuthError("Too many login attempts. Please wait a moment and try again.") from exc
            logger.warning("Supabase sign-in failed (%s)", type(exc).__name__)
            raise AuthError("Sign-in failed. Please check your credentials and connection.") from exc

    def sign_up(self, email: str, password: str) -> tuple[AuthenticatedSession | None, str]:
        """
        Register a new user with email and password.

        Returns:
            (AuthenticatedSession, message) if immediately signed in, or
            (None, confirmation_message) if email verification is enabled in Supabase.
        """
        cleaned_email = (email or "").strip().lower()
        if not EMAIL_PATTERN.match(cleaned_email):
            raise AuthError("Please enter a valid email address.")
        if not password or len(password) < 6:
            raise AuthError("Password must be at least 6 characters long.")

        client = self.create_anon_client()
        try:
            response = client.auth.sign_up({"email": cleaned_email, "password": password})
            user = getattr(response, "user", None)
            session = getattr(response, "session", None)
            if user is None:
                raise AuthError("Could not create account. Please try again.")

            if session and getattr(session, "access_token", None):
                auth_session = AuthenticatedSession(
                    user_id=str(user.id),
                    email=str(user.email or cleaned_email),
                    access_token=session.access_token,
                    refresh_token=session.refresh_token or "",
                )
                return auth_session, "Account created! You are now signed in."

            return None, (
                "Account created! Please check your email inbox to confirm your address, "
                "then sign in on the Sign In tab."
            )
        except AuthError:
            raise
        except Exception as exc:
            msg = str(exc).lower()
            if "already registered" in msg or "already exists" in msg:
                raise AuthError("An account with this email already exists. Please sign in instead.") from exc
            if "password" in msg and ("weak" in msg or "short" in msg):
                raise AuthError("Please choose a stronger password (at least 6 characters).") from exc
            if "rate limit" in msg:
                raise AuthError("Too many signup attempts. Please wait a moment and try again.") from exc
            logger.warning("Supabase sign-up failed (%s)", type(exc).__name__)
            raise AuthError("Could not register account. Please try again.") from exc

    def resend_confirmation_email(self, email: str) -> str:
        """Resend the Supabase signup verification email for an unconfirmed account."""
        cleaned_email = (email or "").strip().lower()
        if not EMAIL_PATTERN.match(cleaned_email):
            raise AuthError("Please enter a valid email address to resend confirmation.")

        client = self.create_anon_client()
        try:
            client.auth.resend({"type": "signup", "email": cleaned_email})
            return "Confirmation email sent! Please check your inbox and spam folder."
        except Exception as exc:
            msg = str(exc).lower()
            if "rate limit" in msg or "too many requests" in msg or "security purposes" in msg:
                raise AuthError("Please wait briefly before requesting another confirmation email.") from exc
            logger.warning("Resend confirmation failed (%s)", type(exc).__name__)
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
