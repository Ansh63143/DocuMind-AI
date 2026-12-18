"""Encrypted, signed browser cookie persistence for authenticated DocuMind AI sessions."""

import base64
from dataclasses import dataclass
import hashlib
import json
import logging
import time
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from services.auth_service import AuthenticatedSession, get_token_subject

logger = logging.getLogger("documind.session_cookie")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

AUTH_COOKIE_NAME = "dm_auth_session"
DEFAULT_SESSION_COOKIE_TTL_SECONDS = 12 * 3600  # 12 hours when Remember Me is unchecked
DEFAULT_REMEMBER_ME_TTL_DAYS = 7


@dataclass
class SessionCookiePayload:
    """Decrypted, validated persistent authentication payload."""

    user_id: str
    email: str
    access_token: str
    refresh_token: str
    remember_me: bool
    expires_at: int


def _derive_fernet_key(secret_material: str) -> bytes:
    """Derive a 32-byte URL-safe base64 Fernet key using HKDF-SHA256."""
    material = (secret_material or "").strip().encode("utf-8")
    if not material:
        raise ValueError("Secret material is required to initialize SessionCookieManager.")
    salt = hashlib.sha256(b"documind-ai:cookie-salt:v1").digest()
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=b"documind-auth-cookie-fernet-v1",
    )
    return base64.urlsafe_b64encode(hkdf.derive(material))


class SessionCookieManager:
    """Seals and unseals Supabase session tokens using Fernet authenticated encryption."""

    def __init__(
        self,
        secret_material: str,
        remember_me_ttl_days: int = DEFAULT_REMEMBER_ME_TTL_DAYS,
    ) -> None:
        self._fernet = Fernet(_derive_fernet_key(secret_material))
        self.remember_me_ttl_seconds = max(1, int(remember_me_ttl_days)) * 86400

    def seal(
        self,
        session: AuthenticatedSession,
        remember_me: bool = True,
        ttl_seconds: int | None = None,
    ) -> str:
        """
        Encrypt and authenticate an AuthenticatedSession for cookie storage.

        Never stores user passwords or plaintext tokens.
        """
        if not session.user_id or not session.access_token or not session.refresh_token:
            raise ValueError("Cannot seal an incomplete authentication session.")

        effective_ttl = (
            max(60, int(ttl_seconds))
            if ttl_seconds is not None
            else (self.remember_me_ttl_seconds if remember_me else DEFAULT_SESSION_COOKIE_TTL_SECONDS)
        )
        now = int(time.time())
        payload = {
            "v": 1,
            "uid": session.user_id,
            "email": session.email,
            "at": session.access_token,
            "rt": session.refresh_token,
            "rm": bool(remember_me),
            "iat": now,
            "exp": now + effective_ttl,
        }
        raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return self._fernet.encrypt(raw_bytes).decode("ascii")

    def unseal(self, cookie_value: str) -> SessionCookiePayload | None:
        """
        Decrypt, verify HMAC/TTL, and validate a sealed session cookie.

        Returns None on missing, tampered, expired, or mismatched payloads.
        """
        cleaned = (cookie_value or "").strip()
        if not cleaned:
            return None

        max_window = max(self.remember_me_ttl_seconds, DEFAULT_SESSION_COOKIE_TTL_SECONDS) + 300
        try:
            decrypted = self._fernet.decrypt(cleaned.encode("ascii"), ttl=max_window)
            data = json.loads(decrypted.decode("utf-8"))
        except (InvalidToken, UnicodeDecodeError, json.JSONDecodeError):
            logger.info("Rejected invalid or tampered session cookie.")
            return None
        except Exception:
            return None

        if not isinstance(data, dict) or data.get("v") != 1:
            return None

        uid = str(data.get("uid") or "").strip()
        email = str(data.get("email") or "").strip()
        at = str(data.get("at") or "").strip()
        rt = str(data.get("rt") or "").strip()
        remember_me = bool(data.get("rm", True))

        try:
            exp = int(data.get("exp", 0))
        except (TypeError, ValueError):
            return None

        if not uid or not at or not rt or time.time() >= exp:
            return None

        # Prevent cross-user token mismatch inside the cookie
        sub = get_token_subject(at)
        if sub and sub != uid:
            logger.warning("Rejected session cookie due to JWT subject mismatch.")
            return None

        return SessionCookiePayload(
            user_id=uid,
            email=email,
            access_token=at,
            refresh_token=rt,
            remember_me=remember_me,
            expires_at=exp,
        )


_COOKIE_SYNC_JS = """
export default function(component) {
    const { data } = component;
    if (!data || !data.action || !data.name) return;

    const isHttps = window.location.protocol === "https:";
    const secureFlag = isHttps ? "; Secure" : "";
    const baseAttrs = `; Path=/; SameSite=Lax${secureFlag}`;

    if (data.action === "set" && data.value) {
        const maxAgePart = (typeof data.maxAge === "number" && data.maxAge > 0)
            ? `; Max-Age=${Math.floor(data.maxAge)}`
            : "";
        document.cookie = `${encodeURIComponent(data.name)}=${encodeURIComponent(data.value)}${maxAgePart}${baseAttrs}`;
    } else if (data.action === "clear") {
        document.cookie = `${encodeURIComponent(data.name)}=; Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT${baseAttrs}`;
    }
}
"""


def read_browser_auth_cookie(cookie_name: str = AUTH_COOKIE_NAME) -> str:
    """Safely read the encrypted auth cookie from Streamlit's request context."""
    try:
        import streamlit as st

        cookies = getattr(getattr(st, "context", None), "cookies", None)
        if cookies is not None:
            raw = cookies.get(cookie_name, "")
            return str(raw or "").strip()
    except Exception:
        pass
    return ""


def sync_browser_auth_cookie(
    action: str,
    value: str = "",
    max_age_seconds: int | None = None,
    cookie_name: str = AUTH_COOKIE_NAME,
) -> None:
    """
    Emit a lightweight Streamlit v2 component call to write or clear the browser cookie.

    `action` must be 'set' or 'clear'. Silently no-ops outside an active Streamlit runtime.
    """
    if action not in ("set", "clear"):
        raise ValueError("Cookie sync action must be 'set' or 'clear'.")

    try:
        import streamlit as st

        cookie_component = st.components.v2.component(
            "documind_auth_cookie_sync",
            js=_COOKIE_SYNC_JS,
        )
        payload: dict[str, Any] = {
            "action": action,
            "name": cookie_name,
            "value": value if action == "set" else "",
            "maxAge": max_age_seconds if (action == "set" and max_age_seconds) else None,
        }
        cookie_component(data=payload, key=f"dm_cookie_sync_{action}")
    except Exception:
        # Outside active Streamlit runtime (e.g. direct unit calls)
        pass
