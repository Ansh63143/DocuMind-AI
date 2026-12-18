"""Encrypted, signed browser cookie persistence for authenticated DocuMind AI sessions."""

import base64
from dataclasses import dataclass
import hashlib
import json
import logging
import re
import time
from typing import Any
from urllib.parse import unquote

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
_SAFE_COOKIE_VALUE_RE = re.compile(r"^[A-Za-z0-9\-_=]+$")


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


def _normalize_cookie_value(raw_value: str) -> str:
    """Decode percent-encoded characters (e.g. %3D -> =) and strip surrounding quotes."""
    cleaned = (raw_value or "").strip()
    if not cleaned:
        return ""
    if "%" in cleaned:
        cleaned = unquote(cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    return cleaned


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
        cleaned = _normalize_cookie_value(cookie_value)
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
    const { data, setTriggerValue } = component;
    if (!data || !data.action || !data.name) return;

    const name = String(data.name);
    const isHttps = window.location.protocol === "https:";
    let isEmbedded = false;
    try {
        isEmbedded = window.self !== window.top;
    } catch (e) {
        isEmbedded = true;
    }

    const writeToDoc = (doc, cookieLine) => {
        try {
            doc.cookie = cookieLine;
        } catch (e) {
            // Ignore cross-origin parent access errors
        }
    };

    const hasCookie = (doc, expectedName) => {
        try {
            const entries = (doc.cookie || "").split(";");
            for (const item of entries) {
                const eqIdx = item.indexOf("=");
                if (eqIdx === -1) continue;
                const k = item.slice(0, eqIdx).trim();
                const v = item.slice(eqIdx + 1).trim();
                if (k === expectedName && v.length > 0) return true;
            }
        } catch (e) {}
        return false;
    };

    const syncTargets = (cookieLine) => {
        writeToDoc(document, cookieLine);
        if (isEmbedded) {
            try {
                if (window.parent && window.parent !== window) {
                    writeToDoc(window.parent.document, cookieLine);
                }
            } catch (e) {}
        }
    };

    if (data.action === "set" && data.value) {
        const val = String(data.value);
        const maxAgePart = (typeof data.maxAge === "number" && data.maxAge > 0)
            ? `; Max-Age=${Math.floor(data.maxAge)}`
            : "";

        // Embedded HTTPS apps (such as Streamlit Cloud iframes) require SameSite=None; Secure.
        const primaryAttrs = (isHttps && isEmbedded)
            ? "; Path=/; SameSite=None; Secure"
            : (isHttps ? "; Path=/; SameSite=Lax; Secure" : "; Path=/; SameSite=Lax");

        syncTargets(`${name}=${val}${maxAgePart}${primaryAttrs}`);

        // Fallback if SameSite=None was rejected by a browser policy
        if (!hasCookie(document, name) && isHttps) {
            syncTargets(`${name}=${val}${maxAgePart}; Path=/; SameSite=Lax; Secure`);
        }

        const verified = hasCookie(document, name);
        if (typeof setTriggerValue === "function") {
            setTriggerValue("synced", { action: "set", ok: verified });
        }
    } else if (data.action === "clear") {
        const expiry = "Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT; Path=/";
        syncTargets(`${name}=; ${expiry}; SameSite=Lax`);
        if (isHttps) {
            syncTargets(`${name}=; ${expiry}; SameSite=Lax; Secure`);
            syncTargets(`${name}=; ${expiry}; SameSite=None; Secure`);
        }
        if (typeof setTriggerValue === "function") {
            setTriggerValue("synced", { action: "clear", ok: !hasCookie(document, name) });
        }
    }
}
"""


def _build_iframe_cookie_fallback_html(
    action: str,
    cookie_name: str,
    value: str = "",
    max_age_seconds: int | None = None,
) -> str:
    """Build a lightweight inline script fallback for environments blocking blob: imports."""
    safe_name = json.dumps(cookie_name)
    safe_val = json.dumps(value)
    max_age_js = str(int(max_age_seconds)) if (max_age_seconds and max_age_seconds > 0) else "0"
    if action == "set":
        return f"""
        <script>
        (function() {{
            const name = {safe_name};
            const val = {safe_val};
            const maxAge = {max_age_js};
            const maxAgePart = maxAge > 0 ? "; Max-Age=" + maxAge : "";
            const isHttps = window.location.protocol === "https:";
            let isEmbedded = false;
            try {{ isEmbedded = window.self !== window.top; }} catch (e) {{ isEmbedded = true; }}
            const attrs = (isHttps && isEmbedded)
                ? "; Path=/; SameSite=None; Secure"
                : (isHttps ? "; Path=/; SameSite=Lax; Secure" : "; Path=/; SameSite=Lax");
            const line = name + "=" + val + maxAgePart + attrs;
            try {{ if (window.parent && window.parent.document) window.parent.document.cookie = line; }} catch (e) {{}}
            try {{ document.cookie = line; }} catch (e) {{}}
        }})();
        </script>
        """
    return f"""
    <script>
    (function() {{
        const name = {safe_name};
        const isHttps = window.location.protocol === "https:";
        const exp = "Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT; Path=/";
        const targets = [document];
        try {{ if (window.parent && window.parent.document) targets.push(window.parent.document); }} catch (e) {{}}
        for (const doc of targets) {{
            try {{ doc.cookie = name + "=; " + exp + "; SameSite=Lax"; }} catch (e) {{}}
            if (isHttps) {{
                try {{ doc.cookie = name + "=; " + exp + "; SameSite=Lax; Secure"; }} catch (e) {{}}
                try {{ doc.cookie = name + "=; " + exp + "; SameSite=None; Secure"; }} catch (e) {{}}
            }}
        }}
    }})();
    </script>
    """


def read_browser_auth_cookie(cookie_name: str = AUTH_COOKIE_NAME) -> str:
    """Safely read and URL-decode the encrypted auth cookie from Streamlit's request context."""
    try:
        import streamlit as st

        cookies = getattr(getattr(st, "context", None), "cookies", None)
        if cookies is not None:
            raw = cookies.get(cookie_name, "")
            return _normalize_cookie_value(str(raw or ""))
    except Exception:
        pass
    return ""


def sync_browser_auth_cookie(
    action: str,
    value: str = "",
    max_age_seconds: int | None = None,
    cookie_name: str = AUTH_COOKIE_NAME,
    on_synced: Any = None,
    use_iframe_fallback: bool = False,
) -> Any:
    """
    Emit a Streamlit v2 component call (with optional inline iframe fallback) to write or
    clear the browser cookie.

    `action` must be 'set' or 'clear'. Silently no-ops outside an active Streamlit runtime.
    """
    if action not in ("set", "clear"):
        raise ValueError("Cookie sync action must be 'set' or 'clear'.")
    if action == "set" and value and not _SAFE_COOKIE_VALUE_RE.match(value):
        raise ValueError("Cookie value contains unsupported characters.")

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
        kwargs: dict[str, Any] = {
            "data": payload,
            "key": f"dm_cookie_sync_{action}",
        }
        if callable(on_synced):
            kwargs["on_synced_change"] = on_synced
        result = cookie_component(**kwargs)

        if use_iframe_fallback:
            import streamlit.components.v1 as components_v1

            components_v1.html(
                _build_iframe_cookie_fallback_html(
                    action=action,
                    cookie_name=cookie_name,
                    value=value,
                    max_age_seconds=max_age_seconds,
                ),
                height=0,
            )
        return result
    except Exception:
        # Outside active Streamlit runtime (e.g. direct unit calls)
        return None
