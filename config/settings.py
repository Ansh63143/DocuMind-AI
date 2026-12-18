"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

# Resolve project root directory dynamically (DocuMind-AI/)
BASE_DIR: Path = Path(__file__).resolve().parent.parent


def _load_env_file() -> None:
    """
    Load variables from the project-root .env file into os.environ.

    Non-empty values in .env always refresh os.environ so edits to .env
    take effect on Streamlit reruns even if an earlier run cached an empty value.
    """
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return

    load_dotenv(dotenv_path=env_path, override=False, encoding="utf-8-sig")
    for key, value in dotenv_values(dotenv_path=env_path, encoding="utf-8-sig").items():
        if value is not None and value.strip():
            os.environ[key] = value.strip()


_load_env_file()


def _get_env_or_secret(name: str, default: str = "") -> str:
    """
    Read a config value from OS environment variables (.env) first,
    falling back to Streamlit secrets (st.secrets) for Streamlit Community Cloud.
    """
    env_val = os.getenv(name, "").strip()
    if env_val:
        return env_val

    try:
        import streamlit as st

        secret_val = st.secrets.get(name, "")
        if secret_val is not None:
            cleaned = str(secret_val).strip()
            if cleaned:
                return cleaned
    except Exception:
        # Secrets file may not exist in local/CLI/pytest runs
        pass

    return default


def _parse_int(env_name: str, default: int, minimum: int = 1) -> int:
    """Safely parse an integer environment variable or secret with a fallback."""
    raw_value = _get_env_or_secret(env_name, "")
    if not raw_value:
        return default
    try:
        parsed = int(raw_value)
        return max(parsed, minimum)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    app_name: str
    base_dir: Path
    gemini_api_key: str
    gemini_model: str
    database_path: Path
    uploads_dir: Path
    max_upload_mb: int
    chunk_size: int
    chunk_overlap: int
    top_k_chunks: int
    gemini_timeout_seconds: int = 30
    gemini_max_retries: int = 2
    gemini_embedding_model: str = "gemini-embedding-001"
    supabase_url: str = ""
    supabase_key: str = ""
    supabase_bucket: str = "documents-private"
    auth_redirect_url: str = "https://documind-aipowered.streamlit.app/"
    session_secret_key: str = ""
    session_ttl_days: int = 7

    @property
    def effective_session_secret(self) -> str:
        """Return server-side entropy used for encrypting persistent session cookies."""
        if self.session_secret_key.strip():
            return self.session_secret_key.strip()
        parts = [
            self.gemini_api_key.strip() if self.has_api_key else "",
            self.supabase_url.strip(),
            self.supabase_key.strip(),
        ]
        return "|".join(p for p in parts if p) or "documind-local-ephemeral-fallback"

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed PDF file size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def has_api_key(self) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_api_key_here"

    @property
    def has_supabase_config(self) -> bool:
        """Return True if non-placeholder Supabase URL and Publishable Key are configured."""
        url = self.supabase_url.strip()
        key = self.supabase_key.strip()
        return (
            bool(url)
            and bool(key)
            and "your-project-id" not in url
            and "your_key_here" not in key
        )


def get_settings() -> Settings:
    """Build and return the current Settings instance."""
    _load_env_file()

    db_rel_or_abs = Path(_get_env_or_secret("DATABASE_PATH", "database/documind.db"))
    database_path = db_rel_or_abs if db_rel_or_abs.is_absolute() else BASE_DIR / db_rel_or_abs

    uploads_dir = BASE_DIR / "uploads"

    chunk_size = _parse_int("CHUNK_SIZE", default=800, minimum=100)
    chunk_overlap = _parse_int("CHUNK_OVERLAP", default=120, minimum=0)
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    return Settings(
        app_name="DocuMind AI",
        base_dir=BASE_DIR,
        gemini_api_key=_get_env_or_secret("GEMINI_API_KEY", ""),
        gemini_model=_get_env_or_secret("GEMINI_MODEL", "gemini-3.8-flash"),
        database_path=database_path,
        uploads_dir=uploads_dir,
        max_upload_mb=_parse_int("MAX_UPLOAD_MB", default=15, minimum=1),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k_chunks=_parse_int("TOP_K_CHUNKS", default=4, minimum=1),
        gemini_timeout_seconds=_parse_int("GEMINI_TIMEOUT_SECONDS", default=30, minimum=5),
        gemini_max_retries=min(_parse_int("GEMINI_MAX_RETRIES", default=2, minimum=0), 2),
        gemini_embedding_model=_get_env_or_secret("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001") or "gemini-embedding-001",
        supabase_url=_get_env_or_secret("SUPABASE_URL", ""),
        supabase_key=_get_env_or_secret("SUPABASE_KEY", ""),
        supabase_bucket=_get_env_or_secret("SUPABASE_BUCKET", "documents-private") or "documents-private",
        auth_redirect_url=_get_env_or_secret("AUTH_REDIRECT_URL", "https://documind-aipowered.streamlit.app/"),
        session_secret_key=_get_env_or_secret("SESSION_SECRET_KEY", ""),
        session_ttl_days=_parse_int("SESSION_TTL_DAYS", default=7, minimum=1),
    )
