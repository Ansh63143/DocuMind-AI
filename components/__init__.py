"""UI component package for DocuMind AI with lazy PEP 562 exports."""

import importlib
from typing import Any

_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "clear_auth_session": ("components.auth_ui", "clear_auth_session"),
    "render_auth_page": ("components.auth_ui", "render_auth_page"),
    "store_auth_session": ("components.auth_ui", "store_auth_session"),
    "render_chat_interface": ("components.chat_interface", "render_chat_interface"),
    "render_dashboard": ("components.dashboard", "render_dashboard"),
    "render_assessment_results_page": ("components.document_viewer", "render_assessment_results_page"),
    "render_document_library_page": ("components.document_viewer", "render_document_library_page"),
    "render_quiz_page": ("components.document_viewer", "render_quiz_page"),
    "render_settings_page": ("components.document_viewer", "render_settings_page"),
    "render_summary_page": ("components.document_viewer", "render_summary_page"),
    "render_upload_page": ("components.document_viewer", "render_upload_page"),
    "render_flashcards_page": ("components.flashcards", "render_flashcards_page"),
    "NAV_PAGES": ("components.sidebar", "NAV_PAGES"),
    "render_sidebar": ("components.sidebar", "render_sidebar"),
}

_SUBMODULES: frozenset[str] = frozenset(
    {
        "auth_ui",
        "chat_interface",
        "dashboard",
        "document_viewer",
        "flashcards",
        "sidebar",
    }
)

__all__ = list(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MAP:
        module_name, attr_name = _EXPORT_MAP[name]
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))
