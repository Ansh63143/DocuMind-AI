"""UI component package for DocuMind AI."""

from components.auth_ui import clear_auth_session, render_auth_page, store_auth_session
from components.chat_interface import render_chat_interface
from components.dashboard import render_dashboard
from components.document_viewer import (
    render_assessment_results_page,
    render_document_library_page,
    render_quiz_page,
    render_settings_page,
    render_summary_page,
    render_upload_page,
)
from components.flashcards import render_flashcards_page
from components.sidebar import NAV_PAGES, render_sidebar

__all__ = [
    "NAV_PAGES",
    "clear_auth_session",
    "render_auth_page",
    "store_auth_session",
    "render_sidebar",
    "render_dashboard",
    "render_chat_interface",
    "render_upload_page",
    "render_document_library_page",
    "render_summary_page",
    "render_flashcards_page",
    "render_quiz_page",
    "render_assessment_results_page",
    "render_settings_page",
]
