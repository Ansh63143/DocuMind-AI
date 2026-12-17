"""Main entry point for DocuMind AI Streamlit application."""

from pathlib import Path

import streamlit as st

from components import (
    render_assessment_results_page,
    render_chat_interface,
    render_dashboard,
    render_document_library_page,
    render_quiz_page,
    render_settings_page,
    render_sidebar,
    render_summary_page,
    render_upload_page,
)
from config.settings import get_settings
from database.db import DatabaseError, get_db_manager


def _load_custom_css(css_path: Path) -> None:
    """Inject custom CSS theme if the stylesheet exists."""
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def main() -> None:
    """Configure page, initialize SQLite, and route sidebar navigation."""
    st.set_page_config(
        page_title="DocuMind AI — Document Intelligence & Assessment",
        page_icon="📘",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    settings = get_settings()
    _load_custom_css(settings.base_dir / "assets" / "style.css")

    try:
        db = get_db_manager(settings.database_path)
    except DatabaseError as exc:
        st.error(f"Could not initialize application database: {exc}")
        st.stop()

    selected_page = render_sidebar(settings=settings, db=db)

    page_routes = {
        "Dashboard": lambda: render_dashboard(db=db),
        "Upload Documents": lambda: render_upload_page(settings=settings, db=db),
        "Document Library": lambda: render_document_library_page(db=db),
        "AI Document Assistant": lambda: render_chat_interface(settings=settings, db=db),
        "Document Summary": lambda: render_summary_page(settings=settings, db=db),
        "Generate Quiz": lambda: render_quiz_page(settings=settings, db=db),
        "Assessment Results": lambda: render_assessment_results_page(settings=settings, db=db),
        "Settings": lambda: render_settings_page(settings=settings, db=db),
    }

    handler = page_routes.get(selected_page, page_routes["Dashboard"])
    handler()


if __name__ == "__main__":
    main()
