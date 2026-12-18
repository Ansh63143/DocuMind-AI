"""AI Flashcards generator, interactive 3D study studio, study summary, and library UI."""

import html
import random
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from config.settings import Settings
from database.db import DatabaseError
from database.models import FlashcardRecord
from database.supabase_db import SupabaseDatabaseManager
from services.flashcard_service import (
    FLASHCARD_COUNTS,
    FLASHCARD_DIFFICULTIES,
    FlashcardService,
    compute_flashcard_summary,
)
from services.gemini_service import GeminiError, GeminiService

_STATUS_META: dict[str, tuple[str, str, str]] = {
    "known": ("Known", "#ECFDF5", "#065F46"),
    "revision": ("Need Revision", "#FFFBEB", "#92400E"),
    "unreviewed": ("Not Reviewed", "#F1F5F9", "#475569"),
}


def _render_flip_card_widget(
    card: FlashcardRecord,
    card_pos: int,
    total_cards: int,
    difficulty: str,
) -> None:
    """Render an interactive, smooth 3D click-to-flip flashcard via an isolated HTML component."""
    status_label, status_bg, status_fg = _STATUS_META.get(
        card.status, _STATUS_META["unreviewed"]
    )
    escaped_q = html.escape(card.question).replace("\n", "<br>")
    escaped_a = html.escape(card.answer).replace("\n", "<br>")
    escaped_diff = html.escape(difficulty)
    escaped_status = html.escape(status_label)
    page_badge = (
        f'<span class="fc-pill fc-pill-page">Page {int(card.source_page)}</span>'
        if card.source_page
        else ""
    )

    card_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: transparent;
            padding: 6px 4px 12px 4px;
            color: #0F172A;
        }}
        .fc-scene {{
            width: 100%;
            max-width: 820px;
            height: 310px;
            margin: 0 auto;
            perspective: 1400px;
        }}
        .fc-card {{
            width: 100%;
            height: 100%;
            position: relative;
            transform-style: preserve-3d;
            transition: transform 0.6s cubic-bezier(0.22, 1, 0.36, 1);
            cursor: pointer;
            outline: none;
        }}
        .fc-card.is-flipped {{
            transform: rotateY(180deg);
        }}
        .fc-face {{
            position: absolute;
            inset: 0;
            backface-visibility: hidden;
            -webkit-backface-visibility: hidden;
            border-radius: 18px;
            padding: 22px 28px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 12px 28px -8px rgba(15, 23, 42, 0.10), 0 4px 12px -4px rgba(30, 58, 138, 0.06);
            border: 1px solid #E2E8F0;
            user-select: text;
        }}
        .fc-front {{
            background: linear-gradient(155deg, #FFFFFF 0%, #F8FAFC 65%, #EFF6FF 100%);
            border-top: 4px solid #1E3A8A;
        }}
        .fc-back {{
            background: linear-gradient(155deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            border: 1px solid #1E40AF;
            transform: rotateY(180deg);
        }}
        .fc-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .fc-badges {{
            display: flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
        }}
        .fc-pill {{
            display: inline-flex;
            align-items: center;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }}
        .fc-pill-side {{
            background: #DBEAFE;
            color: #1E3A8A;
        }}
        .fc-back .fc-pill-side {{
            background: rgba(255, 255, 255, 0.16);
            color: #E0F2FE;
        }}
        .fc-pill-diff {{
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #CBD5E1;
        }}
        .fc-back .fc-pill-diff {{
            background: rgba(255, 255, 255, 0.12);
            color: #E2E8F0;
            border-color: rgba(255, 255, 255, 0.22);
        }}
        .fc-pill-page {{
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
        }}
        .fc-back .fc-pill-page {{
            background: rgba(96, 165, 250, 0.22);
            color: #DBEAFE;
            border-color: rgba(147, 197, 253, 0.35);
        }}
        .fc-pill-status {{
            background: {status_bg};
            color: {status_fg};
            border: 1px solid rgba(15, 23, 42, 0.08);
        }}
        .fc-counter {{
            font-size: 0.78rem;
            font-weight: 700;
            color: #64748B;
        }}
        .fc-back .fc-counter {{
            color: #CBD5E1;
        }}
        .fc-body {{
            flex: 1;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            overflow-y: auto;
            padding: 14px 6px;
        }}
        .fc-question {{
            font-size: clamp(1.05rem, 2.2vw, 1.32rem);
            font-weight: 700;
            line-height: 1.48;
            color: #0F172A;
        }}
        .fc-answer {{
            font-size: clamp(0.98rem, 1.9vw, 1.16rem);
            font-weight: 500;
            line-height: 1.58;
            color: #F8FAFC;
        }}
        .fc-hint {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            padding-top: 6px;
            border-top: 1px dashed #CBD5E1;
        }}
        .fc-back .fc-hint {{
            color: #BFDBFE;
            border-top-color: rgba(255, 255, 255, 0.2);
        }}
        @media (max-width: 600px) {{
            .fc-scene {{
                height: 330px;
            }}
            .fc-face {{
                padding: 16px 18px;
            }}
        }}
    </style>
    </head>
    <body>
        <div class="fc-scene">
            <div
                class="fc-card"
                id="flashcard-{html.escape(card.id)}"
                role="button"
                tabindex="0"
                aria-label="Flashcard: click or press Space to flip"
            >
                <div class="fc-face fc-front">
                    <div class="fc-top">
                        <div class="fc-badges">
                            <span class="fc-pill fc-pill-side">Question</span>
                            <span class="fc-pill fc-pill-diff">{escaped_diff}</span>
                            <span class="fc-pill fc-pill-status">{escaped_status}</span>
                            {page_badge}
                        </div>
                        <span class="fc-counter">Card {card_pos} of {total_cards}</span>
                    </div>
                    <div class="fc-body">
                        <div class="fc-question">{escaped_q}</div>
                    </div>
                    <div class="fc-hint">
                        <span>Click card or press Space to reveal answer</span>
                    </div>
                </div>
                <div class="fc-face fc-back">
                    <div class="fc-top">
                        <div class="fc-badges">
                            <span class="fc-pill fc-pill-side">Answer</span>
                            <span class="fc-pill fc-pill-diff">{escaped_diff}</span>
                            {page_badge}
                        </div>
                        <span class="fc-counter">Card {card_pos} of {total_cards}</span>
                    </div>
                    <div class="fc-body">
                        <div class="fc-answer">{escaped_a}</div>
                    </div>
                    <div class="fc-hint">
                        <span>Click card or press Space to view question</span>
                    </div>
                </div>
            </div>
        </div>
        <script>
            (function() {{
                const card = document.getElementById("flashcard-{html.escape(card.id)}");
                if (!card) return;
                const toggle = () => card.classList.toggle("is-flipped");
                card.addEventListener("click", toggle);
                card.addEventListener("keydown", function(e) {{
                    if (e.code === "Space" || e.key === "Enter") {{
                        e.preventDefault();
                        toggle();
                    }}
                }});
            }})();
        </script>
    </body>
    </html>
    """
    components.html(card_html, height=345, scrolling=False)


def _sync_study_order(set_id: str, cards: list[FlashcardRecord]) -> list[str]:
    """Maintain a valid ordered list of card IDs for the active flashcard set."""
    stored_set_id = st.session_state.get("fc_order_set_id")
    card_ids = [c.id for c in cards]
    stored_order: list[str] = st.session_state.get("fc_card_order", [])

    if stored_set_id != set_id or set(stored_order) != set(card_ids):
        st.session_state["fc_order_set_id"] = set_id
        st.session_state["fc_card_order"] = list(card_ids)
        st.session_state["fc_card_index"] = 0
        return list(card_ids)
    return stored_order


def _activate_flashcard_set(set_id: str, card_ids: list[str]) -> None:
    """Load a flashcard set into Study Studio and reset deck position."""
    st.session_state["active_flashcard_set_id"] = set_id
    st.session_state["fc_pending_active_set_id"] = set_id
    st.session_state["fc_order_set_id"] = set_id
    st.session_state["fc_card_order"] = list(card_ids)
    st.session_state["fc_card_index"] = 0
    st.session_state["fc_pending_revision_only"] = False
    st.session_state["fc_pending_view"] = "Study Studio"


def _render_study_summary(cards: list[FlashcardRecord]) -> None:
    """Render the Study Summary panel with counts, completion percentage, and progress bar."""
    summary = compute_flashcard_summary(cards)

    st.subheader("Study Summary")
    s1, s2, s3, s4 = st.columns(4)
    summary_items = [
        (s1, "Total Cards", str(summary.total_cards), "In this deck"),
        (s2, "Cards Known", str(summary.known_count), f"{summary.mastery_percentage:.1f}% mastery"),
        (s3, "Need Revision", str(summary.revision_count), f"{summary.unreviewed_count} not reviewed"),
        (
            s4,
            "Completion",
            f"{summary.completion_percentage:.1f}%",
            f"{summary.known_count + summary.revision_count}/{summary.total_cards} studied",
        ),
    ]
    for col, label, value, sub in summary_items:
        with col:
            st.markdown(
                f"""
                <div class="dm-metric-card">
                    <div class="dm-metric-label">{html.escape(label)}</div>
                    <div class="dm-metric-value">{html.escape(value)}</div>
                    <div class="dm-metric-sub">{html.escape(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
    st.progress(
        min(max(summary.completion_percentage / 100.0, 0.0), 1.0),
        text=(
            f"Study Progress: {summary.completion_percentage:.1f}% completed  •  "
            f"{summary.known_count} Known  •  {summary.revision_count} Need Revision  •  "
            f"{summary.unreviewed_count} Remaining"
        ),
    )


def _render_generate_section(settings: Settings, db: Any) -> None:
    """Render the PDF selector and Gemini AI Flashcards generator form."""
    documents = db.list_documents()
    if not documents:
        st.info("Upload a PDF document first from **Upload Documents** to generate AI flashcards.")
        return

    if not settings.has_api_key:
        st.warning(
            "Gemini API key is missing. Add `GEMINI_API_KEY` to `.env` or Streamlit Secrets to generate flashcards."
        )

    doc_map = {doc.id: doc for doc in documents}

    c1, c2, c3 = st.columns([2.2, 1, 1])
    with c1:
        selected_doc_id = st.selectbox(
            "Select PDF Document",
            options=[d.id for d in documents],
            format_func=lambda did: f"{doc_map[did].original_name} ({doc_map[did].page_count} pages)",
            key="fc_doc_select",
        )
    with c2:
        num_cards = st.selectbox(
            "Number of Flashcards",
            options=list(FLASHCARD_COUNTS),
            index=1,
            key="fc_num_cards",
        )
    with c3:
        difficulty = st.selectbox(
            "Difficulty",
            options=list(FLASHCARD_DIFFICULTIES),
            index=1,
            key="fc_difficulty",
        )

    custom_title = st.text_input(
        "Flashcard Set Title (Optional)",
        placeholder="Leave blank to auto-name from the document and difficulty...",
        key="fc_custom_title",
    )

    if st.button("✨ Generate AI Flashcards", type="primary", width="stretch"):
        doc = doc_map[selected_doc_id]
        chunks = db.get_chunks_for_document(selected_doc_id)
        with st.spinner(f"Generating {num_cards} {difficulty} flashcards from {doc.original_name}..."):
            try:
                gemini = GeminiService(
                    api_key=settings.gemini_api_key,
                    model=settings.gemini_model,
                    timeout_seconds=settings.gemini_timeout_seconds,
                    max_retries=settings.gemini_max_retries,
                )
                service = FlashcardService(gemini_service=gemini)
                user_id = db.user_id if isinstance(db, SupabaseDatabaseManager) else ""
                flashcard_set, cards = service.generate_flashcards(
                    document_id=doc.id,
                    document_name=doc.original_name,
                    chunks=chunks,
                    num_cards=num_cards,
                    difficulty=difficulty,
                    set_title=custom_title,
                    max_page=doc.page_count,
                    user_id=user_id,
                )
                db.save_flashcard_set(flashcard_set, cards)
                _activate_flashcard_set(flashcard_set.id, [c.id for c in cards])
                st.success(f"Created and saved **{flashcard_set.title}** ({len(cards)} flashcards)!")
                st.rerun()
            except (GeminiError, ValueError, DatabaseError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("Unable to generate flashcards right now. Please try again.")


def _render_study_studio(db: Any) -> None:
    """Render the single-card interactive flashcard study studio and study summary."""
    sets = db.list_flashcard_sets()

    if not sets:
        st.info("No saved flashcard sets yet. Generate a flashcard set to start studying!")
        return

    set_map = {s["id"]: s for s in sets}
    pending_set_id = st.session_state.pop("fc_pending_active_set_id", None)
    if pending_set_id and pending_set_id in set_map:
        st.session_state["fc_active_set_selector"] = pending_set_id
        st.session_state["active_flashcard_set_id"] = pending_set_id
    elif st.session_state.get("fc_active_set_selector") not in set_map:
        fallback_id = st.session_state.get("active_flashcard_set_id")
        st.session_state["fc_active_set_selector"] = fallback_id if fallback_id in set_map else sets[0]["id"]

    # Quick deck switcher
    active_set_id = st.selectbox(
        "Active Flashcard Set",
        options=[s["id"] for s in sets],
        format_func=lambda sid: (
            f"{set_map[sid]['title']} ({set_map[sid]['card_count']} cards • "
            f"{set_map[sid]['completion_percentage']:.0f}% studied)"
        ),
        key="fc_active_set_selector",
    )
    prev_active_id = st.session_state.get("active_flashcard_set_id")
    if prev_active_id != active_set_id:
        st.session_state["active_flashcard_set_id"] = active_set_id
        st.session_state["fc_card_index"] = 0
        st.session_state["fc_pending_revision_only"] = False

    active_meta = set_map[active_set_id]
    all_cards = db.get_flashcards_for_set(active_set_id)
    if not all_cards:
        st.warning("This flashcard set has no cards.")
        return

    ordered_ids = _sync_study_order(active_set_id, all_cards)
    card_by_id = {c.id: c for c in all_cards}
    ordered_cards = [card_by_id[cid] for cid in ordered_ids if cid in card_by_id]

    pending_rev = st.session_state.pop("fc_pending_revision_only", None)
    if pending_rev is not None:
        st.session_state["fc_revision_toggle"] = bool(pending_rev)
    elif "fc_revision_toggle" not in st.session_state:
        st.session_state["fc_revision_toggle"] = False

    # Top controls: filter revision-only, shuffle, reset progress
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.6, 1, 1])
    with ctrl_col1:
        revision_only = st.toggle(
            "Study 'Need Revision' cards only",
            key="fc_revision_toggle",
        )
    with ctrl_col2:
        if st.button("🔀 Shuffle Cards", width="stretch"):
            shuffled = list(ordered_ids)
            random.shuffle(shuffled)
            st.session_state["fc_card_order"] = shuffled
            st.session_state["fc_card_index"] = 0
            st.rerun()
    with ctrl_col3:
        if st.button("🔄 Reset Progress", width="stretch"):
            try:
                db.reset_flashcard_set_progress(active_set_id)
                st.session_state["fc_card_index"] = 0
                st.session_state["fc_pending_revision_only"] = False
                st.rerun()
            except DatabaseError as exc:
                st.error(str(exc))

    visible_cards = (
        [c for c in ordered_cards if c.status == "revision"]
        if revision_only
        else ordered_cards
    )

    if revision_only and not visible_cards:
        st.success("Great job! No cards are currently marked as **Need Revision** in this set.")
        _render_study_summary(all_cards)
        return

    idx = int(st.session_state.get("fc_card_index", 0))
    idx = max(0, min(idx, len(visible_cards) - 1))
    st.session_state["fc_card_index"] = idx

    current_card = visible_cards[idx]

    st.caption(
        f"**Source Document:** {active_meta['document_name']}  •  "
        f"**Difficulty:** {active_meta['difficulty']}  •  "
        f"**Position:** Card {idx + 1} of {len(visible_cards)}"
    )

    # Interactive 3D flip card
    _render_flip_card_widget(
        card=current_card,
        card_pos=idx + 1,
        total_cards=len(visible_cards),
        difficulty=active_meta["difficulty"],
    )

    # Navigation + Knowledge status action bar
    nav_prev, act_known, act_rev, nav_next = st.columns([1, 1.35, 1.5, 1])

    with nav_prev:
        if st.button(
            "⬅️ Previous",
            disabled=(idx <= 0),
            width="stretch",
            key=f"fc_prev_{current_card.id}",
        ):
            st.session_state["fc_card_index"] = max(0, idx - 1)
            st.rerun()

    with act_known:
        known_btn_type = "primary" if current_card.status == "known" else "secondary"
        if st.button(
            "✅ Mark Known",
            type=known_btn_type,
            width="stretch",
            key=f"fc_known_{current_card.id}",
        ):
            try:
                db.update_flashcard_status(current_card.id, "known")
                if not revision_only and idx < len(visible_cards) - 1:
                    st.session_state["fc_card_index"] = idx + 1
                st.rerun()
            except DatabaseError as exc:
                st.error(str(exc))

    with act_rev:
        rev_btn_type = "primary" if current_card.status == "revision" else "secondary"
        if st.button(
            "🔁 Need Revision",
            type=rev_btn_type,
            width="stretch",
            key=f"fc_rev_{current_card.id}",
        ):
            try:
                db.update_flashcard_status(current_card.id, "revision")
                if idx < len(visible_cards) - 1:
                    st.session_state["fc_card_index"] = idx + 1
                st.rerun()
            except DatabaseError as exc:
                st.error(str(exc))

    with nav_next:
        if st.button(
            "Next ➡️",
            disabled=(idx >= len(visible_cards) - 1),
            width="stretch",
            key=f"fc_next_{current_card.id}",
        ):
            st.session_state["fc_card_index"] = min(len(visible_cards) - 1, idx + 1)
            st.rerun()

    st.divider()
    _render_study_summary(all_cards)


def _render_flashcard_library(db: Any) -> None:
    """Render saved flashcard sets with rename, delete, and resume studying actions."""
    sets = db.list_flashcard_sets()
    if not sets:
        st.info("Your Flashcard Library is empty. Switch to **Generate Flashcards** to create your first deck.")
        return

    search = st.text_input(
        "Filter flashcard sets",
        placeholder="Search by set title or document name...",
        key="fc_library_search",
    ).strip().lower()

    filtered = (
        [
            s
            for s in sets
            if search in s["title"].lower() or search in s["document_name"].lower()
        ]
        if search
        else sets
    )

    if not filtered:
        st.warning("No flashcard sets match your search filter.")
        return

    st.caption(f"Showing **{len(filtered)}** saved flashcard set(s)")

    rename_target_id = st.session_state.get("fc_rename_target_id")

    for s in filtered:
        sid = s["id"]
        st.markdown(
            f"""
            <div class="dm-card">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:0.5rem;">
                    <div>
                        <div class="dm-card-title">{html.escape(s['title'])}</div>
                        <div style="font-size:0.84rem; color:#475569;">
                            Document: <strong>{html.escape(s['document_name'])}</strong> &bull;
                            Created: {html.escape(s['created_at'])} UTC
                        </div>
                    </div>
                    <div>
                        <span class="dm-badge">{html.escape(s['difficulty'])}</span>
                        <span class="dm-badge">{s['card_count']} Cards</span>
                        <span class="dm-status-ok">{s['known_count']} Known</span>
                        <span class="dm-status-warn">{s['revision_count']} Revision</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(
            min(max(s["completion_percentage"] / 100.0, 0.0), 1.0),
            text=f"Completion: {s['completion_percentage']:.1f}% ({s['known_count']} known, {s['revision_count']} need revision, {s['unreviewed_count']} remaining)",
        )

        b1, b2, b3 = st.columns([1.4, 1, 1])
        with b1:
            if st.button("▶️ Resume Studying", key=f"fc_resume_{sid}", type="primary", width="stretch"):
                cards = db.get_flashcards_for_set(sid)
                _activate_flashcard_set(sid, [c.id for c in cards])
                st.rerun()
        with b2:
            if st.button("✏️ Rename", key=f"fc_rename_btn_{sid}", width="stretch"):
                st.session_state["fc_rename_target_id"] = sid if rename_target_id != sid else None
                st.rerun()
        with b3:
            if st.button("🗑️ Delete", key=f"fc_delete_{sid}", width="stretch"):
                try:
                    db.delete_flashcard_set(sid)
                    if st.session_state.get("active_flashcard_set_id") == sid:
                        st.session_state.pop("active_flashcard_set_id", None)
                        st.session_state.pop("fc_card_order", None)
                        st.session_state.pop("fc_order_set_id", None)
                    if rename_target_id == sid:
                        st.session_state.pop("fc_rename_target_id", None)
                    st.success(f"Deleted **{s['title']}**.")
                    st.rerun()
                except DatabaseError as exc:
                    st.error(str(exc))

        if st.session_state.get("fc_rename_target_id") == sid:
            with st.form(key=f"fc_rename_form_{sid}", clear_on_submit=False):
                new_title = st.text_input("New Set Title", value=s["title"], key=f"fc_new_title_{sid}")
                rc1, rc2 = st.columns(2)
                with rc1:
                    save_clicked = st.form_submit_button("💾 Save Name", type="primary", use_container_width=True)
                with rc2:
                    cancel_clicked = st.form_submit_button("Cancel", use_container_width=True)

            if save_clicked:
                try:
                    db.rename_flashcard_set(sid, new_title)
                    st.session_state.pop("fc_rename_target_id", None)
                    st.success("Flashcard set renamed.")
                    st.rerun()
                except (ValueError, DatabaseError) as exc:
                    st.error(str(exc))
            elif cancel_clicked:
                st.session_state.pop("fc_rename_target_id", None)
                st.rerun()

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)


def render_flashcards_page(settings: Settings, db: Any) -> None:
    """Render the AI Flashcards page: generator, interactive study studio, summary, and library."""
    st.markdown(
        """
        <div class="dm-page-header">
            <h1>AI Flashcards</h1>
            <p>Generate active-recall flashcards from your PDFs, flip cards to study, and track mastery across saved sets.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    view_options = ["Generate Flashcards", "Study Studio", "Flashcard Library"]
    pending_view = st.session_state.pop("fc_pending_view", None)
    if pending_view in view_options:
        st.session_state["fc_view"] = pending_view
    elif st.session_state.get("fc_view") not in view_options:
        has_sets = bool(db.list_flashcard_sets())
        st.session_state["fc_view"] = "Study Studio" if has_sets else "Generate Flashcards"

    selected_view = st.radio(
        "Flashcards Section",
        options=view_options,
        horizontal=True,
        format_func=lambda v: {
            "Generate Flashcards": "✨ Generate Flashcards",
            "Study Studio": "🃏 Study Studio",
            "Flashcard Library": "📚 Flashcard Library",
        }[v],
        label_visibility="collapsed",
        key="fc_view",
    )

    st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)

    if selected_view == "Generate Flashcards":
        _render_generate_section(settings=settings, db=db)
    elif selected_view == "Study Studio":
        _render_study_studio(db=db)
    else:
        _render_flashcard_library(db=db)
