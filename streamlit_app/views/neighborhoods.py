"""Neighborhoods page (placeholder): one neighborhood compared with the city, from Round 3.

The selection is shared with Home through st.session_state["b311_neighborhood"]. Figures show
"—" until Phase 3 adds cached BigQuery queries on fct_service_requests. The map stays a proposed
placeholder by agreement. `pages` is an optional dict of st.Page objects passed in by app.py.
"""
import streamlit as st

from views import ui
from views.home import NEIGHBORHOODS, SELECTED_KEY

KPIS = [
    ("Closed on time", "city —"),
    ("Median hours to close", "city —"),
    ("Requests opened", None),
    ("Open now · past target", None),
]

NEXT_STEPS = [
    ("predictions", "Open requests at risk"),
    ("ask", "Ask 311 a question"),
    ("explore", "See the citywide picture"),
]


def _remember_choice():
    st.session_state[SELECTED_KEY] = st.session_state["neighborhoods_pick"]


def render(settings=None, pages=None):
    ui.apply_styles()
    ui.page_intro(
        "Neighborhood insights",
        "311 where you live",
        "How requests in one neighborhood compare with Boston as a whole.",
    )

    current = st.session_state.get(SELECTED_KEY)
    choice = st.selectbox(
        "Your neighborhood",
        NEIGHBORHOODS,
        index=NEIGHBORHOODS.index(current) if current in NEIGHBORHOODS else None,
        placeholder="Select a neighborhood",
        key="neighborhoods_pick",
        on_change=_remember_choice,
    )
    if choice is None:
        st.info("Choose a neighborhood to see how 311 is working there.")
        return

    st.subheader(choice)
    st.caption("Jan 2024 – latest load · both 311 systems")
    for column, (label, chip) in zip(st.columns(len(KPIS)), KPIS):
        with column:
            ui.kpi_card(label, "—", chip=chip)
    ui.tag("placeholder", "Live numbers added in Phase 3")

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.subheader(f"Most common requests in {choice}")
        st.caption("Top 5 service types with counts and % on time.")
        ui.tag("placeholder", "Live data added in Phase 3")
    with right, st.container(border=True):
        st.subheader("On time each month vs. citywide")
        st.caption(f"{choice} compared with the citywide on-time rate.")
        ui.tag("placeholder", "Live data added in Phase 3")

    with st.container(border=True):
        st.subheader(f"Requests across {choice}")
        st.caption("Request locations, highlighting requests that ran late.")
        ui.tag("proposed", "Proposed")

    st.subheader(f"Next steps for {choice}")
    for column, (key, label) in zip(st.columns(len(NEXT_STEPS)), NEXT_STEPS):
        with column, st.container(border=True):
            if pages and key in pages:
                st.page_link(pages[key], label=f"{label} →")
            else:
                st.markdown(f"**{label}**")
                st.caption("Link connected when navigation is added.")
    st.caption("Predictions and Ask 311 can't filter by neighborhood yet; these links open them citywide.")
