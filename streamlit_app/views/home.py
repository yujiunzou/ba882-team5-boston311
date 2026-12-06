"""Home page (placeholder): the neighborhood-first landing page from Round 3 / Hybrid 1.

The picker stores the choice in st.session_state["b311_neighborhood"] so the Neighborhoods
page can read it. Live numbers come from BigQuery in Phase 3; until then they show as "—".
`pages` is an optional dict of st.Page objects that app.py passes in once navigation is wired up.
"""
import streamlit as st

from views import ui

SELECTED_KEY = "b311_neighborhood"

# Neighborhood groups from dbt/seeds/neighborhood_map.csv ("Boston (unspecified)" left out).
# Phase 3 replaces this list with a cached query on dim_neighborhood.
NEIGHBORHOODS = [
    "Allston / Brighton", "Back Bay / Bay Village", "Beacon Hill / West End", "Charlestown",
    "Chestnut Hill", "Dorchester", "Downtown / Financial District", "East Boston",
    "Fenway / Kenmore / Audubon Circle / Longwood", "Hyde Park", "Jamaica Plain", "Mattapan",
    "Mission Hill", "Roslindale", "Roxbury", "South Boston / South Boston Waterfront",
    "South End", "West Roxbury",
]

ENTRY_CARDS = [
    ("explore", "Explore citywide", "Trends, categories and departments across Boston."),
    ("predictions", "Predictions", "Which open requests may run late, from the team's model."),
    ("ask", "Ask Boston 311", "Ask a question in plain English about the current backlog."),
]


def _link(pages, key, label):
    """Link to another page once app.py provides it; otherwise say it is not connected yet."""
    if pages and key in pages:
        st.page_link(pages[key], label=label)
    else:
        st.caption("Link connected when navigation is added.")


def render(settings=None, pages=None):
    ui.apply_styles()
    ui.page_intro(
        "City of Boston 311 data · 2024–2026",
        "How is 311 working in your neighborhood?",
        "See how quickly the city responds to requests where you live, how that compares with "
        "Boston as a whole, and which open requests may run late.",
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        current = st.session_state.get(SELECTED_KEY)
        choice = st.selectbox(
            "Choose your neighborhood",
            NEIGHBORHOODS,
            index=NEIGHBORHOODS.index(current) if current in NEIGHBORHOODS else None,
            placeholder="Select a neighborhood",
            key="home_neighborhood_pick",
        )
        if st.button("See my neighborhood", type="primary", disabled=choice is None):
            st.session_state[SELECTED_KEY] = choice
            if pages and "neighborhoods" in pages:
                st.switch_page(pages["neighborhoods"])
            st.info(f"Saved {choice}. The Neighborhoods page is connected in a later step.")
    with right:
        with st.container(border=True):
            st.subheader("Citywide at a glance")
            ui.kpi_card("Requests since Jan 2024", "—")
            ui.kpi_card("Closed on time", "—")
            ui.kpi_card("Median hours to close", "—")
            ui.tag("placeholder", "Live numbers added in Phase 3")

    st.subheader("Neighborhoods at a glance")
    ui.tag("placeholder", "Neighborhood cards added in Phase 3")

    st.subheader("Where to next")
    for column, (key, title, text) in zip(st.columns(len(ENTRY_CARDS)), ENTRY_CARDS):
        with column, st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)
            _link(pages, key, f"Open {title}")
