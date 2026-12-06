"""Home page (placeholder): the neighborhood-first landing page from Round 3 / Hybrid 1.

The picker stores the choice in st.session_state["b311_neighborhood"] so the Neighborhoods
page can read it. "Citywide at a glance" comes from services/analytics.py: live BigQuery figures in
live mode, labelled demo figures in demo mode, and "—" when no data source is available.
`pages` is an optional dict of st.Page objects that app.py passes in once navigation is wired up.
"""
import streamlit as st

from services.analytics import analytics_for
from services.settings import ServiceError
from views import ui

SELECTED_KEY = "b311_neighborhood"

# Fallback only: the neighborhood groups from dbt/seeds/neighborhood_map.csv ("Boston (unspecified)"
# left out). The pickers load the live list from dim_neighborhood through neighborhood_names().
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


def neighborhood_names(settings):
    """Neighborhood list for the pickers: dim_neighborhood in live mode, demo names in demo mode.

    Falls back to the seed list when there is no data source or the query fails, so the picker
    keeps working; the figures themselves show a warning in that case.
    """
    if settings is None:
        return NEIGHBORHOODS
    try:
        return analytics_for(settings).options()["neighborhoods"] or NEIGHBORHOODS
    except ServiceError:
        return NEIGHBORHOODS


def _citywide(settings):
    """Return (kpis, data_as_of, error) for the whole city; kpis is None when unavailable."""
    if settings is None:
        return None, None, None
    try:
        source = analytics_for(settings)
        return source.kpis(), source.data_as_of(), None
    except ServiceError as exc:
        return None, None, str(exc)


def _figures(kpis):
    if not kpis:
        return ["—"] * 4
    return [f"{kpis['requests']:,}", f"{kpis['on_time']:.1%}" if kpis["on_time"] is not None else "—",
            f"{kpis['median_hours']:.1f}" if kpis["median_hours"] is not None else "—", f"{kpis['open_now']:,}"]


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
        names = neighborhood_names(settings)
        choice = st.selectbox(
            "Choose your neighborhood",
            names,
            index=names.index(current) if current in names else None,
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
            kpis, as_of, error = _citywide(settings)
            requests, on_time, median_hours, open_now = _figures(kpis)
            first, second = st.columns(2)
            with first:
                ui.kpi_card("Requests opened", requests)
                ui.kpi_card("Median hours to close", median_hours)
            with second:
                ui.kpi_card("Closed on time", on_time)
                ui.kpi_card("Open right now", open_now)
            if error:
                st.warning(error)
            elif settings is None:
                ui.tag("placeholder", "No data source connected")
            elif settings.mode == "demo":
                ui.tag("demo", "Demo figures, not live data")
            elif as_of and as_of.get("loaded_at"):
                st.caption(f"Since Jan 2024 · latest data load {as_of['loaded_at']:%b %d, %Y} · "
                           f"newest request {as_of['latest_opened']:%b %d, %Y}")

    st.subheader("Neighborhoods at a glance")
    ui.tag("placeholder", "Neighborhood cards added in Phase 3")

    st.subheader("Where to next")
    for column, (key, title, text) in zip(st.columns(len(ENTRY_CARDS)), ENTRY_CARDS):
        with column, st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)
            _link(pages, key, f"Open {title}")
