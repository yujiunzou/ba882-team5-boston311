"""Home page (placeholder): the neighborhood-first landing page from Round 3 / Hybrid 1.

The picker stores the choice in st.session_state["b311_neighborhood"] so the Neighborhoods
page can read it. "Citywide at a glance" comes from services/analytics.py: live BigQuery figures in
live mode, labelled demo figures in demo mode, and "—" when no data source is available.
`pages` is an optional dict of st.Page objects that app.py passes in once navigation is wired up.
"""
from html import escape

import streamlit as st

from services.analytics import Filters, analytics_for
from services.settings import ServiceError
from views import ui

SELECTED_KEY = "b311_neighborhood"

# Fallback only: the neighborhood groups from dbt/seeds/neighborhood_map.csv ("Boston (unspecified)"
# left out). The pickers load the live list (neighborhoods with a City boundary) through neighborhood_names().
NEIGHBORHOODS = [
    "Allston / Brighton", "Back Bay / Bay Village", "Beacon Hill / West End", "Charlestown",
    "Chestnut Hill", "Dorchester", "Downtown / Financial District", "East Boston",
    "Fenway / Kenmore / Audubon Circle / Longwood", "Hyde Park", "Jamaica Plain", "Mattapan",
    "Mission Hill", "Roslindale", "Roxbury", "South Boston / South Boston Waterfront",
    "South End", "West Roxbury",
]

# "Neighborhoods at a glance": a neighborhood is ranked only when its on-time rate rests on at least
# this many rated requests (closed, with a target date). In the Dec 2026 data every neighborhood has
# over 11,000 except Chestnut Hill (27), so this keeps tiny samples out without hiding real ones.
MIN_RATED = 1000
TARGET = 0.80  # cards below this on-time rate get the red top edge used across the app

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
    """Neighborhood list for the pickers: the neighborhood_boundaries table in live mode, demo names in demo mode.

    Falls back to the seed list when there is no data source or the query fails, so the picker
    keeps working; the figures themselves show a warning in that case.
    """
    if settings is None:
        return NEIGHBORHOODS
    try:
        return analytics_for(settings).options()["neighborhoods"] or NEIGHBORHOODS
    except ServiceError:
        return NEIGHBORHOODS


def data_period(settings):
    """(first, last) request dates from the data source, or (None, None) when unavailable.

    The one place the app's date labels come from, so they follow the data instead of being typed in.
    options() is the same cached query the neighborhood pickers use.
    """
    if settings is None:
        return None, None
    try:
        options = analytics_for(settings).options()
    except ServiceError:
        return None, None
    return options.get("first"), options.get("last")


def years_label(first, last):
    """'2024–2026' (or '2024' for one year); empty when the dates are unknown."""
    if not first or not last:
        return ""
    return str(first.year) if first.year == last.year else f"{first.year}–{last.year}"


def since_label(first):
    return f"Since {first:%b %Y}" if first else "All available data"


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


def rank_neighborhoods(rows, min_rated=MIN_RATED):
    """Four fixed slots: the two highest on-time rates, then the two lowest.

    Only neighborhoods with an on-time rate and at least min_rated rated requests are ranked.
    Equal rates are ordered alphabetically, so ties never swap places between refreshes.
    Returns None when fewer than four neighborhoods qualify.
    """
    eligible = [row for row in rows if row.get("on_time") is not None and (row.get("rated") or 0) >= min_rated]
    if len(eligible) < 4:
        return None
    highest = sorted(eligible, key=lambda row: (-row["on_time"], row["name"]))[:2]
    lowest = sorted(eligible, key=lambda row: (row["on_time"], row["name"]))[:2]
    return [("Highest on-time rate", row) for row in highest] + [("Lowest on-time rate", row) for row in lowest]


def _neighborhood_card(slot, row, city_median):
    detail = f"{row['median_hours']:.1f} median hours" if row.get("median_hours") is not None else "median hours —"
    if city_median is not None:
        detail += f" · citywide {city_median:.1f}"
    alert = " b311-kpi-alert" if row["on_time"] < TARGET else ""
    st.html(f'<div class="b311-kpi{alert}"><div class="b311-kpi-label">{escape(slot)}</div>'
            f'<div style="font-weight:700;margin-top:4px">{escape(row["name"])}</div>'
            f'<div class="b311-kpi-value">{row["on_time"]:.1%}<span style="font-size:0.9rem;font-weight:600"> on time'
            f'</span></div><div style="color:#58585B;font-size:0.9rem">{escape(detail)}</div></div>')


def _glance(settings, kpis, pages):
    """Citywide comparison cards. They never depend on the neighborhood picked above."""
    header, link = st.columns([3, 1], vertical_alignment="bottom")
    with header:
        st.subheader("Neighborhoods at a glance")
    with link:
        _link(pages, "neighborhoods", "All neighborhoods →")
    if settings is None:
        ui.tag("placeholder", "No data source connected")
        return
    try:
        source = analytics_for(settings)
        slots = rank_neighborhoods(source.by_neighborhood(Filters()))
        period = source.options()
    except ServiceError as exc:
        st.warning(str(exc))
        return
    if slots is None:
        st.info("Not enough data to rank neighborhoods yet.")
        return
    city_median = kpis.get("median_hours") if kpis else None
    for column, (slot, row) in zip(st.columns(4), slots):
        with column:
            _neighborhood_card(slot, row, city_median)
    span = (f", {period['first']:%b %Y} to {period['last']:%b %d, %Y}"
            if period.get("first") and period.get("last") else "")
    st.caption(f"Share of requests closed by their target date{span}. Equal rates are listed alphabetically. "
               f"Neighborhoods with fewer than {MIN_RATED:,} closed requests with a target date are not ranked. "
               f"Red top edge = below {TARGET:.0%}.")
    if settings.mode == "demo":
        ui.tag("demo", "Demo figures, not live data")


def render(settings=None, pages=None):
    ui.apply_styles()
    period_start, period_end = data_period(settings)
    years = years_label(period_start, period_end)
    ui.page_intro(
        f"City of Boston 311 data · {years}" if years else "City of Boston 311 data",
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
                st.caption(f"{since_label(period_start)} · latest data load {as_of['loaded_at']:%b %d, %Y} · "
                           f"newest request {as_of['latest_opened']:%b %d, %Y}")

    _glance(settings, kpis, pages)

    st.subheader("Where to next")
    for column, (key, title, text) in zip(st.columns(len(ENTRY_CARDS)), ENTRY_CARDS):
        with column, st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)
            _link(pages, key, f"Open {title}")
