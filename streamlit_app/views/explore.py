"""Explore page (placeholder): the citywide view from Round 3.

Layout and wording follow the approved design. Filters are shown but disabled, and every figure
shows "—" until Phase 3 adds cached BigQuery queries on fct_service_requests. The map stays a
proposed placeholder by agreement.
"""
import streamlit as st

from views import ui

KPIS = ["Requests opened", "Closed on time", "Median hours to close", "Open right now"]
FILTERS = [
    ("Date opened", "Jan 2024 – latest load"),
    ("Neighborhood", "All neighborhoods"),
    ("Service category", "All categories"),
    ("Department", "All departments"),
    ("311 system", "Legacy + new"),
]


def _placeholder_panel(title, text, kind="placeholder", label="Live data added in Phase 3"):
    with st.container(border=True):
        st.subheader(title)
        st.caption(text)
        ui.tag(kind, label)


def render(settings=None):
    ui.apply_styles()
    ui.page_intro(
        "Explore Boston 311",
        "How the city responds, citywide",
        "Volume, speed and on-time performance across every service, department and neighborhood. "
        "Use the filters to narrow it down.",
    )

    for column, (label, default) in zip(st.columns(len(FILTERS)), FILTERS):
        with column:
            st.selectbox(label, [default], disabled=True, key=f"explore_filter_{label}")
    ui.tag("placeholder", "Filters switch on with live data in Phase 3")

    for column, label in zip(st.columns(len(KPIS)), KPIS):
        with column:
            ui.kpi_card(label, "—")

    _placeholder_panel(
        "Requests per month",
        "Volume and % on time each month, legacy and new systems. The 2026 handover is the city's "
        "system migration, not a change in demand.",
    )

    left, right = st.columns(2, gap="large")
    with left:
        _placeholder_panel("By service category", "Median hours to close and % on time for each category.")
    with right:
        _placeholder_panel("By department", "Requests, open now and % on time for each department.")

    left, right = st.columns(2, gap="large")
    with left:
        _placeholder_panel("Neighborhoods: closed on time", "Highest and lowest neighborhoods by on-time rate.")
    with right:
        _placeholder_panel(
            "Map of requests",
            "Density of request locations, colored by on-time rate.",
            kind="proposed", label="Proposed",
        )
