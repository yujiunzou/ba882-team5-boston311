"""Explore page: the citywide view from Round 3 (issue #32).

Every figure comes from services/analytics.py: live BigQuery queries on the dbt marts in live mode,
labelled demo figures in demo mode. Filters apply only when "Apply filters" is clicked, so changing
dropdowns does not run a query each time. The map stays a proposed placeholder by agreement.
"""
import pandas as pd
import streamlit as st

from services.analytics import SYSTEMS, Filters, analytics_for
from services.settings import ServiceError
from views import ui

APPLIED_KEY = "explore_filters"
ALL = {"neighborhood": "All neighborhoods", "category": "All categories", "department": "All departments"}


def _choice(label, options, all_label, current):
    choices = [all_label, *options]
    return st.selectbox(label, choices, index=choices.index(current) if current in choices else 0)


def _filter_form(options, current):
    with st.form("explore_filter_form", border=False):
        dates, neighborhood, category, department, system = st.columns([2, 2, 2, 2, 1.5])
        with dates:
            picked = st.date_input("Date opened", value=(current.start or options["first"], current.end or options["last"]),
                                   min_value=options["first"], max_value=options["last"])
        with neighborhood:
            hood = _choice("Neighborhood", options["neighborhoods"], ALL["neighborhood"], current.neighborhood)
        with category:
            cat = _choice("Service category", options["categories"], ALL["category"], current.category)
        with department:
            dept = _choice("Department", options["departments"], ALL["department"], current.department)
        with system:
            source_system = st.selectbox("311 system", list(SYSTEMS), format_func=SYSTEMS.get,
                                         index=list(SYSTEMS).index(current.system))
        if st.form_submit_button("Apply filters", type="primary"):
            picked = list(picked) if isinstance(picked, (list, tuple)) else [picked]
            start = picked[0] if picked else None
            end = picked[1] if len(picked) > 1 else start  # one picked date means a single day
            st.session_state[APPLIED_KEY] = Filters(
                start=start, end=end,
                neighborhood="" if hood == ALL["neighborhood"] else hood,
                category="" if cat == ALL["category"] else cat,
                department="" if dept == ALL["department"] else dept,
                system=source_system,
            )
            st.rerun()


def _kpi_row(kpis):
    labels = ["Requests opened", "Closed on time", "Median hours to close", "Open right now"]
    values = [f"{kpis['requests']:,}",
              f"{kpis['on_time']:.1%}" if kpis["on_time"] is not None else "—",
              f"{kpis['median_hours']:.1f}" if kpis["median_hours"] is not None else "—",
              f"{kpis['open_now']:,}"]
    for column, label, value in zip(st.columns(4), labels, values):
        with column:
            ui.kpi_card(label, value)


COLUMNS = {
    "requests": st.column_config.NumberColumn("Requests", format="localized"),
    "open_now": st.column_config.NumberColumn("Open now", format="localized"),
    "median_hours": st.column_config.NumberColumn("Median hours", format="%.1f"),
    "on_time": st.column_config.NumberColumn("Closed on time", format="percent"),
}


def _table(rows, name, columns):
    """Show only the requested columns, with readable headers and number formats."""
    frame = pd.DataFrame(rows, columns=["name", *COLUMNS]).rename(columns={"name": name})[[name, *columns]]
    st.dataframe(frame, hide_index=True, width="stretch",
                 column_config={key: COLUMNS[key] for key in columns})


def _figures(source, filters):
    _kpi_row(source.kpis(filters))

    with st.container(border=True):
        st.subheader("Requests per month")
        st.caption("Volume and % closed on time each month, legacy and new systems. The 2026 handover is the "
                   "city's system migration, not a change in demand.")
        monthly = pd.DataFrame(source.monthly(filters))
        if monthly.empty:
            st.info("No requests match these filters.")
        else:
            monthly["system"] = monthly["system"].map({"legacy": "Legacy system", "new": "New system"})
            monthly["closed_on_time_pct"] = monthly["on_time"] * 100
            volume, on_time = st.columns(2)
            with volume:
                st.bar_chart(monthly, x="month", y="requests", color="system", x_label="Month opened",
                             y_label="Requests", height=280)
            with on_time:
                st.line_chart(monthly, x="month", y="closed_on_time_pct", color="system", x_label="Month opened",
                              y_label="% closed on time", height=280)

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.subheader("By service category")
        st.caption("Median hours to close and % closed on time for each category.")
        _table(source.by_category(filters), "Service category", ["requests", "median_hours", "on_time"])
    with right, st.container(border=True):
        st.subheader("By department")
        st.caption("Requests, open now and % closed on time for each department.")
        _table(source.by_department(filters), "Department", ["requests", "open_now", "on_time"])

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.subheader("Neighborhoods: closed on time")
        st.caption("Highest and lowest neighborhoods by on-time rate.")
        hoods = source.by_neighborhood(filters)
        best, worst = st.columns(2)
        with best:
            st.markdown("**Highest**")
            _table(hoods[:5], "Neighborhood", ["on_time"])
        with worst:
            st.markdown("**Lowest**")
            _table(list(reversed(hoods[-5:])), "Neighborhood", ["on_time"])
    with right, st.container(border=True):
        st.subheader("Map of requests")
        st.caption("Density of request locations, colored by on-time rate.")
        ui.tag("proposed", "Proposed")


def render(settings=None):
    ui.apply_styles()
    ui.page_intro(
        "Explore Boston 311",
        "How the city responds, citywide",
        "Volume, speed and on-time performance across every service, department and neighborhood. "
        "Use the filters to narrow it down.",
    )
    if settings is None:
        ui.tag("placeholder", "No data source connected")
        return

    try:
        source = analytics_for(settings)
        options = source.options()
        current = st.session_state.get(APPLIED_KEY, Filters())
        _filter_form(options, current)
        if settings.mode == "demo":
            ui.tag("demo", "Demo figures, not live data. Filters are shown but demo numbers do not change")
        else:
            as_of = source.data_as_of()
            if as_of.get("loaded_at"):
                st.caption(f"Latest data load {as_of['loaded_at']:%b %d, %Y} · "
                           f"newest request {as_of['latest_opened']:%b %d, %Y}")
        _figures(source, current)
    except ServiceError as exc:
        st.warning(str(exc))
