"""Explore page: the citywide view from Round 3 (issue #32).

Every figure comes from services/analytics.py: live BigQuery queries on the dbt marts in live mode,
labelled demo figures in demo mode. Filters apply only when "Apply filters" is clicked, so changing
dropdowns does not run a query each time. The map colors each neighborhood by a chosen measure.
"""
from dataclasses import replace

import altair as alt
import pandas as pd
import streamlit as st

from services.analytics import SYSTEMS, Filters, analytics_for
from services.settings import ServiceError
from views import ui
from views.maps import METRICS, neighborhood_map

APPLIED_KEY = "explore_filters"
ALL = {"neighborhood": "All neighborhoods", "category": "All categories", "department": "All departments"}


def _choice(label, options, all_label, current):
    choices = [all_label, *options]
    return st.selectbox(label, choices, index=choices.index(current) if current in choices else 0)


def _filter_form(options, current):
    with ui.panel("filters"), st.form("explore_filter_form", border=False):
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


def _whole(value):
    return "—" if value is None or pd.isna(value) else f"{int(value):,}"


def _hours(value):
    return "—" if value is None or pd.isna(value) else f"{value:.1f}"


# Column header and text format for each figure. Values are formatted as text so st.table can wrap
# long names and always fit its card (st.dataframe uses fixed-width columns that never wrap).
COLUMNS = {
    "requests": ("Requests", _whole),
    "open_now": ("Open", _whole),
    "median_hours": ("Median hrs", _hours),
    "on_time": ("On time", lambda rate: ui.on_time_text(rate, suffix="")),
}
TARGET_RATE = 0.80  # design rule: on-time rates below 80% are shown in bold red


def table_frame(rows, name, columns):
    """The table as text: a name column plus the requested figures, in the order the rows arrive."""
    frame = pd.DataFrame(rows, columns=["name", *COLUMNS])
    table = pd.DataFrame({name: frame["name"]})
    for key in columns:
        header, fmt = COLUMNS[key]
        table[header] = frame[key].map(fmt)
    return table


PAGE_SIZE = 10  # rows per page, the same for both tables


def late_rows(rows):
    """True for each row whose on-time rate is below the 80% target (missing rates are not flagged)."""
    rates = pd.DataFrame(rows, columns=["name", *COLUMNS])["on_time"]
    return [rate is not None and not pd.isna(rate) and rate < TARGET_RATE for rate in rates]


def styled_page(table, late, start, end):
    """The visible rows as a Styler: the On time cell in bold red where the rate is below target."""
    page = table.iloc[start:end]
    flags = late[start:end]
    header = COLUMNS["on_time"][0]

    def red(column):
        if column.name != header:
            return [""] * len(column)
        return [f"color: {ui.RED_TEXT}; font-weight: 700" if flag else "" for flag in flags]

    return page.style.apply(red)


def page_bounds(total, page, size=PAGE_SIZE):
    """Clamp a page number and return (page, pages, first row, end row) for slicing."""
    pages = max(1, -(-total // size))
    page = min(max(page, 0), pages - 1)
    return page, pages, page * size, min(total, (page + 1) * size)


def current_page(state_key, filters):
    """The remembered page for this table, or the first page when the filters have changed."""
    stored = st.session_state.get(state_key)
    return stored[1] if stored and stored[0] == filters else 0


def _go_to(state_key, filters, page):
    st.session_state[state_key] = (filters, page)


@st.fragment
def _table(rows, name, columns, key, filters):
    """A static table that fits its card at any width, shown 10 rows at a time.

    Long names wrap instead of being cut off. Previous / Next rerun only this table (a fragment),
    not the whole page, and new filters start again at the first page. No rows are dropped.
    """
    table = table_frame(rows, name, columns)
    state_key = f"explore_page_{key}"
    page, pages, start, end = page_bounds(len(table), current_page(state_key, filters))
    st.table(styled_page(table, late_rows(rows), start, end), hide_index=True, border="horizontal")
    if pages > 1:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.caption(f"{start + 1}–{end} of {len(table)}")
            st.button("‹ Previous", key=f"{state_key}_prev", type="tertiary", disabled=page == 0,
                      on_click=_go_to, args=(state_key, filters, page - 1))
            st.button("Next ›", key=f"{state_key}_next", type="tertiary", disabled=page == pages - 1,
                      on_click=_go_to, args=(state_key, filters, page + 1))


TARGET_PCT = 80  # design rule: red = below 80% closed on time
SERIES = {"Legacy system": ui.LIGHT_BLUE, "New system": ui.BLUE}  # design colors for the two 311 systems
MIGRATION_NOTE = "The 2026 handover is the city's system migration, not a change in demand."


def bar_rows(rows):
    """Design rows for Neighborhoods: closed on time: (name, share of the track, '90.9%', color), red below 80%."""
    out = []
    for row in rows:
        rate = row["on_time"]
        if rate is None or pd.isna(rate):
            out.append((row["name"], 0, "—", ui.BLUE))
            continue
        out.append((row["name"], rate, f"{rate * 100:.1f}%", ui.RED if rate * 100 < TARGET_PCT else ui.BLUE))
    return out


def _legend():
    squares = "".join(f'<span style="white-space:nowrap"><span style="color:{color}">■</span> {name}</span>'
                      for name, color in SERIES.items())
    st.html(f'<div style="display:flex;flex-wrap:wrap;gap:6px 16px;font-size:14px;color:{ui.INTRO}">{squares}'
            f'<span style="font-style:italic;color:{ui.MUTED}">{MIGRATION_NOTE}</span></div>')


def monthly_chart(monthly, measure):
    """The design's light chart: faint gridlines, no axis titles, design colors; the legend is drawn below in HTML.

    The data, series and toggle are unchanged: Volume stacks requests by system; % on time draws one line per system.
    """
    colors = alt.Scale(domain=list(SERIES), range=list(SERIES.values()))
    x = alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0, grid=False, tickCount=6))
    tooltip = [alt.Tooltip("month:T", title="Month", format="%b %Y"), alt.Tooltip("system:N", title="System")]
    base = alt.Chart(monthly)
    if measure == "% on time":
        chart = base.mark_line(strokeWidth=2.5).encode(
            x=x, y=alt.Y("closed_on_time_pct:Q", title=None),
            color=alt.Color("system:N", scale=colors, legend=None),
            tooltip=[*tooltip, alt.Tooltip("closed_on_time_pct:Q", title="% closed on time", format=".1f")])
    else:
        chart = base.mark_area().encode(
            x=x, y=alt.Y("requests:Q", title=None, stack=True, axis=alt.Axis(format="~s")),
            color=alt.Color("system:N", scale=colors, legend=None, sort=list(SERIES)),
            order=alt.Order("system:N", sort="ascending"),
            tooltip=[*tooltip, alt.Tooltip("requests:Q", title="Requests", format=",")])
    return (chart.properties(height=260)
            .configure_axis(gridColor=ui.BORDER, domain=False, tickColor=ui.BORDER, labelColor=ui.MUTED, labelFontSize=12)
            .configure_view(stroke=None))


def _figures(source, filters, pages=None):
    _kpi_row(source.kpis(filters))

    with ui.card("monthly"):
        with st.container(horizontal=True, vertical_alignment="center"):
            ui.heading("Requests per month")
            st.space("stretch")
            # The toggle only changes which column is drawn; both come from the same cached query.
            with st.container(key="b311toggle_monthly", width="content"):
                measure = st.segmented_control("Measure", ["Volume", "% on time"], default="Volume", required=True,
                                               key="explore_measure", label_visibility="collapsed")
        monthly = pd.DataFrame(source.monthly(filters))
        if monthly.empty:
            st.info("No requests match these filters.")
        else:
            monthly["system"] = monthly["system"].map({"legacy": "Legacy system", "new": "New system"})
            monthly["closed_on_time_pct"] = monthly["on_time"] * 100
            st.altair_chart(monthly_chart(monthly, measure), width="stretch")
            _legend()

    left, right = st.columns(2, gap="medium")
    with left, ui.card("category"):
        ui.heading("By service category")
        _table(source.by_category(filters), "Category", ["requests", "median_hours", "on_time"],
               "category", filters)
        ui.note("Red = below 80% on time.")
    with right, ui.card("department"):
        ui.heading("By department")
        _table(source.by_department(filters), "Department", ["requests", "open_now", "on_time"],
               "department", filters)
        ui.note("Red = below 80% on time.")

    # Neighborhoods: closed on time spans the width above the map: highest three | lowest three, citywide chip.
    with ui.card("hood_bars"):
        hoods = [] if filters.neighborhood else source.by_neighborhood(filters)
        city = None if filters.neighborhood else source.kpis(filters)["on_time"]
        with st.container(horizontal=True, vertical_alignment="center"):
            ui.heading("Neighborhoods: closed on time")
            st.space("stretch")
            if city is not None:
                with st.container(width="content"):
                    st.html(f'<span class="b311-chip" style="white-space:nowrap">Citywide '
                            f'<strong>{city * 100:.1f}%</strong></span>')
        if filters.neighborhood:
            # Comparing one neighborhood with itself is not useful, so skip the section (and its query).
            st.caption(f"Showing {filters.neighborhood} only. Choose \"All neighborhoods\" and apply "
                       "to compare neighborhoods.")
        else:
            high, low = st.columns(2, gap="large")
            with high:
                ui.bar_rows(["Highest", *bar_rows(hoods[:3])])
            with low:
                ui.bar_rows(["Lowest", *bar_rows(list(reversed(hoods[-3:])))])
        if pages and "neighborhoods" in pages:
            with st.container(key="b311link_hoods", width="content"):
                st.page_link(pages["neighborhoods"], label="Open a neighborhood →")
    with ui.card("map"):
        st.subheader("How do neighborhoods compare?", anchor=False)
        st.caption("Each neighborhood colored by the measure you choose. Follows the date, category, "
                   "department and system filters above.")
        metric = st.segmented_control("Map measure", list(METRICS), format_func=METRICS.get, default="on_time",
                                      required=True, key="explore_map_metric", label_visibility="collapsed")
        # Always every neighborhood (a chosen neighborhood is outlined, not shown alone).
        neighborhood_map(source.by_neighborhood(replace(filters, neighborhood="")), metric, filters.neighborhood)


def render(settings=None, pages=None):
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
        _figures(source, current, pages)
    except ServiceError as exc:
        st.warning(str(exc))
