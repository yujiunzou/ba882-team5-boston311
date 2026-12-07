"""Neighborhoods page: one neighborhood compared with the city, from Round 3 (issue #33).

The selection is shared with Home through st.session_state["b311_neighborhood"]. Figures come from
services/analytics.py: the same queries as Home and Explore, filtered to the chosen neighborhood,
with the citywide values (already cached for Home) as comparison chips. The hotspot map shows where
inside the neighborhood requests close late or sit past their target. `pages` is an optional dict of st.Page objects passed in by app.py.
"""
import altair as alt
import pandas as pd
import streamlit as st

from services.analytics import Filters, analytics_for
from services.settings import ServiceError
from views import ui
from views.maps import HOT_METRICS, hotspot_map
from views.home import SELECTED_KEY, data_period, neighborhood_names, since_label

NEXT_STEPS = [
    ("predictions", "Open requests at risk"),
    ("ask", "Ask 311 a question"),
    ("explore", "See the citywide picture"),
]


def _remember_choice():
    st.session_state[SELECTED_KEY] = st.session_state["neighborhoods_pick"]


def _percent(value):
    return f"{value:.1%}" if value is not None and not pd.isna(value) else "—"


def _hours(value):
    return f"{value:.1f}" if value is not None else "—"


def _count(value):
    return f"{value:,}" if value is not None else "—"


def volume_rank(rows, choice):
    """Chip for the Requests opened card: where the neighborhood ranks by number of requests."""
    ordered = sorted(rows, key=lambda row: (-row["requests"], row["name"]))
    names = [row["name"] for row in ordered]
    if choice not in names:
        return None
    rank = names.index(choice) + 1
    return "most of any neighborhood" if rank == 1 else f"#{rank} of {len(names)} neighborhoods by requests"


def _kpis(here, city, rank_chip):
    cards = [
        ("Closed on time", _percent(here["on_time"]), f"city {_percent(city['on_time'])}"),
        ("Median hours to close", _hours(here["median_hours"]), f"city {_hours(city['median_hours'])}"),
        ("Requests opened", _count(here["requests"]), rank_chip),
        ("Open now · past target", f"{_count(here['open_now'])} · {_count(here.get('open_past_target'))}",
         "current statuses only"),
    ]
    for column, (label, value, chip) in zip(st.columns(len(cards)), cards):
        with column:
            ui.kpi_card(label, value, chip=chip)


def type_labels(types):
    """Bar labels such as '6,233 · 99.8% on time', or '1,025 · No target date' when there is no rate."""
    return [f"{_count(n)} · {ui.on_time_text(rate)}" for n, rate in zip(types["requests"], types["on_time"])]


def _type_bars(rows):
    """Top service types: blue bars sized by request count, labelled with count and % on time."""
    types = pd.DataFrame(rows, columns=["name", "requests", "on_time"])
    if types.empty:
        st.info("No requests for this neighborhood.")
        return
    types["label"] = type_labels(types)
    order = list(types["name"])  # most requests first, as returned by the query
    base = alt.Chart(types).encode(y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)))
    bars = base.mark_bar(color=ui.BLUE, cornerRadiusEnd=3).encode(
        x=alt.X("requests:Q", title="Requests", scale=alt.Scale(domain=[0, float(types["requests"].max()) * 1.6])),
        tooltip=[alt.Tooltip("name:N", title="Service type"), alt.Tooltip("label:N", title="Requests · on time")],
    )
    labels = base.mark_text(align="left", dx=4, color=ui.MUTED).encode(x="requests:Q", text="label:N")
    st.altair_chart((bars + labels).properties(height=36 * len(types) + 30), width="stretch")


def _trend(source, choice, filters):
    here = pd.DataFrame(source.on_time_trend(filters)).assign(area=choice)
    city = pd.DataFrame(source.on_time_trend(Filters())).assign(area="Citywide")
    trend = pd.concat([here, city])
    if trend.empty:
        st.info("No monthly data for this neighborhood.")
        return
    trend["closed_on_time_pct"] = trend["on_time"] * 100
    lines = alt.Chart(trend).mark_line().encode(
        x=alt.X("month:T", title="Month opened"),
        y=alt.Y("closed_on_time_pct:Q", title="% closed on time", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("area:N", title=None, sort=[choice, "Citywide"],
                        scale=alt.Scale(domain=[choice, "Citywide"], range=[ui.BLUE, "#8DC1EE"]),
                        legend=alt.Legend(orient="bottom")),
        tooltip=["area:N", alt.Tooltip("month:T", format="%b %Y"),
                 alt.Tooltip("closed_on_time_pct:Q", title="% closed on time", format=".1f")],
    )
    target = pd.DataFrame({"target": [80], "label": ["80% target"]})
    rule = alt.Chart(target).mark_rule(color=ui.RED, strokeDash=[6, 4]).encode(y="target:Q")
    rule_label = alt.Chart(target).mark_text(color=ui.RED_TEXT, align="left", dx=4, dy=-7).encode(
        y="target:Q", x=alt.value(0), text="label:N")
    st.altair_chart((lines + rule + rule_label).properties(height=280), width="stretch")


def _figures(source, settings, choice):
    filters = Filters(neighborhood=choice)
    if settings.mode == "demo":
        ui.tag("demo", "Demo figures, not live data")
    else:
        as_of = source.data_as_of()
        if as_of.get("loaded_at"):
            period_start, _ = data_period(settings)
            st.caption(f"{since_label(period_start)} · both 311 systems · latest data load {as_of['loaded_at']:%b %d, %Y}")
    _kpis(source.kpis(filters), source.kpis(Filters()), volume_rank(source.by_neighborhood(Filters()), choice))

    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.subheader(f"Most common requests in {choice}")
        st.caption("Top 5 service types, with % closed on time.")
        _type_bars(source.by_service_type(filters))
    with right, st.container(border=True):
        st.subheader("On time each month vs. citywide")
        st.caption(f"{choice} compared with the citywide % closed on time.")
        _trend(source, choice, filters)


def render(settings=None, pages=None):
    ui.apply_styles()
    ui.page_intro(
        "Neighborhood insights",
        "311 where you live",
        "How requests in one neighborhood compare with Boston as a whole.",
    )

    names = neighborhood_names(settings)
    current = st.session_state.get(SELECTED_KEY)
    choice = st.selectbox(
        "Your neighborhood",
        names,
        index=names.index(current) if current in names else None,
        placeholder="Select a neighborhood",
        key="neighborhoods_pick",
        on_change=_remember_choice,
    )
    if choice is None:
        st.info("Choose a neighborhood to see how 311 is working there.")
        return

    st.subheader(choice)
    if settings is None:
        ui.tag("placeholder", "No data source connected")
    else:
        try:
            _figures(analytics_for(settings), settings, choice)
        except ServiceError as exc:
            st.warning(str(exc))

    with st.container(border=True):
        st.subheader(f"Where in {choice} is service slow?")
        st.caption("Each square is colored from blue (on time) to red (late). Choose what to show.")
        if settings is None:
            ui.tag("placeholder", "No data source connected")
        else:
            metric = st.segmented_control("Hotspot measure", list(HOT_METRICS), format_func=HOT_METRICS.get,
                                          default="late", required=True, key="hood_map_metric",
                                          label_visibility="collapsed")
            try:
                hotspot_map(analytics_for(settings).map_cells(Filters(neighborhood=choice), cell=0.002), choice, metric)
            except ServiceError as exc:
                st.warning(str(exc))

    st.subheader(f"Next steps for {choice}")
    for column, (key, label) in zip(st.columns(len(NEXT_STEPS)), NEXT_STEPS):
        with column, st.container(border=True):
            if pages and key in pages:
                st.page_link(pages[key], label=f"{label} →")
            else:
                st.markdown(f"**{label}**")
                st.caption("Link connected when navigation is added.")
    st.caption("Predictions and Ask 311 can't filter by neighborhood yet; these links open them citywide.")
