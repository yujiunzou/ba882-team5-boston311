"""Neighborhoods page: one neighborhood compared with the city, from Round 3 (issue #33).

The selection is shared with Home through st.session_state["b311_neighborhood"]. Figures come from
services/analytics.py: the same queries as Home and Explore, filtered to the chosen neighborhood,
with the citywide values (already cached for Home) as comparison chips. The hotspot map shows where
inside the neighborhood requests close late or sit past their target. `pages` is an optional dict of st.Page objects passed in by app.py.
"""
import re
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from services.analytics import Filters, analytics_for
from services.settings import ServiceError
from views import ui
from views.maps import HOT_METRICS, hotspot_map
from views.home import MIN_RATED, SELECTED_KEY, data_period, neighborhood_names

NEXT_STEPS = [
    ("predictions", "Open requests at risk"),
    ("ask", "Ask 311 a question"),
    ("explore", "See the citywide picture"),
]

# The design's schematic tile map (F-Neighborhoods.dc.html): one tile per boundary group, placed on a 6-column grid
# roughly where the neighborhood sits. (group name in the data, short label from the design, column, row, column span)
TILES = [
    ("Charlestown", "Charlestown", 4, 1, 1),
    ("East Boston", "East Boston", 6, 1, 1),
    ("Allston / Brighton", "Allston / Brighton", 1, 2, 1),
    ("Beacon Hill / West End", "Beacon Hill", 4, 2, 1),
    ("Downtown / Financial District", "Downtown", 5, 2, 1),
    ("Mission Hill", "Mission Hill", 1, 3, 1),
    ("Fenway / Kenmore / Audubon Circle / Longwood", "Fenway", 2, 3, 1),
    ("Back Bay / Bay Village", "Back Bay", 3, 3, 1),
    ("South End", "South End", 4, 3, 1),
    ("South Boston / South Boston Waterfront", "South Boston", 5, 3, 1),
    ("Jamaica Plain", "Jamaica Plain", 2, 4, 1),
    ("Roxbury", "Roxbury", 3, 4, 1),
    ("Dorchester", "Dorchester", 4, 4, 2),
    ("West Roxbury", "West Roxbury", 1, 5, 1),
    ("Roslindale", "Roslindale", 2, 5, 1),
    ("Mattapan", "Mattapan", 3, 5, 2),
    ("Hyde Park", "Hyde Park", 2, 6, 2),
]
# Legend bands from the design: 85%+ solid blue, 80–85% light blue, below 80% white with a red edge.
BANDS = [
    ("high", "85%+ on time", ui.BLUE, "#FFFFFF", ui.BLUE),
    ("mid", "80–85%", ui.LIGHT_BLUE, ui.INK, ui.LIGHT_BLUE),
    ("low", "Below 80%", "#FFFFFF", ui.INK, ui.RED_TEXT),
    ("none", "Not enough data", "#F2F2F2", ui.MUTED, "#D0D5DA"),
]

HOOD_CSS = f"""<style>
.st-key-b311band_hood {{ padding: 32px 0 36px; margin-top: -1rem; }}
.st-key-b311band_hood::before {{ background: {ui.TINT}; }}
.st-key-neighborhoods_pick [data-testid="stSelectbox"] [role="group"] {{ min-height: 52px; border: 2px solid {ui.BLUE} !important;
  border-radius: 12px !important; background: #FFFFFF !important; font-size: 18px; }}
.st-key-b311tiles {{ display: grid !important; grid-template-columns: repeat(6, minmax(0, 1fr)); grid-auto-rows: 54px; gap: 5px !important; }}
.st-key-b311tiles > div {{ width: auto !important; min-width: 0; }}
.st-key-b311tiles button {{ width: 100%; height: 100%; min-height: 0; padding: 6px; border-radius: 8px; justify-content: flex-start;
  align-items: flex-start; text-align: left; box-shadow: none; }}
.st-key-b311tiles button p {{ font-size: 12px; line-height: 1.15; text-align: left; margin: 0; white-space: normal; }}
.st-key-b311tiles button div {{ justify-content: flex-start; }}
.b311-tile-note {{ font-size: 12px; color: {ui.INTRO}; align-self: end; }}
.b311-legend {{ display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 13px; color: {ui.INTRO}; }}
.b311-legend span {{ display: flex; align-items: center; gap: 6px; }}
.b311-legend i {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; box-sizing: border-box; }}
.b311-hood-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 6px 12px;
  border-bottom: 3px solid {ui.NAVY}; padding-bottom: 12px; }}
.b311-hood-head h2 {{ margin: 0; font: 800 32px Montserrat, Arial, sans-serif; color: {ui.INK}; }}
.b311-hood-head span {{ font-size: 15px; color: {ui.MUTED}; }}
.st-key-b311soft_next [data-testid="stPageLink-NavLink"] {{ display: flex; justify-content: space-between; align-items: center;
  min-height: 48px; padding: 0 14px; background: #FFFFFF; border-radius: 10px; width: 100%; box-sizing: border-box; }}
.st-key-b311soft_next [data-testid="stPageLink-NavLink"] p {{ color: {ui.BLUE}; font-weight: 600; font-size: 16px; }}
.st-key-b311soft_next [data-testid="stPageLink-NavLink"]::after {{ content: "→"; color: {ui.BLUE}; font-weight: 600; }}
.st-key-b311soft_next [data-testid="stElementContainer"]:has([data-testid="stPageLink"]),
.st-key-b311soft_next [data-testid="stPageLink"], .st-key-b311soft_next [data-testid="stPageLink"] > div {{ width: 100% !important; }}
@media (max-width: 640px) {{
  .st-key-b311tiles {{ grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-rows: 48px; }}
  .st-key-b311tiles > div {{ grid-column: auto !important; grid-row: auto !important; }}
}}
</style>"""


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def tile_band(row):
    """Legend band for a neighborhood row: high, mid, low, or none when there are too few rated requests."""
    rate = (row or {}).get("on_time")
    if rate is None or pd.isna(rate) or (row.get("rated") is not None and row["rated"] < MIN_RATED):
        return "none"
    return "high" if rate >= 0.85 else "mid" if rate >= 0.80 else "low"


def _pick_tile(name):
    """A tile click picks that neighborhood, exactly like choosing it in the list."""
    st.session_state[SELECTED_KEY] = name
    st.session_state["neighborhoods_pick"] = name  # the list shows the same choice


def _tile_map(rows, choice):
    """The design's schematic tile map, colored from the same neighborhood query Explore uses; every tile is a button."""
    by_name = {row["name"]: row for row in rows}
    styles = []
    with st.container(key="b311tiles"):
        for name, short, column, row_number, span in TILES:
            data = by_name.get(name)
            band = tile_band(data)
            _, _, background, color, edge = next(b for b in BANDS if b[0] == band)
            rate = data.get("on_time") if data else None
            value = f"{rate:.1%}" if band != "none" else ("Not enough data" if data else "No data")
            selected = name == choice
            label = f"**{short} ✓**  \n**{value}**" if selected else f"{short}  \n**{value}**"
            key = f"tile_{_slug(name)}"
            border = f"3px solid {ui.NAVY}" if selected else (f"2px solid {edge}" if band in ("low", "none") else f"1px solid {edge}")
            styles.append(f".st-key-{key} {{ grid-column: {column} / span {span}; grid-row: {row_number}; }} "
                          f".st-key-{key} button, .st-key-{key} button:hover, .st-key-{key} button:focus, .st-key-{key} button:active "
                          f"{{ background: {background} !important; border: {border} !important; }} "
                          f".st-key-{key} button p {{ color: {color} !important; }}")
            st.button(label, key=key, help=name, on_click=_pick_tile, args=(name,), width="stretch")
        st.html('<div class="b311-tile-note">Schematic, not to scale</div>')
    styles.append(".st-key-b311tiles > div:last-child { grid-column: 5 / span 2; grid-row: 6; }")
    st.html(f"<style>{' '.join(styles)}</style>")


def _legend(show_none):
    items = [b for b in BANDS if b[0] != "none" or show_none]
    spans = "".join(f'<span><i style="background:{bg};border:{"2px solid " + edge if key in ("low", "none") else "0"}"></i>'
                    f'{escape(label)}</span>' for key, label, bg, _, edge in items)
    st.html(f'<div class="b311-legend">{spans}</div>')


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
    """Top service types as design rows: name, blue bar sized by requests, 'count · % on time'."""
    types = pd.DataFrame(rows, columns=["name", "requests", "on_time"])
    if types.empty:
        st.info("No requests for this neighborhood.")
        return
    labels = type_labels(types)
    top = float(types["requests"].max()) or 1.0
    ui.bar_rows([(name, n / top, label, ui.BLUE) for name, n, label in zip(types["name"], types["requests"], labels)],
                wide=True, muted_values=True)


def _trend(source, choice, filters):
    here = pd.DataFrame(source.on_time_trend(filters)).assign(area=choice)
    city = pd.DataFrame(source.on_time_trend(Filters())).assign(area="Citywide")
    trend = pd.concat([here, city])
    if trend.empty:
        st.info("No monthly data for this neighborhood.")
        return
    trend["closed_on_time_pct"] = trend["on_time"] * 100
    lines = alt.Chart(trend).mark_line(strokeWidth=3).encode(
        x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0, grid=False, tickCount=5)),
        y=alt.Y("closed_on_time_pct:Q", title=None, scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("area:N", title=None, sort=[choice, "Citywide"],
                        scale=alt.Scale(domain=[choice, "Citywide"], range=[ui.NAVY, ui.LIGHT_BLUE]), legend=None),
        tooltip=["area:N", alt.Tooltip("month:T", format="%b %Y"),
                 alt.Tooltip("closed_on_time_pct:Q", title="% closed on time", format=".1f")],
    )
    target = pd.DataFrame({"target": [80], "label": ["80% target"]})
    rule = alt.Chart(target).mark_rule(color=ui.RED, strokeDash=[6, 4], strokeWidth=2).encode(y="target:Q")
    rule_label = alt.Chart(target).mark_text(color=ui.RED_TEXT, align="left", dx=4, dy=-7).encode(
        y="target:Q", x=alt.value(0), text="label:N")
    chart = ((lines + rule + rule_label).properties(height=220)
             .configure_axis(gridColor=ui.BORDER, domain=False, tickColor=ui.BORDER, labelColor=ui.MUTED, labelFontSize=12)
             .configure_view(stroke=None))
    st.altair_chart(chart, width="stretch")
    st.html(f'<div class="b311-legend"><span style="color:{ui.NAVY};font-weight:700">━ {escape(choice)}</span>'
            f'<span style="color:#4F86B8">━ Citywide</span><span style="color:{ui.RED_TEXT}">- - 80% target</span></div>')


def _period_line(source, settings):
    """'Jan 2024 – Nov 2026 · both 311 systems · latest data load Nov 30, 2026', from the data, never typed in."""
    first, last = data_period(settings)
    parts = [f"{first:%b %Y} – {last:%b %Y}" if first and last else "All available data", "both 311 systems"]
    try:
        as_of = source.data_as_of()
    except ServiceError:
        as_of = {}
    if as_of.get("loaded_at"):
        parts.append(f"latest data load {as_of['loaded_at']:%b %d, %Y}")
    return " · ".join(parts)


def _figures(source, settings, choice):
    filters = Filters(neighborhood=choice)
    st.html(f'<div class="b311-hood-head"><h2>{escape(choice)}</h2><span>{escape(_period_line(source, settings))}</span></div>')
    if settings.mode == "demo":
        ui.tag("demo", "Demo figures, not live data")
    _kpis(source.kpis(filters), source.kpis(Filters()), volume_rank(source.by_neighborhood(Filters()), choice))

    left, right = st.columns(2, gap="medium")
    with left, ui.card("types"):
        ui.heading(f"Most common requests in {choice}")
        _type_bars(source.by_service_type(filters))
        ui.note("Top 5 service types, with % closed on time.")
    with right, ui.card("trend"):
        ui.heading("On time each month vs. citywide")
        _trend(source, choice, filters)


def _hotspot(settings, choice):
    """The location map, unchanged: where inside the neighborhood requests close late or sit past their target."""
    with ui.card("hotspot"):
        ui.heading(f"Where in {choice} is service slow?")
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


def _next_steps(choice, pages):
    with ui.soft_panel("next"):
        ui.heading(f"Next steps for {choice}")
        for key, label in NEXT_STEPS:
            if pages and key in pages:
                st.page_link(pages[key], label=label)
            else:
                st.markdown(f"**{label}**")
                st.caption("Link connected when navigation is added.")
        ui.note("Predictions and Ask 311 can't filter by neighborhood yet; these links open them citywide.")


def _neighborhood_rows(settings):
    """Rows for the tile map: the same citywide neighborhood query Explore and Home use (cached)."""
    if settings is None:
        return [], None
    try:
        return analytics_for(settings).by_neighborhood(Filters()), None
    except ServiceError as exc:
        return [], str(exc)


def render(settings=None, pages=None):
    ui.apply_styles()
    st.html(HOOD_CSS)
    names = neighborhood_names(settings)
    current = st.session_state.get(SELECTED_KEY)
    rows, rows_error = _neighborhood_rows(settings)

    with ui.band("hood"):
        left, right = st.columns([1, 1.45], gap="large")
        with left:
            ui.page_intro("Neighborhood insights", "311 where you live",
                          "Pick a neighborhood on the map or from the list. Every number is shown next to the citywide figure.")
            choice = st.selectbox(
                "Neighborhood",
                names,
                # While the list is on screen its own state holds the choice (a tile click sets it too), so the
                # starting index is only used when arriving from another page.
                index=names.index(current) if current in names and "neighborhoods_pick" not in st.session_state else None,
                placeholder="Select a neighborhood",
                key="neighborhoods_pick",
                on_change=_remember_choice,
            )
            _legend(show_none=any(tile_band({row["name"]: row for row in rows}.get(name)) == "none" for name, *_ in TILES))
        with right:
            _tile_map(rows, choice)
            if rows_error:
                st.warning(rows_error)

    if choice is None:
        st.info("Choose a neighborhood on the map or from the list to see how 311 is working there.")
        return

    if settings is None:
        st.html(f'<div class="b311-hood-head"><h2>{escape(choice)}</h2></div>')
        ui.tag("placeholder", "No data source connected")
    else:
        try:
            _figures(analytics_for(settings), settings, choice)
        except ServiceError as exc:
            st.warning(str(exc))

    left, right = st.columns([1.9, 1], gap="medium")
    with left:
        _hotspot(settings, choice)
    with right:
        _next_steps(choice, pages)
