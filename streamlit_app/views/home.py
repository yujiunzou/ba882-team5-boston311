"""Home page (placeholder): the neighborhood-first landing page from Round 3 / Hybrid 1.

The picker stores the choice in st.session_state["b311_neighborhood"] so the Neighborhoods
page can read it. "Citywide at a glance" comes from services/analytics.py: live BigQuery figures in
live mode, labelled demo figures in demo mode, and "—" when no data source is available.
`pages` is an optional dict of st.Page objects that app.py passes in once navigation is wired up.
"""
from datetime import timedelta
from html import escape
from zoneinfo import ZoneInfo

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
# Weekly AI insights: flagged as outdated when the app has requests this many days newer than the
# figures the insight was written from (the GenAI DAG runs right after each weekly dbt run).
STALE_DAYS = 7
BOSTON = ZoneInfo("America/New_York")

# The design's entry cards, with its three line icons copied exactly (F-Home.dc.html, 34px navy strokes).
ENTRY_CARDS = [
    ("explore", "Explore Boston 311", "Citywide trends, and how your neighborhood compares.",
     '<path d="M6 34V6M6 34h28M12 26l7-8 6 5 9-11"></path>'),
    ("predictions", "Predictions", "A model flags open requests likely to miss their target date.",
     '<circle cx="20" cy="21" r="13"></circle><path d="M20 13v8l6 4"></path>'),
    ("ask", "Ask 311", "Ask about today's open and overdue backlog in plain language.",
     '<path d="M5 8h30v19H17l-8 7v-7H5z"></path>'),
]
INTRO = ("Every pothole, streetlight and missed pickup reported to 311 tells a story about city services. "
         "See how quickly the city responds to requests where you live, how that compares with Boston as a whole, "
         "and which open requests may run late.")

HOME_CSS = f"""<style>
.st-key-b311band_home {{ padding: 52px 0 48px; margin-top: -1rem; }}
.st-key-b311band_home::before {{ background: {ui.TINT}; }}
.st-key-b311band_home h1 {{ font-size: clamp(30px, 1.4rem + 2.4vw, 42px) !important; }}
.st-key-b311band_home .b311-purpose {{ font-size: 20px; }}
.st-key-home_neighborhood_pick [data-testid="stSelectbox"] [role="group"] {{ min-height: 54px; border: 2px solid {ui.BLUE} !important;
  border-radius: 12px !important; background: #FFFFFF !important; font-size: 18px; }}
.st-key-home_see button {{ min-height: 54px; border-radius: 12px; background: {ui.BLUE}; border-color: {ui.BLUE}; width: 100%; }}
.st-key-home_see button p {{ font: 700 16px Montserrat, Arial, sans-serif; }}
.st-key-b311cardtop_glance {{ border: 0; border-top: 4px solid {ui.NAVY}; padding: 22px; gap: 14px; }}
.b311-glance {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
.b311-glance-value {{ font: 800 28px Montserrat, Arial, sans-serif; color: {ui.INK}; }}
.b311-glance-label {{ font-size: 14px; color: {ui.MUTED}; }}
.b311-hood {{ border: 1px solid {ui.BORDER}; border-radius: 16px; overflow: hidden; background: #FFFFFF; height: 100%; }}
.b311-hood-edge {{ height: 6px; background: {ui.BLUE}; }}
.b311-hood.b311-kpi-alert .b311-hood-edge {{ background: {ui.RED}; }}
.b311-hood-body {{ padding: 18px 20px; display: flex; flex-direction: column; gap: 6px; }}
.b311-hood-name {{ font: 700 18px Montserrat, Arial, sans-serif; color: {ui.INK}; }}
.b311-hood-rate {{ font-size: 28px; font-weight: 700; color: {ui.INK}; line-height: 1.2; }}
.b311-hood-rate span, .b311-hood-detail {{ font-size: 15px; font-weight: 400; color: {ui.MUTED}; }}
[class*="st-key-b311soft_entry"] {{ position: relative; padding: 22px; gap: 10px; }}
[class*="st-key-b311soft_entry"]:hover {{ background: {ui.TINT}; }}
[class*="st-key-b311soft_entry"] [data-testid="stPageLink-NavLink"] {{ padding: 0; background: transparent; position: static; }}
[class*="st-key-b311soft_entry"] [data-testid="stPageLink-NavLink"]::after {{ content: ""; position: absolute; inset: 0; border-radius: 16px; }}
[class*="st-key-b311soft_entry"] [data-testid="stPageLink-NavLink"] p, .b311-entry-title {{ font: 700 13px Montserrat, Arial, sans-serif !important;
  letter-spacing: 0.08em; text-transform: uppercase; color: {ui.INK} !important; }}
.b311-entry-text {{ font-size: 17px; line-height: 1.5; color: {ui.INTRO}; margin: 0; }}
.st-key-b311link_all {{ margin-left: auto; }}
.st-key-b311cardtop_insights {{ border: 0; border-top: 4px solid {ui.NAVY}; padding: 22px; gap: 10px; }}
.b311-insight-cols {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 28px; }}
@media (max-width: 760px) {{ .b311-insight-cols {{ grid-template-columns: 1fr; gap: 16px; }} }}
.b311-insight-cols ul {{ margin: 6px 0 0; padding-left: 20px; }}
.b311-insight-cols li {{ font-size: 16px; line-height: 1.5; color: {ui.INK}; margin-bottom: 6px; }}
.b311-insight-week {{ font: 700 13px Montserrat, Arial, sans-serif; letter-spacing: 0.08em; text-transform: uppercase;
  color: {ui.BLUE}; margin-bottom: 14px; }}
.b311-insight-old {{ color: {ui.RED_TEXT}; text-transform: none; letter-spacing: 0; font-weight: 600; }}
</style>"""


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
    """Design card: colored top edge (blue, or red below target), name, on-time rate, median hours vs citywide."""
    detail = f"{row['median_hours']:.1f} median hours" if row.get("median_hours") is not None else "median hours —"
    if city_median is not None:
        detail += f" · citywide {city_median:.1f}"
    alert = " b311-kpi-alert" if row["on_time"] < TARGET else ""
    st.html(f'<div class="b311-hood{alert}"><div class="b311-hood-edge"></div><div class="b311-hood-body">'
            f'<div class="b311-kpi-label">{escape(slot)}</div>'
            f'<div class="b311-hood-name">{escape(row["name"])}</div>'
            f'<div class="b311-hood-rate">{row["on_time"]:.1%} <span>on time</span></div>'
            f'<div class="b311-hood-detail">{escape(detail)}</div></div></div>')


def _glance(settings, kpis, pages):
    """Citywide comparison cards. They never depend on the neighborhood picked above."""
    with st.container(key="b311_section", gap="medium"):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            ui.heading("Neighborhoods at a glance")
            if pages and "neighborhoods" in pages:
                with st.container(key="b311link_all", width="content"):
                    st.page_link(pages["neighborhoods"], label="All neighborhoods →")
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
        span = (f", {period['first']:%b %Y} – {period['last']:%b %Y}"
                if period.get("first") and period.get("last") else "")
        st.caption(f"Red top edge = below {TARGET:.0%} closed on time. Highest and lowest among neighborhoods with at "
                   f"least {MIN_RATED:,} rated requests{span}.")
        if settings.mode == "demo":
            ui.tag("demo", "Demo figures, not live data")


def _glance_card(settings, period_start):
    """'Citywide at a glance': one white card with a navy top edge and four figures, as in the design."""
    kpis, as_of, error = _citywide(settings)
    with ui.card("glance", top=True):
        figures = zip(_figures(kpis), ["requests opened", "closed on time", "median hours to close", "open right now"])
        cells = "".join(f'<div><div class="b311-glance-value">{escape(value)}</div>'
                        f'<div class="b311-glance-label">{label}</div></div>' for value, label in figures)
        st.html(f'<div class="b311-kpi-label">Citywide at a glance</div><div class="b311-glance">{cells}</div>')
        if error:
            st.warning(error)
        elif settings is None:
            ui.tag("placeholder", "No data source connected")
        elif settings.mode == "demo":
            ui.tag("demo", "Demo figures, not live data")
        elif as_of and as_of.get("loaded_at"):
            st.caption(f"{since_label(period_start)} · latest data load {as_of['loaded_at']:%b %d, %Y} · "
                       f"newest request {as_of['latest_opened']:%b %d, %Y}")
    return kpis


def week_label(insight):
    """'Week of Nov 23 – 29, 2026' from week_start and the exclusive week end."""
    start, end = insight["week_start"], insight["week_end_exclusive"] - timedelta(days=1)
    if start.month == end.month:
        return f"Week of {start:%b} {start.day} – {end.day}, {end.year}"
    return f"Week of {start:%b} {start.day} – {end:%b} {end.day}, {end.year}"


def generated_label(moment):
    """'Dec 7, 2026, 10:31 PM' in Boston time."""
    local = moment.astimezone(BOSTON)
    return f"{local:%b} {local.day}, {local.year}, {local.hour % 12 or 12}:{local:%M} {local:%p}"


def insight_outdated(insight, latest_opened):
    """True when the app has requests more than STALE_DAYS newer than the figures behind the insight."""
    seen = insight.get("latest_source_date")
    return bool(seen and latest_opened and (latest_opened - seen).days > STALE_DAYS)


def _weekly_insights(settings, latest_opened):
    """Newest row of genai_weekly_insights (written weekly by the GenAI DAG). Read-only; Gemini is not called."""
    if settings is None:
        return
    with st.container(key="b311_insights_section", gap="small"):
        ui.heading("Weekly AI insights")
        try:
            # getattr: data sources without the method (older fakes) count as "not available"
            reader = getattr(analytics_for(settings), "latest_insight", None)
            insight = reader() if reader else None
        except ServiceError:
            insight = None
        if not insight or not (insight.get("key_findings") or insight.get("recommendations")):
            ui.note("Weekly AI insights appear here after the weekly pipeline has run.")
            return
        old = insight_outdated(insight, latest_opened)
        with ui.card("insights", top=True):
            status = (' · <span class="b311-insight-old">from an earlier week; newer data has loaded since</span>'
                      if old else "")
            items = lambda rows: "".join(f"<li>{escape(str(row))}</li>" for row in rows or [])
            st.html(f'<div class="b311-insight-week">{escape(week_label(insight))}{status}</div>'
                    f'<div class="b311-insight-cols">'
                    f'<div><div class="b311-kpi-label">Key findings</div><ul>{items(insight.get("key_findings"))}</ul></div>'
                    f'<div><div class="b311-kpi-label">Recommendations</div><ul>{items(insight.get("recommendations"))}</ul></div>'
                    f'</div>')
            if settings.mode == "demo":
                ui.tag("demo", "Demo insight, not live data")
            else:
                when = f"Generated {generated_label(insight['generated_at'])}" if insight.get("generated_at") else ""
                st.caption(" · ".join(part for part in [
                    "Written by Gemini from that week's 311 figures", when,
                    "suggestions for review, not decisions"] if part))


def _entry_cards(pages):
    """Three light-blue cards with the design's icons; the whole card links to its page."""
    for column, (key, title, text, icon) in zip(st.columns(len(ENTRY_CARDS), gap="medium"), ENTRY_CARDS):
        with column, ui.soft_panel(f"entry_{key}"):
            st.html(ui.svg_img(f'<svg xmlns="http://www.w3.org/2000/svg" width="34" height="34" viewBox="0 0 40 40" '
                               f'fill="none" stroke="{ui.NAVY}" stroke-width="3">{icon}</svg>', 34))
            if pages and key in pages:
                st.page_link(pages[key], label=title)
            else:
                st.html(f'<div class="b311-entry-title">{escape(title)}</div>')
            st.html(f'<p class="b311-entry-text">{escape(text)}</p>')


def render(settings=None, pages=None):
    ui.apply_styles()
    st.html(HOME_CSS)
    period_start, period_end = data_period(settings)
    years = years_label(period_start, period_end)

    with ui.band("home"):
        left, right = st.columns([1.6, 1], gap="large", vertical_alignment="center")
        with left:
            ui.page_intro(f"City of Boston 311 data · {years}" if years else "City of Boston 311 data",
                          "How is 311 working in your neighborhood?", INTRO)
            current = st.session_state.get(SELECTED_KEY)
            names = neighborhood_names(settings)
            pick, go = st.columns([1.7, 1], vertical_alignment="bottom")
            with pick:
                choice = st.selectbox("Your neighborhood", names,
                                      index=names.index(current) if current in names else None,
                                      placeholder="Select a neighborhood", key="home_neighborhood_pick")
            with go, st.container(key="home_see"):
                clicked = st.button("See my neighborhood", type="primary", disabled=choice is None)
            if clicked:
                st.session_state[SELECTED_KEY] = choice
                if pages and "neighborhoods" in pages:
                    st.switch_page(pages["neighborhoods"])
                st.info(f"Saved {choice}. The Neighborhoods page is connected in a later step.")
        with right:
            kpis = _glance_card(settings, period_start)

    _glance(settings, kpis, pages)
    _weekly_insights(settings, period_end)
    _entry_cards(pages)
