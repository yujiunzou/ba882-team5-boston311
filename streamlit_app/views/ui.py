"""Shared Boston 311 look (Round 3 / Hybrid 1): colors, header, footer and small UI pieces.

Every page calls apply_styles() and page_intro(); app.py calls header() and footer().
Text passed to these helpers is escaped, so it is safe to show data values.

Sizes, weights and colors follow the approved Round 3 design boards (F-Home … F-About).
"""
import base64
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

NAVY = "#091F2F"       # Charles Blue: header, footer, card top edges
BLUE = "#1871BD"       # Optimistic Blue: actions and data
LIGHT_BLUE = "#9CC3E6"  # second data color (80–85% tiles, legacy system, citywide line)
RED = "#FB4D42"        # Freedom Trail Red: thin rules and "below target" only
RED_TEXT = "#B3261E"   # darker red that passes contrast for text
INK = "#0C2639"        # body text
INTRO = "#2E4A5E"      # intro and secondary text
TINT = "#EAF3FB"       # light-blue bands and panels
TINT_2 = "#F2F7FC"     # lighter panels (entry cards, Next steps, Limits)
GREY_PANEL = "#F7F9FB"  # Suggested review, Ask answers
MUTED = "#58585B"      # notes and captions
BORDER = "#E0E0E0"

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700;800&display=swap');
h1, h2, h3, .b311-eyebrow, .b311-brand {{ font-family: Montserrat, Arial, sans-serif !important; }}

/* Page frame. Streamlit's own top bar is empty (toolbarMode = "minimal"); it is hidden so the navy header starts at
   the top of the window and nothing invisible sits over the nav links. */
[data-testid="stHeader"] {{ display: none; }}
[data-testid="stMain"] {{ overflow-x: hidden; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1160px; margin-left: auto; margin-right: auto;
  padding: 0 clamp(16px, 3vw, 32px); min-height: 100vh; display: flex; flex-direction: column; }}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{ flex: 1 1 auto; }}

/* Full-width bands: the color runs edge to edge, the content stays in the page column. */
.st-key-b311_header, [class*="st-key-b311band_"], .b311-footer {{ position: relative; isolation: isolate; }}
.st-key-b311_header::before, [class*="st-key-b311band_"]::before, .b311-footer::before {{ content: ""; position: absolute;
  top: 0; bottom: 0; left: calc(50% - 50vw); right: calc(50% - 50vw); z-index: -1; }}

/* Header: square, full width, 4px red rule, 311 badge, white pill for the current page */
.st-key-b311_header {{ padding: 14px 0 18px; }}
.st-key-b311_header::before {{ background: {NAVY}; border-bottom: 4px solid {RED}; }}
.st-key-b311_header a, .st-key-b311_header p, .st-key-b311_header span {{ color: #FFFFFF !important; }}
.st-key-b311_header [data-testid="stPageLink-NavLink"] {{ padding: 9px 14px; border-radius: 999px; background: transparent; }}
.st-key-b311_header [data-testid="stPageLink-NavLink"]:hover {{ background: rgba(255,255,255,0.12); }}
.st-key-b311_header [data-testid="stPageLink-NavLink"] p {{ font: 600 15px 'Source Sans 3', 'Source Sans', Arial, sans-serif; }}
.st-key-b311_nav_active [data-testid="stPageLink-NavLink"], .st-key-b311_nav_active [data-testid="stPageLink-NavLink"]:hover {{ background: #FFFFFF; }}
.st-key-b311_nav_active [data-testid="stPageLink-NavLink"] p {{ color: {NAVY} !important; }}
.b311-brand {{ display: flex; align-items: center; gap: 12px; color: #FFFFFF; }}
.b311-badge {{ width: 40px; height: 40px; flex: 0 0 40px; border: 3px solid #FFFFFF; box-sizing: border-box; display: flex;
  align-items: center; justify-content: center; font: 800 14px Montserrat, Arial, sans-serif; }}
.b311-brand-name {{ font: 800 17px Montserrat, Arial, sans-serif; letter-spacing: 0.05em; text-transform: uppercase; }}
.b311-tagline {{ font-size: 13px; color: #C9D6E0 !important; font-family: 'Source Sans 3', 'Source Sans', Arial, sans-serif; }}

/* Footer: square, full width, credit on the left, status on the right */
.b311-footer {{ color: #C9D6E0; padding: 22px 0 calc(22px + env(safe-area-inset-bottom, 0px)); margin-top: 32px; font-size: 14px;
  line-height: 1.5; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px 24px; }}
.b311-footer::before {{ background: {NAVY}; }}
.b311-footer-mode {{ flex-basis: 100%; color: #8FA5B6; font-size: 13px; }}
/* The footer sits at the bottom of the window on short pages and touches the bottom edge on all pages. */
[data-testid="stElementContainer"]:has(.b311-footer) {{ margin-top: auto; }}

/* Typography from the design boards */
[data-testid="stMainBlockContainer"] h1 {{ font-weight: 800; font-size: clamp(28px, 1.3rem + 2vw, 36px); line-height: 1.15;
  padding: 0; margin: 0; color: {INK}; letter-spacing: 0; }}
[data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3 {{ font-weight: 700; font-size: 20px; line-height: 1.25;
  padding: 0; margin: 0; color: {INK}; }}
[data-testid="stHeading"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
.st-key-b311_section h3 {{ font-size: 26px; }}
.st-key-b311_section_22 h3 {{ font-size: 22px; }}
.b311-eyebrow {{ font-weight: 700; font-size: 13px; letter-spacing: 0.1em; text-transform: uppercase; color: {BLUE}; }}
.b311-purpose {{ font-size: 18px; line-height: 1.5; color: {INTRO}; margin: 2px 0 0; max-width: 780px; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {MUTED}; }}
[data-testid="stWidgetLabel"] p {{ font: 700 12px Montserrat, Arial, sans-serif !important; letter-spacing: 0.08em; text-transform: uppercase;
  color: {INK}; }}
.b311-label {{ font: 700 12px Montserrat, Arial, sans-serif; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED}; }}
.b311-note {{ font-size: 13px; color: {MUTED}; margin: 0; }}

/* Cards and panels. A card is a keyed container (ui.card); a panel is a tinted area without a border. */
[class*="st-key-b311card_"] {{ border: 1px solid {BORDER}; border-radius: 16px; padding: 22px; background: #FFFFFF; }}
[class*="st-key-b311cardtop_"] {{ border: 1px solid {BORDER}; border-top: 4px solid {NAVY}; border-radius: 16px; padding: 22px; background: #FFFFFF; }}
/* Cards side by side in a row end together, as in the design */
[data-testid="stColumn"] [data-testid="stLayoutWrapper"]:has(> [class*="st-key-b311card_"]),
[data-testid="stColumn"] [data-testid="stLayoutWrapper"]:has(> [class*="st-key-b311panel_read"]) {{ flex: 1 1 auto; }}
[class*="st-key-b311panel_"] {{ background: {TINT}; border-radius: 16px; padding: 18px; }}
[class*="st-key-b311soft_"] {{ background: {TINT_2}; border-radius: 16px; padding: 22px; }}
[class*="st-key-b311grey_"] {{ background: {GREY_PANEL}; border-radius: 12px; padding: 16px 18px; }}
/* Inputs inside tinted panels: white fields with a light-blue edge, as drawn */
[class*="st-key-b311panel_"] [data-testid="stSelectbox"] [role="group"], [class*="st-key-b311panel_"] [data-testid="stDateInputField"],
[class*="st-key-b311panel_"] [data-testid="stNumberInputContainer"], [class*="st-key-b311panel_"] [data-testid="stTextInputRootElement"] {{
  background: #FFFFFF !important; border-color: {LIGHT_BLUE} !important; border-radius: 10px !important; }}

.b311-kpi {{ border: 1px solid {BORDER}; border-top: 4px solid {NAVY}; border-radius: 16px; padding: 18px 20px; background: #FFFFFF; }}
.b311-kpi-alert {{ border-top-color: {RED}; }}
.b311-kpi-label {{ font-family: Montserrat, Arial, sans-serif; font-weight: 700; font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED}; }}
.b311-kpi-value {{ font-family: Montserrat, Arial, sans-serif; font-weight: 800; font-size: 30px; color: {INK}; margin-top: 6px; line-height: 1.2; }}
.b311-chip {{ display: inline-block; background: {TINT}; border-radius: 999px; padding: 3px 10px; font-size: 14px; color: {INK}; }}
.b311-tag {{ display: inline-block; border-radius: 999px; padding: 2px 9px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }}
.b311-tag-proposed {{ background: #FFF4E5; color: #5C3800; }}
.b311-tag-placeholder {{ background: #F2F2F2; color: {MUTED}; }}
.b311-tag-demo {{ background: {TINT}; color: {INK}; }}

/* Bar rows (design: name, bar, value), used instead of charts with axes */
.b311-rows {{ display: flex; flex-direction: column; gap: 7px; font-size: 14px; color: {INK}; }}
.b311-row {{ display: grid; grid-template-columns: minmax(0, 160px) minmax(0, 1fr) auto; gap: 10px; align-items: center; }}
.b311-row-wide {{ grid-template-columns: minmax(0, 170px) minmax(0, 1fr) auto; font-size: 15px; gap: 10px; }}
.b311-row span:last-child {{ text-align: right; white-space: nowrap; }}
.b311-row-muted span:last-child {{ color: {MUTED}; }}
.b311-bar {{ height: 12px; border-radius: 3px; }}
.b311-rows .b311-label {{ margin-top: 4px; }}

/* Static tables (st.table): light rows, small uppercase headers, numbers right-aligned */
[data-testid="stTable"] table {{ border: 0; font-size: 15px; }}
[data-testid="stTable"] th {{ font: 700 12px Montserrat, Arial, sans-serif; letter-spacing: 0.06em; text-transform: uppercase; color: {MUTED};
  background: transparent; border: 0; padding: 8px; }}
[data-testid="stTable"] td {{ border: 0; border-top: 1px solid {BORDER}; padding: 9px 8px; color: {INK}; }}
[data-testid="stTable"] th:not(:first-child), [data-testid="stTable"] td:not(:first-child) {{ text-align: right !important; }}
[data-testid="stTable"] > div, [data-testid="stTable"] {{ border: 0; }}

/* HTML tables drawn by the app (Predictions ranking, Ask evidence) */
.b311-table-wrap {{ overflow-x: auto; }}
.b311-table {{ width: 100%; border-collapse: collapse; font-size: 15px; color: {INK}; }}
.b311-table th {{ text-align: left; font: 700 12px Montserrat, Arial, sans-serif; letter-spacing: 0.06em; text-transform: uppercase; color: {MUTED};
  padding: 12px; }}
.b311-table td {{ padding: 12px; border-top: 1px solid {BORDER}; vertical-align: middle; }}
.b311-table .num {{ text-align: right; }}

/* The pill toggle drawn next to chart titles */
[class*="st-key-b311toggle_"] [data-testid="stButtonGroup"] {{ background: #F2F2F2; border-radius: 999px; padding: 3px; width: fit-content; }}
[class*="st-key-b311toggle_"] button {{ border: 0 !important; padding: 0 12px; border-radius: 999px !important; min-height: 36px; background: transparent; color: {INK}; }}
[class*="st-key-b311toggle_"] button[aria-checked="true"] {{ background: {NAVY} !important; color: #FFFFFF !important; }}
[class*="st-key-b311toggle_"] button p {{ font: 600 14px 'Source Sans 3', 'Source Sans', Arial, sans-serif; }}

/* Small page links styled as the design's bold blue text links */
[class*="st-key-b311link_"] [data-testid="stPageLink-NavLink"] {{ padding: 0; background: transparent; }}
[class*="st-key-b311link_"] [data-testid="stPageLink-NavLink"] p {{ color: {BLUE}; font-weight: 700; font-size: 16px; text-decoration: underline; }}
[class*="st-key-b311link_"] [data-testid="stPageLink-NavLink"]:hover p {{ color: {INK}; }}

@media (max-width: 640px) {{
  .st-key-b311_header {{ padding: 10px 0 14px; gap: 2px 4px !important; }}
  .st-key-b311_header [data-testid="stPageLink-NavLink"] {{ padding: 6px 10px; }}
  .st-key-b311card_hood_bars [data-testid="stHorizontalBlock"] {{ row-gap: 14px !important; }}
  .b311-row, .b311-row-wide {{ grid-template-columns: minmax(0, 120px) minmax(0, 1fr) auto; font-size: 14px; }}
}}
</style>
"""

_TAG_CLASSES = {"proposed": "b311-tag-proposed", "placeholder": "b311-tag-placeholder", "demo": "b311-tag-demo"}


def apply_styles():
    """Load the fonts and CSS. Call once per run, before drawing anything else."""
    st.html(_CSS)


def header(pages, current=None, tagline=False):
    """Full-width navy header: 311 badge, app name, one link per page, the current page as a white pill.

    pages is the list of st.Page objects; current is the page being shown (the white pill). tagline adds
    the design's Home-only line under the name.
    """
    with st.container(key="b311_header", horizontal=True, vertical_alignment="center", gap="small"):
        line = ('<span class="b311-tagline">A student civic-tech project · not an official City service</span>'
                if tagline else "")
        st.html(f'<div class="b311-brand"><span class="b311-badge">311</span><span><span class="b311-brand-name">'
                f'Boston 311 Insights</span><br>{line}</span></div>' if line else
                '<div class="b311-brand"><span class="b311-badge">311</span>'
                '<span class="b311-brand-name">Boston 311 Insights</span></div>')
        st.space("stretch")
        for index, page in enumerate(pages):
            active = current is not None and page.url_path == current.url_path
            with st.container(key="b311_nav_active" if active else f"b311_nav_{index}", width="content"):
                st.page_link(page)


FAVICON = Path(__file__).with_name("favicon.png")  # the approved navy 311 circle from Ask, 128 px


def footer(mode_line=""):
    """Full-width navy footer: credit on the left, status on the right, the data source on its own line."""
    mode = f'<span class="b311-footer-mode">{escape(mode_line)}</span>' if mode_line else ""
    st.html('<div class="b311-footer"><span>Boston 311 Insights · BA882 Team 5 · Data: City of Boston open 311 data</span>'
            f'<span>Student project · not an official City of Boston service</span>{mode}</div>')


def page_intro(eyebrow, title, purpose):
    """Small blue label, page title, one-line purpose: the same top on every page."""
    st.html(f'<div class="b311-eyebrow">{escape(eyebrow)}</div>')
    st.title(title, anchor=False)
    st.html(f'<p class="b311-purpose">{escape(purpose)}</p>')


def card(name, top=False):
    """A white card with a light border (top=True adds the navy top edge). Use as a context manager."""
    return st.container(key=f"b311cardtop_{name}" if top else f"b311card_{name}")


def panel(name):
    """Light-blue panel (filters, score cards, hero areas inside a page)."""
    return st.container(key=f"b311panel_{name}")


def soft_panel(name):
    """Lighter blue panel without a border (entry cards, Next steps, Limits)."""
    return st.container(key=f"b311soft_{name}")


def band(name):
    """Full-width light-blue band under the header (Home and Neighborhoods heroes)."""
    return st.container(key=f"b311band_{name}")


def heading(text):
    """Section title (20px, weight 700) without Streamlit's link icon."""
    st.subheader(text, anchor=False)


def kpi_card(label, value, chip=None):
    """Metric card with a navy top edge and an optional comparison chip such as 'city 84.1%'."""
    chip_html = f'<div style="margin-top:6px"><span class="b311-chip">{escape(chip)}</span></div>' if chip else ""
    st.html(f'<div class="b311-kpi"><div class="b311-kpi-label">{escape(label)}</div>'
            f'<div class="b311-kpi-value">{escape(str(value))}</div>{chip_html}</div>')


def bar_rows(rows, wide=False, muted_values=False):
    """Design bar rows: label, bar, value. rows = [(label, share 0–1, value text, color)] or a str for a group label.

    Values are escaped. share sets the bar width as a fraction of the available track.
    """
    parts = []
    row_class = "b311-row b311-row-wide" if wide else "b311-row"
    if muted_values:
        row_class += " b311-row-muted"
    for row in rows:
        if isinstance(row, str):
            parts.append(f'<div class="b311-label">{escape(row)}</div>')
            continue
        label, share, value, color = row
        width = max(0.0, min(1.0, float(share or 0))) * 100
        parts.append(f'<div class="{row_class}"><span>{escape(str(label))}</span>'
                     f'<div class="b311-bar" style="width:{width:.1f}%;background:{color}"></div>'
                     f'<span>{escape(str(value))}</span></div>')
    st.html(f'<div class="b311-rows">{"".join(parts)}</div>')


def svg_img(svg, size):
    """Show an inline SVG drawing. st.html removes <svg> elements, so the same markup is passed as an image."""
    data = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" width="{size}" height="{size}" alt="" aria-hidden="true">'


def note(text):
    """Small grey note under a section (13px, #58585B)."""
    st.html(f'<p class="b311-note">{escape(text)}</p>')


def tag(kind, text=None):
    """Small label: kind is 'proposed', 'placeholder' or 'demo'."""
    css = _TAG_CLASSES.get(kind, "b311-tag-placeholder")
    st.html(f'<span class="b311-tag {css}">{escape(text or kind)}</span>')


def on_time_text(rate, suffix=" on time"):
    """'84.3% on time', or 'No target date' when the rate is missing (None or NaN).

    Pass suffix="" for a table column that is already headed "On time".

    A rate is missing when none of the closed requests had a target date (for example, a service type
    the city sets no deadline for), so an on-time share cannot be computed.
    """
    if rate is None or pd.isna(rate):
        return "No target date"
    return f"{rate:.1%}{suffix}"
