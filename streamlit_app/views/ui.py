"""Shared Boston 311 look (Round 3 / Hybrid 1): colors, header, footer and small UI pieces.

Every page calls apply_styles() and page_intro(); app.py calls header() and footer().
Text passed to these helpers is escaped, so it is safe to show data values.
"""
from html import escape

import pandas as pd
import streamlit as st

NAVY = "#091F2F"       # Charles Blue: header, footer, card top edges
BLUE = "#1871BD"       # Optimistic Blue: actions and data
RED = "#FB4D42"        # Freedom Trail Red: thin rules and "below target" only
RED_TEXT = "#B3261E"   # darker red that passes contrast for text
TINT = "#EAF3FB"       # light-blue panels
MUTED = "#58585B"      # secondary text
BORDER = "#E0E0E0"

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700;800&display=swap');
h1, h2, h3, .b311-eyebrow, .b311-brand {{ font-family: Montserrat, Arial, sans-serif !important; }}
.st-key-b311_header {{ background: {NAVY}; border-bottom: 4px solid {RED}; padding: 10px 18px; border-radius: 0 0 12px 12px; }}
.st-key-b311_header a, .st-key-b311_header p, .st-key-b311_header span {{ color: #FFFFFF !important; }}
.st-key-b311_footer {{ background: {NAVY}; color: #C9D6E0; padding: 14px 18px; border-radius: 12px; margin-top: 24px; }}
.st-key-b311_footer p {{ color: #C9D6E0 !important; font-size: 0.9rem; margin: 0; }}
.b311-brand {{ font-weight: 800; letter-spacing: 0.05em; text-transform: uppercase; color: #FFFFFF; font-size: 1.05rem; }}
.b311-eyebrow {{ font-weight: 700; font-size: 0.8rem; letter-spacing: 0.1em; text-transform: uppercase; color: {BLUE}; }}
.b311-purpose {{ font-size: 1.1rem; color: #2E4A5E; margin: 0 0 0.5rem 0; }}
.b311-kpi {{ border: 1px solid {BORDER}; border-top: 4px solid {NAVY}; border-radius: 16px; padding: 14px 18px; background: #FFFFFF; }}
.b311-kpi-alert {{ border-top-color: {RED}; }}
.b311-kpi-label {{ font-weight: 700; font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED}; }}
.b311-kpi-value {{ font-family: Montserrat, Arial, sans-serif; font-weight: 800; font-size: 1.9rem; color: {NAVY}; }}
.b311-chip {{ display: inline-block; background: {TINT}; border-radius: 999px; padding: 2px 10px; font-size: 0.85rem; color: #0C2639; }}
.b311-tag {{ display: inline-block; border-radius: 999px; padding: 2px 9px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }}
.b311-tag-proposed {{ background: #FFF4E5; color: #5C3800; }}
.b311-tag-placeholder {{ background: #F2F2F2; color: {MUTED}; }}
.b311-tag-demo {{ background: {TINT}; color: #0C2639; }}
/* Layout: one centered content column on every page. 1160px is a maximum, not a fixed width */
[data-testid="stMainBlockContainer"] {{ max-width: 1160px; margin-left: auto; margin-right: auto; padding: 4rem clamp(16px, 3vw, 32px) 3rem; }}
[data-testid="stMainBlockContainer"] h1 {{ font-size: clamp(2rem, 1.2rem + 2.6vw, 2.75rem); }}
@media (max-width: 640px) {{ .st-key-b311_header {{ padding: 10px 12px; gap: 2px 4px !important; }} }}
</style>
"""

_TAG_CLASSES = {"proposed": "b311-tag-proposed", "placeholder": "b311-tag-placeholder", "demo": "b311-tag-demo"}


def apply_styles():
    """Load the fonts and CSS. Call once per run, before drawing anything else."""
    st.html(_CSS)


def header(pages):
    """Navy header with the app name and one link per page (pages = list of st.Page)."""
    with st.container(key="b311_header", horizontal=True, vertical_alignment="center", gap="medium"):
        st.html('<span class="b311-brand">Boston 311 Insights</span>')
        for page in pages:
            st.page_link(page)


def footer():
    with st.container(key="b311_footer"):
        st.markdown("Boston 311 Insights · BA882 Team 5 · Data: City of Boston open 311 data · "
                    "Student project, not an official City of Boston service")


def page_intro(eyebrow, title, purpose):
    """Small blue label, page title, one-line purpose: the same top on every page."""
    st.html(f'<div class="b311-eyebrow">{escape(eyebrow)}</div>')
    st.title(title)
    st.html(f'<p class="b311-purpose">{escape(purpose)}</p>')


def kpi_card(label, value, chip=None):
    """Metric card with a navy top edge and an optional comparison chip such as 'city 84.1%'."""
    chip_html = f'<div style="margin-top:6px"><span class="b311-chip">{escape(chip)}</span></div>' if chip else ""
    st.html(f'<div class="b311-kpi"><div class="b311-kpi-label">{escape(label)}</div>'
            f'<div class="b311-kpi-value">{escape(str(value))}</div>{chip_html}</div>')


def tag(kind, text=None):
    """Small label: kind is 'proposed', 'placeholder' or 'demo'."""
    css = _TAG_CLASSES.get(kind, "b311-tag-placeholder")
    st.html(f'<span class="b311-tag {css}">{escape(text or kind)}</span>')


def on_time_text(rate, suffix=" on time"):
    """'84.3% on time', or 'No target date' when the rate is missing (None or NaN).

    Pass suffix="" for a table column that is already headed "Closed on time".

    A rate is missing when none of the closed requests had a target date (for example, a service type
    the city sets no deadline for), so an on-time share cannot be computed.
    """
    if rate is None or pd.isna(rate):
        return "No target date"
    return f"{rate:.1%}{suffix}"
