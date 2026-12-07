"""Predictions page: Round 3 layout around the team's existing prediction features.

The two working tabs are Janice's views: planning.render (rank open requests) and risk.render (check one
request). Their scoring, ranking, validation and Gemini calls are unchanged; only how results are shown follows
the design. Both call the team's prediction Cloud Function through services/prediction.py, or demo fixtures when
OPS_MODE=demo. No neighborhood filter here by design.

"How well it works" from the design is left out for now: its numbers came from an earlier backtest, not the
deployed model. "Limits to keep in mind" takes its place below the tabs.
"""
import streamlit as st

from services.analytics import analytics_for
from services.settings import ServiceError
from views import planning, risk, ui

READ_A_SCORE = [
    ("Risk score, 0 to 1", "Higher means more likely to run late. Use it to rank requests, not as an exact chance."),
    ("High or low", "A request is High risk when its score is at or above the model's threshold."),
    ("Which requests", "Open, current requests in the new 311 system whose target date hasn't passed yet."),
]

LIMITS = [
    "Trained and tested on requests that had already closed.",
    "Uses request details known at creation (type, category, place, time, channel), not crew workload.",
    "A High flag is a reason to check a request first, not a prediction that it will be late.",
    "Scores use request data from the latest weekly load.",
    "Scores are not explanations: no per-request reasons are available.",
]

PRED_CSS = f"""<style>
[class*="st-key-b311panel_read"] {{ padding: 18px; gap: 6px; height: 100%; }}
.b311-read-title {{ font: 700 16px Montserrat, Arial, sans-serif; color: {ui.INK}; }}
.b311-read-text {{ font-size: 15px; line-height: 1.5; color: {ui.INTRO}; }}
[data-testid="stTabPanel"] h1 {{ font-size: 1.6rem !important; }}
.st-key-b311soft_limits {{ max-width: 720px; gap: 8px; }}
.b311-limits {{ margin: 0; padding-left: 18px; font-size: 15px; line-height: 1.55; color: {ui.INTRO}; }}
</style>"""


def _departments(settings):
    """Department names for the ranking filter: the same list as the Explore filters (empty if unavailable)."""
    try:
        return analytics_for(settings).options().get("departments") or []
    except (ServiceError, AttributeError, KeyError):
        return []


def render(settings, pages=None):
    ui.apply_styles()
    st.html(PRED_CSS)
    ui.page_intro(
        "Predictions · machine learning",
        "Which open requests may run late?",
        "Our model gives each open request a risk score for missing its target close date. Use it to decide what "
        "to look at first, not as a promise of what will happen.",
    )
    if settings.mode == "demo":
        ui.tag("demo", "Demo fixtures: scores are examples, not live predictions")

    for column, (title, text) in zip(st.columns(len(READ_A_SCORE), gap="medium"), READ_A_SCORE):
        with column, ui.panel(f"read_{title[:4].lower()}"):
            st.html(f'<div class="b311-read-title">{title}</div><div class="b311-read-text">{text}</div>')

    rank_tab, check_tab, model_tab = st.tabs(["Rank open requests", "Check one request", "About the model"])
    with rank_tab:
        planning.render(settings, _departments(settings))
    with check_tab:
        risk.render(settings)
    with model_tab:
        ui.heading("The model in use")
        if settings.mode == "demo":
            st.caption("Demo mode uses example scores, not the team's model.")
        elif settings.endpoint:
            st.caption("Every score in the other two tabs comes from the team's deployed prediction service "
                       "and shows the model version, feature set and registered threshold it used.")
        else:
            ui.tag("placeholder", "Prediction service not configured. Set OPS_PREDICTION_URL.")

    with ui.soft_panel("limits"):
        ui.heading("Limits to keep in mind")
        st.html('<ul class="b311-limits">' + "".join(f"<li>{item}</li>" for item in LIMITS) + "</ul>")
        if pages and "about" in pages:
            with st.container(key="b311link_method", width="content"):
                st.page_link(pages["about"], label="Methodology →")
