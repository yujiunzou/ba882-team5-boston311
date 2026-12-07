"""About page: how the app is built and what it cannot tell you.

Static text only. Follows the Round 3 About mockup.
"""
from html import escape

import streamlit as st

from views import ui
from views.home import data_period

PIPELINE = [
    ("1 · Collect", "Boston 311 data from the legacy and new systems, weekly via Airflow"),
    ("2 · Store", "Cloud Storage, then raw tables in BigQuery"),
    ("3 · Model", "dbt: staging → one unified request table → marts"),
    ("4 · Predict", "Train, register and serve the overdue-risk model on Cloud Functions"),
    ("5 · Explain", "Gemini on Vertex AI picks safe queries and summarizes results"),
    ("6 · Use", "This Streamlit app"),
]

DEFINITIONS = {
    "Closed on time": "Closed by the city's own target date (requests with a target date only)",
    "Median hours": "Typical time from opening to closing, closed requests only",
    "Open now": "Not closed, with a current status from the latest load",
    "Overdue": "Closed after, or still open past, the target date",
}

TEAM = ["Tzu-Chun (Andy) Chen", "Rita Feng", "Purnima Khemka", "Bill Odiase", "Yu-Jiun (Janice) Zou"]
DATA_URL = "https://data.boston.gov/dataset/311-service-requests"
REPO_URL = "https://github.com/yujiunzou/ba882-team5-boston311"

LIMITATIONS = [
    "Figures refresh weekly, not live. \"Open now\" and \"past target\" counts are as of the latest data load shown "
    "on each page.",
    "Requests from the City's old 311 system are a one-time copy whose statuses no longer update, so they are left "
    "out of \"open now\" counts.",
    "Recent months look better than they will end up, because slow requests from those months are still open.",
    "Neighborhoods come from each request's location and the City's boundaries, so they can differ from the "
    "neighborhood the City recorded. Under 1 in 100 requests have no usable location and use the City's label "
    "instead; requests with neither are left out of neighborhood views.",
    "Request volume reflects population and activity, not service quality.",
    "The prediction model learned from requests that had already closed and only knows details available when a "
    "request is created. Its score ranks requests for review; a High flag is not a prediction that a request will "
    "be late.",
    "The assistant answers only questions about the current open and overdue backlog, using a small set of "
    "read-only queries. Its summaries can be wrong, so check the table it shows, and answers may be unavailable "
    "when the AI service is busy.",
]


def _coverage(settings):
    """'Jan 2024 to Nov 2026' from the first and last request dates in the data (cached options query)."""
    first, last = data_period(settings)
    return f"{first:%b %Y} to {last:%b %Y}" if first and last else "all available data"


ABOUT_CSS = f"""<style>
.st-key-b311_section_22 h3 {{ border-bottom: 3px solid {ui.NAVY}; padding-bottom: 10px; }}
.b311-pipe {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 8px; }}
.b311-pipe div {{ background: {ui.TINT}; border-radius: 12px; padding: 12px; display: flex; flex-direction: column; gap: 4px;
  font-size: 14px; line-height: 1.45; color: {ui.INTRO}; }}
.b311-pipe div strong {{ font: 700 15px Montserrat, Arial, sans-serif; color: {ui.INK}; }}
.b311-pipe div.last {{ background: {ui.NAVY}; color: #C9D6E0; }}
.b311-pipe div.last strong {{ color: #FFFFFF; }}
.b311-dl {{ display: grid; grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.1fr); gap: 10px 16px; margin: 0; font-size: 15px; }}
.b311-dl dt {{ font-weight: 700; color: {ui.INK}; }}
.b311-dl dd {{ margin: 0; color: {ui.INTRO}; line-height: 1.45; }}
[class*="st-key-b311card_about"] {{ height: 100%; gap: 10px; }}
[class*="st-key-b311card_about"] p, .st-key-b311soft_limitations li {{ font-size: 16px; line-height: 1.55; color: {ui.INTRO}; }}
.st-key-b311card_about_ai {{ max-width: calc((100% - 2rem) / 3); }}
@media (max-width: 640px) {{ .st-key-b311card_about_ai {{ max-width: none; }} }}
.st-key-b311soft_limitations {{ padding: 24px; gap: 8px; }}
.b311-credits {{ font-size: 15px; line-height: 1.6; color: {ui.INTRO}; }}
</style>"""


def render(settings=None):
    ui.apply_styles()
    st.html(ABOUT_CSS)
    ui.page_intro(
        "About · data and methodology",
        "How this app is built, and what it can't tell you",
        "Boston 311 Insights is a student project for BA882 Deploying Analytics Pipelines at Boston University "
        "Questrom (Fall 2026). It turns the City of Boston's public 311 data into a weekly-refreshed warehouse, "
        "an overdue-risk model and a plain-language assistant.",
    )

    with st.container(key="b311_section_22", gap="small"):
        ui.heading("From raw requests to this app")
        tiles = "".join(f'<div class="{"last" if index == len(PIPELINE) - 1 else ""}"><strong>{escape(step)}</strong>'
                        f'{escape(text)}</div>' for index, (step, text) in enumerate(PIPELINE))
        st.html(f'<div class="b311-pipe">{tiles}</div>')

    first, second, third = st.columns(3, gap="medium")
    with first, ui.card("about_data"):
        ui.heading("The data")
        st.write("Boston moved 311 from a legacy system to a new one during 2025–26. We combine both into "
                 "one table and standardize service types and categories. Each request is placed in a neighborhood by "
                 "its location, using the City's neighborhood boundaries.")
        st.markdown(f"**Coverage:** {_coverage(settings)} · **Refresh:** weekly · **Main table:** fct_service_requests")
    with second, ui.card("about_defs"):
        ui.heading("Key definitions")
        items = "".join(f"<dt>{escape(term)}</dt><dd>{escape(meaning)}</dd>" for term, meaning in DEFINITIONS.items())
        st.html(f'<dl class="b311-dl">{items}</dl>')
    with third, ui.card("about_model"):
        ui.heading("The prediction model")
        st.write("An overdue-risk prediction model: it learns from past requests which ones missed their "
                 "target close date, then gives each open request a risk score from 0 to 1 for how likely it "
                 "is to run late. It uses only details known when a request is created: the service type and "
                 "category, the neighborhood, how the request was reported, which 311 system it came from, and "
                 "the month, weekday and hour it was opened (including whether it was a weekend).")
        st.write("The team's training pipeline compares several candidate models on recent data they haven't "
                 "seen, and the best one can replace the current model after it is approved and deployed. "
                 "Every score on the Predictions page shows the model version, feature set and threshold it used.")

    with ui.card("about_ai"):
        ui.heading("The AI assistant")
        st.write("Ask 311 answers one kind of question: how many requests are open, or open and past their "
                 "target date, right now, broken down by department, neighborhood or service type. For example: "
                 "\"Which neighborhoods have the most overdue open requests?\" Gemini picks one of a small set of "
                 "approved, read-only queries; the app runs it on the latest data, shows the top groups, and "
                 "Gemini summarizes only those rows. On the Predictions page, Gemini also writes short triage "
                 "notes about the scored requests.")
        st.write("It can't explain how 311 works, look up a single request, show past trends or make "
                 "forecasts, and it can be wrong. Always check the table it shows. No addresses or request IDs "
                 "are sent to Gemini.")

    with ui.soft_panel("limitations"):
        st.html(f'<h3 style="margin:0;font:700 22px Montserrat, Arial, sans-serif;color:{ui.INK}">Limitations</h3>')
        st.markdown("\n".join(f"- {item}" for item in LIMITATIONS))

    sources, team = st.columns(2, gap="large")
    with sources:
        ui.heading("Sources and credits")
        st.markdown(f"311 data: City of Boston, [311 Service Requests]({DATA_URL}) on the Analyze Boston open data portal  \n"
                    f"Code: [GitHub repository]({REPO_URL})")
    with team:
        ui.heading("Team 5")
        st.markdown(f"{' · '.join(TEAM)}  \nBA882 · Boston University Questrom · Fall 2026")
