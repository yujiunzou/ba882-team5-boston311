"""About page: how the app is built and what it cannot tell you.

Static text only. Follows the Round 3 About mockup.
"""
import streamlit as st

from views import ui
from views.home import data_period

PIPELINE = [
    ("1 · Collect", "Boston 311 data from the legacy and new systems, weekly via Airflow"),
    ("2 · Store", "Cloud Storage, then raw tables in BigQuery"),
    ("3 · Model", "dbt: staging, one unified request table, then marts"),
    ("4 · Predict", "Overdue-risk model served from a Cloud Function"),
    ("5 · Explain", "Gemini on Vertex AI picks approved queries and summarizes the results"),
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
    "Legacy records are a frozen snapshot; their statuses are excluded from \"open now\" counts.",
    "Recent months look better than they will end up, because slow requests from those months are still open.",
    "Request volume reflects population and activity, not service quality.",
    "The model learned from requests that had already closed, and most high-risk flags still close on time.",
    "The assistant answers only a small set of backlog questions, and it can be wrong; always check the table it shows.",
]


def _coverage(settings):
    """'Jan 2024 to Nov 2026' from the first and last request dates in the data (cached options query)."""
    first, last = data_period(settings)
    return f"{first:%b %Y} to {last:%b %Y}" if first and last else "all available data"


def render(settings=None):
    ui.apply_styles()
    ui.page_intro(
        "About · data and methodology",
        "How this app is built, and what it can't tell you",
        "Boston 311 Insights is a student project for BA882 Deploying Analytics Pipelines at Boston University "
        "Questrom (Fall 2026). It turns the City of Boston's public 311 data into a weekly-refreshed warehouse, "
        "an overdue-risk model and a plain-language assistant.",
    )

    st.subheader("From raw requests to this app")
    for column, (step, text) in zip(st.columns(len(PIPELINE)), PIPELINE):
        with column:
            st.markdown(f"**{step}**")
            st.caption(text)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("The data")
            st.write("Boston moved 311 from a legacy system to a new one during 2025–26. We combine both into "
                     "one table and standardize service types and categories. Each request is placed in a neighborhood by "
                     "its location, using the City's neighborhood boundaries.")
            st.markdown("**Main table:** `fct_service_requests` · **Refresh:** weekly")
        with st.container(border=True):
            st.subheader("The prediction model")
            st.write("An overdue-risk prediction model: it learns from past requests which ones missed their "
                     "target close date, then gives each open request a score from 0 to 100% for how likely it "
                     "is to run late. It uses only details known when a request is created: the service type and "
                     "category, the neighborhood, how the request was reported, which 311 system it came from, and "
                     "the month, weekday and hour it was opened (including whether it was a weekend).")
            st.write("The team's training pipeline compares several candidate models on recent data they haven't "
                     "seen, and the best one can replace the current model after it is approved and deployed. "
                     "Every score on the Predictions page shows the model version, feature set and threshold it used.")
    with right:
        with st.container(border=True):
            st.subheader("Key definitions")
            for term, meaning in DEFINITIONS.items():
                st.markdown(f"**{term}:** {meaning}")
        with st.container(border=True):
            st.subheader("The AI assistant")
            st.write("Ask 311 answers one kind of question: how many requests are open, or open and past their "
                     "target date, right now, broken down by department, neighborhood or service type. For example: "
                     "\"Which neighborhoods have the most overdue open requests?\" Gemini picks one of a small set of "
                     "approved, read-only queries; the app runs it on the latest data, shows the top groups, and "
                     "Gemini summarizes only those rows. On the Predictions page, Gemini also writes short triage "
                     "notes about the scored requests.")
            st.write("It can't explain how 311 works, look up a single request, show past trends or make "
                     "forecasts, and it can be wrong. Always check the table it shows. No addresses or request IDs "
                     "are sent to Gemini.")

    st.subheader("Limitations")
    st.markdown("\n".join(f"- {item}" for item in LIMITATIONS))

    st.subheader("Sources and team")
    st.markdown(
        f"**Data:** City of Boston, [311 Service Requests]({DATA_URL}) on the Analyze Boston open data portal "
        f"· **Coverage:** {_coverage(settings)}  \n"
        f"**Code:** [GitHub repository]({REPO_URL})  \n"
        f"**Team 5:** {' · '.join(TEAM)}  \n"
        "BA882 · Boston University Questrom · Fall 2026"
    )
