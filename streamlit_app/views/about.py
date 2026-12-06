"""About page (placeholder): how the app is built and what it cannot tell you.

Static text only. Follows the Round 3 About mockup; team and source links are filled in later.
"""
import streamlit as st

from views import ui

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

LIMITATIONS = [
    "Legacy records are a frozen snapshot; their statuses are excluded from \"open now\" counts.",
    "Recent months look better than they will end up, because slow requests from those months are still open.",
    "Request volume reflects population and activity, not service quality.",
    "The model learned from requests that had already closed, and most high-risk flags still close on time.",
    "The assistant answers only a small set of backlog questions, and it can be wrong; always check the table it shows.",
]


def render(settings=None):
    ui.apply_styles()
    ui.page_intro(
        "About · data and methodology",
        "How this app is built, and what it can't tell you",
        "Boston 311 Insights is a BA882 student project that turns the City of Boston's public 311 data "
        "into a weekly-refreshed warehouse, an overdue-risk model and a plain-language assistant.",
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
                     "one table, standardize service types and categories, and group neighborhoods consistently.")
            st.markdown("**Main table:** `fct_service_requests` · **Refresh:** weekly")
        with st.container(border=True):
            st.subheader("The prediction model")
            st.write("A classifier trained on past requests, using only details known when a request is created.")
            ui.tag("placeholder", "Model details added in Phase 5")
    with right:
        with st.container(border=True):
            st.subheader("Key definitions")
            for term, meaning in DEFINITIONS.items():
                st.markdown(f"**{term}:** {meaning}")
        with st.container(border=True):
            st.subheader("The AI assistant")
            st.write("Gemini turns a question into one of a small set of approved, read-only queries. "
                     "The app runs the query, shows the rows, and Gemini summarizes only those rows.")

    st.subheader("Limitations")
    st.markdown("\n".join(f"- {item}" for item in LIMITATIONS))

    st.subheader("Sources and team")
    ui.tag("placeholder", "Links and team names added later")
