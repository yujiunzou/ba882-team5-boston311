"""Ask Boston 311 page: Round 3 layout around the team's existing AI assistant.

The question box, query and Gemini answer come from views/assistant.py (Janice's view, made
live by Rita) and run unchanged. This page adds the approved guidance around it.
No neighborhood filter here by design.
"""
import streamlit as st

from views import assistant, ui

TRY_ONE = [
    "Which neighborhoods have the most overdue open requests?",
    "Which departments have the most open requests?",
    "Which service types are most overdue right now?",
]

HOW_IT_WORKS = [
    "Gemini reads the question and picks one approved grouping (department, neighborhood or service type) "
    "and one measure (open or overdue).",
    "The app runs a fixed, read-only query on fct_service_requests with a size limit. Gemini never writes SQL.",
    "Gemini summarizes only the rows shown in the table.",
]


def render(settings):
    ui.apply_styles()
    ui.page_intro(
        "Ask Boston 311 · AI",
        "Ask a question",
        "Ask about today's open and overdue requests in plain language. The AI picks a safe, read-only "
        "query, runs it on our data, and explains the result.",
    )
    if settings.mode == "demo":
        ui.tag("demo", "Demo fixtures: answers use example data, not live results")

    main, side = st.columns([2, 1], gap="large")
    with side:
        with st.container(border=True):
            st.markdown("**Try one**")
            for question in TRY_ONE:
                st.caption(question)
        with st.container(border=True):
            st.markdown("**What it can answer**")
            st.caption("Current open or overdue counts by department, neighborhood or service type.")
            st.markdown("**Not yet**")
            st.caption("Past trends, resolution times, single requests, forecasts, \"why\" questions.")
    with main:
        # Janice's view starts with st.title; show it as a section heading on this page.
        st.html('<style>.st-key-b311_ask h1 { font-size: 1.6rem !important; }</style>')
        with st.container(key="b311_ask"):
            assistant.render(settings)
        with st.expander("How this was answered"):
            for number, step in enumerate(HOW_IT_WORKS, start=1):
                st.markdown(f"{number}. {step}")
