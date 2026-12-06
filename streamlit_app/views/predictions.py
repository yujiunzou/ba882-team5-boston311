"""Predictions page: Round 3 layout around the team's existing prediction features.

The two working tabs reuse Janice's views unchanged: planning.render (rank open requests)
and risk.render (check one request). Both call the team's prediction Cloud Function through
services/prediction.py, or demo fixtures when OPS_MODE=demo. No neighborhood filter here by design.
"""
import streamlit as st

from views import planning, risk, ui

READ_A_SCORE = [
    ("Score", "The model's estimate (0–100%) that an open request will miss its target close date."),
    ("High or Low", "High means the score is at or above the model's registered threshold."),
    ("Not a verdict", "Most High requests still close on time. Use the score to decide what to check first."),
]

# Andy's monthly backtest of CatBoost V1 (pooled across months). The deployed model version may differ.
BACKTEST = [
    ("Top 10% that went overdue", "46%", "base rate 12.6%"),
    ("Overdue requests caught (recall)", "57%", None),
    ("High flags that went overdue (precision)", "30%", None),
]


def render(settings):
    ui.apply_styles()
    ui.page_intro(
        "Predictions · machine learning",
        "Which open requests may run late?",
        "The team's overdue-risk model scores open requests so staff can review the riskiest ones first.",
    )
    if settings.mode == "demo":
        ui.tag("demo", "Demo fixtures: scores are examples, not live predictions")

    for column, (title, text) in zip(st.columns(len(READ_A_SCORE)), READ_A_SCORE):
        with column, st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)

    # Janice's views start with st.title; show those as section headings inside the tabs.
    st.html('<style>[data-testid="stTabPanel"] h1 { font-size: 1.6rem !important; }</style>')
    rank_tab, check_tab, model_tab = st.tabs(["Rank open requests", "Check one request", "About the model"])
    with rank_tab:
        planning.render(settings)
    with check_tab:
        risk.render(settings)
    with model_tab:
        st.subheader("How well the model performed")
        st.caption("From the team's monthly backtest of CatBoost V1. The version currently deployed may differ.")
        for column, (label, value, chip) in zip(st.columns(len(BACKTEST)), BACKTEST):
            with column:
                ui.kpi_card(label, value, chip=chip)
        st.subheader("Limits")
        st.markdown(
            "- The model learned from requests that had already closed.\n"
            "- It uses only details known when a request is created, so it cannot see later delays.\n"
            "- Scores are not explanations: no per-request reasons are available."
        )
        st.subheader("The model in use")
        if settings.mode == "demo":
            st.caption("Demo mode uses example scores, not the team's model.")
        elif settings.endpoint:
            st.caption("Every score in the other two tabs comes from the team's deployed prediction service "
                       "and shows the model version, feature set and registered threshold it used.")
        else:
            ui.tag("placeholder", "Prediction service not configured. Set OPS_PREDICTION_URL.")
