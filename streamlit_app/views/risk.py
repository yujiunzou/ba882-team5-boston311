from dataclasses import asdict

import streamlit as st

from services.prediction import is_stale
from services.settings import ServiceError
from views.shared import narrative, services


def render(settings):
    st.write("Check whether an open request is at risk of missing its target close date.")
    _, predictor, llm = services(settings)
    with st.form("request"):
        key = st.text_input("Service request key", "demo:1001" if settings.mode == "demo" else "",
                            max_chars=200, help="Live keys use source_system:case_id.")
        submit = st.form_submit_button("Analyze request", type="primary")
    if not submit:
        return
    with st.spinner("Scoring request…"):
        try:
            result = predictor.predict(key.strip())
        except ServiceError as exc:
            st.error(str(exc))
            return
    if is_stale(result.source_loaded_at, settings.freshness_hours):
        st.warning("The prediction source is stale or missing its load timestamp. Refresh the data before using the score.")
    score, classification, threshold = st.columns(3)
    # Scores are shown from 0 to 1, like the ranking table: they rank requests and are not an exact chance.
    score.metric("Risk score", f"{result.score:.2f}")
    classification.metric("Level", result.level)
    threshold.metric("Registered threshold", f"{result.threshold:.2f}" if result.threshold is not None else "—")
    st.text(f"Request {result.key}  ·  Model {result.version}  ·  Feature set {result.feature_set}")
    st.text(f"Source loaded {result.source_loaded_at or 'Unknown'}  ·  Scored {result.predicted_at}")
    st.caption("The score reflects the model's estimate of overdue risk. No feature attributions are available.")
    if not is_stale(result.source_loaded_at, settings.freshness_hours):
        st.subheader("Risk summary")
        narrative(
            settings, llm,
            "Summarize the score relative to the registered threshold. Suggest a case review when appropriate.",
            {key: value for key, value in asdict(result).items() if key != "key"},
            f"The fixture returned a score of {result.score:.2f}. Review the case status and deadline before prioritizing it.",
        )
