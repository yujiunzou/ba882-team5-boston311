import streamlit as st

from services.assistant import VertexLLM
from services.data import BigQueryData
from services.demo import DemoData, DemoPredictor
from services.prediction import PredictionAPI, google_token
from services.settings import ServiceError


def services(settings):
    if settings.mode == "demo":
        return DemoData(), DemoPredictor(), None
    identity = st.session_state.get("ops_gcp_identity")
    llm = VertexLLM(settings, credentials=identity) if settings.provider == "vertex" else None
    predictor = PredictionAPI(settings, token_provider=lambda config: google_token(config, identity))
    return BigQueryData(settings, credentials=identity), predictor, llm


def narrative(settings, llm, task, evidence, demo_text):
    if settings.provider == "off":
        st.caption("AI generation is disabled.")
    elif settings.mode == "demo":
        st.caption("Scripted demo response")
        st.text(demo_text)
    else:
        try:
            st.caption("Gemini-generated interpretation")
            st.text(llm.generate(task, evidence))
        except ServiceError as exc:
            st.warning(str(exc))
