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


def narrative_parts(settings, llm, task, evidence, demo_text):
    """The same Gemini call as narrative(), returned as (source, text, warning) so a page can lay it out.

    source says where the text came from; text is None when generation is off or failed (warning says why).
    """
    if settings.provider == "off":
        return "AI generation is disabled.", None, None
    if settings.mode == "demo":
        return "Scripted demo response", demo_text, None
    try:
        return "Gemini-generated interpretation", llm.generate(task, evidence), None
    except ServiceError as exc:
        return "Gemini-generated interpretation", None, str(exc)


def narrative(settings, llm, task, evidence, demo_text):
    source, text, warning = narrative_parts(settings, llm, task, evidence, demo_text)
    st.caption(source)
    if text:
        st.text(text)
    elif warning:
        st.warning(warning)
