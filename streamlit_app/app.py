import streamlit as st

from services.community import configure_community_login
from services.settings import ServiceError, Settings
from views import assistant, planning, risk

st.set_page_config(page_title="Boston 311 Operations Assistant", page_icon="🏙️", layout="wide")
try:
    settings = Settings.from_env()
    if settings.mode == "live":
        configure_community_login()
except (ServiceError, ValueError) as exc:
    st.error(f"Configuration error. {exc}" if isinstance(exc, ServiceError) else "Check the app environment values.")
    st.stop()

st.sidebar.header("Boston 311")
st.sidebar.caption("Operations Assistant")
if settings.mode == "demo":
    st.sidebar.info("Demo · Fictional records and scores")
else:
    st.sidebar.info(f"Live · Development dataset\n\n{settings.dataset}")
navigation = st.navigation([
    st.Page(lambda: risk.render(settings), title="Request Risk Analysis", default=True),
    st.Page(lambda: planning.render(settings), title="Priority and Resource Planning", url_path="planning"),
    st.Page(lambda: assistant.render(settings), title="AI Assistant", url_path="assistant"),
])
navigation.run()
