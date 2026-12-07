import streamlit as st

from services.community import configure_community_login
from services.settings import ServiceError, Settings
from views import about, ask, explore, home, neighborhoods, predictions, ui

st.set_page_config(page_title="Boston 311 Insights", page_icon=str(ui.FAVICON), layout="wide")
try:
    settings = Settings.from_env()
    if settings.mode == "live":
        configure_community_login()
except (ServiceError, ValueError) as exc:
    st.error(f"Configuration error. {exc}" if isinstance(exc, ServiceError) else "Check the app environment values.")
    st.stop()

# Round 3 six-page navigation. Janice's risk, planning and assistant views run inside Predictions and Ask.
links = {
    "explore": st.Page(lambda: explore.render(settings, links), title="Explore", url_path="explore"),
    "neighborhoods": st.Page(lambda: neighborhoods.render(settings, links), title="Neighborhoods",
                             url_path="neighborhoods"),
    "predictions": st.Page(lambda: predictions.render(settings, links), title="Predictions", url_path="predictions"),
    "ask": st.Page(lambda: ask.render(settings), title="Ask 311", url_path="ask"),
    "about": st.Page(lambda: about.render(settings), title="About", url_path="about"),
}
pages = [st.Page(lambda: home.render(settings, links), title="Home", default=True), *links.values()]

navigation = st.navigation(pages, position="hidden")
ui.apply_styles()
ui.header(pages, current=navigation, tagline=navigation.url_path == pages[0].url_path)
if settings.mode == "demo":
    mode_line = "Demo · Fictional records and scores"
else:
    label = "Production data" if settings.dataset == "boston311_analytics" else f"Development dataset {settings.dataset}"
    mode_line = f"Live · {label}"
navigation.run()
ui.footer(mode_line)
