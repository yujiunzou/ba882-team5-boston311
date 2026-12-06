from streamlit.testing.v1 import AppTest

DEMO = """
from types import SimpleNamespace
import streamlit as st
from views import neighborhoods
st.session_state.setdefault("b311_neighborhood", "Dorchester")
neighborhoods.render(SimpleNamespace(mode="demo"))
"""

LIVE = """
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
import streamlit as st
from services.analytics import DemoAnalytics
from views import neighborhoods

class Recording(DemoAnalytics):
    def options(self):
        return {"neighborhoods": ["Dorchester", "Roxbury"]}
    def kpis(self, filters):
        st.session_state.setdefault("kpi_filters", []).append(filters.neighborhood)
        if filters.neighborhood == "Dorchester":
            return {"requests": 117789, "on_time": 0.847, "median_hours": 12.4, "open_now": 8654}
        return {"requests": 874190, "on_time": 0.8431, "median_hours": 10.07, "open_now": 75097}
    def by_service_type(self, filters, limit=5):
        st.session_state["type_filter"] = filters.neighborhood
        return super().by_service_type(filters, limit)
    def data_as_of(self):
        return {"loaded_at": datetime(2026, 11, 30, 17, 3, tzinfo=timezone.utc), "latest_opened": date(2026, 11, 29)}

st.session_state.setdefault("b311_neighborhood", "Dorchester")
with patch.object(neighborhoods, "analytics_for", lambda settings: Recording()):
    with patch("views.home.analytics_for", lambda settings: Recording()):
        neighborhoods.render(SimpleNamespace(mode="live"))
"""

BROKEN = """
from types import SimpleNamespace
from unittest.mock import patch
import streamlit as st
from services.settings import ServiceError
from views import neighborhoods

class Broken:
    def _fail(self, *args, **kwargs):
        raise ServiceError("BigQuery read failed. Check credentials, dataset location and query budget.")
    options = data_as_of = kpis = _fail

st.session_state.setdefault("b311_neighborhood", "Dorchester")
with patch.object(neighborhoods, "analytics_for", lambda settings: Broken()):
    with patch("views.home.analytics_for", lambda settings: Broken()):
        neighborhoods.render(SimpleNamespace(mode="live"))
"""


def _html(app):
    return " ".join(block.value for block in app.get("html"))


def test_neighborhood_live_figures_with_city_chips():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    html = _html(app)
    for value in (">84.7%<", ">12.4<", ">117,789<", ">8,654<", "city 84.3%", "city 10.1"):
        assert value in html
    assert app.session_state["kpi_filters"] == ["Dorchester", ""]  # neighborhood, then citywide
    assert app.session_state["type_filter"] == "Dorchester"
    assert "latest data load Nov 30, 2026" in app.caption[0].value


def test_neighborhood_picker_uses_the_data_source_list():
    app = AppTest.from_string(LIVE).run()
    assert app.selectbox[0].options == ["Dorchester", "Roxbury"]
    assert app.selectbox[0].value == "Dorchester"


def test_neighborhood_demo_shows_types_trend_and_demo_label():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    assert "Demo figures, not live data" in _html(app)
    assert len(app.dataframe) == 1 and len(app.dataframe[0].value) == 5
    assert len(app.get("vega_lite_chart")) == 1


def test_neighborhood_trend_has_a_labelled_80_percent_target_line():
    import json
    from views import ui
    app = AppTest.from_string(DEMO).run()
    spec = json.loads(app.get("vega_lite_chart")[0].proto.spec)
    rules = [layer for layer in spec["layer"] if layer["mark"]["type"] == "rule"]
    texts = [layer for layer in spec["layer"] if layer["mark"]["type"] == "text"]
    assert len(rules) == 1 and rules[0]["mark"]["color"] == ui.RED and rules[0]["mark"]["strokeDash"]
    assert rules[0]["encoding"]["y"]["field"] == "target" and texts[0]["encoding"]["text"]["field"] == "label"
    assert sum(layer["mark"]["type"] == "line" for layer in spec["layer"]) == 1  # neighborhood + citywide series


def test_neighborhood_shows_a_warning_when_bigquery_fails():
    app = AppTest.from_string(BROKEN).run()
    assert not app.exception
    assert "BigQuery read failed" in app.warning[0].value


def test_neighborhood_without_a_choice_asks_for_one():
    app = AppTest.from_string("from views import neighborhoods\nneighborhoods.render()").run()
    assert not app.exception
    assert "Choose a neighborhood" in app.info[0].value
