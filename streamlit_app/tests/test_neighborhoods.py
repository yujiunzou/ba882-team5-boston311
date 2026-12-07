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
            return {"requests": 117789, "on_time": 0.847, "median_hours": 12.4, "open_now": 8654,
                    "open_past_target": 6120}
        return {"requests": 874190, "on_time": 0.8431, "median_hours": 10.07, "open_now": 75097,
                "open_past_target": 51000}
    def by_neighborhood(self, filters):
        assert filters.neighborhood == ""  # the rank chip compares with every neighborhood
        return [{"name": "Roxbury", "requests": 76848}, {"name": "Dorchester", "requests": 117789},
                {"name": "Allston / Brighton", "requests": 80632}]
    def map_cells(self, filters, cell=0.002):
        st.session_state["map_filter"] = (filters.neighborhood, cell)
        return super().map_cells(filters, cell)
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
    options = data_as_of = kpis = map_cells = _fail

st.session_state.setdefault("b311_neighborhood", "Dorchester")
with patch.object(neighborhoods, "analytics_for", lambda settings: Broken()):
    with patch("views.home.analytics_for", lambda settings: Broken()):
        neighborhoods.render(SimpleNamespace(mode="live"))
"""


def _specs(app):
    import json
    return [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]


def _html(app):
    return " ".join(block.value for block in app.get("html"))


def test_neighborhood_live_figures_with_city_chips():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    html = _html(app)
    for value in (">84.7%<", ">12.4<", ">117,789<", ">8,654 · 6,120<", "city 84.3%", "city 10.1",
                  "Open now · past target", "current statuses only", "most of any neighborhood"):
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
    assert len(app.dataframe) == 0  # top types are now a bar chart
    assert len(_specs(app)) == 2  # top-types bars and the on-time trend


def test_neighborhood_trend_has_a_labelled_80_percent_target_line():
    import json
    from views import ui
    app = AppTest.from_string(DEMO).run()
    spec = next(spec for spec in _specs(app) if any(layer["mark"]["type"] == "rule" for layer in spec["layer"]))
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


def test_top_types_are_blue_bars_sized_by_requests_with_labels():
    from views import ui
    app = AppTest.from_string(DEMO).run()
    spec = next(spec for spec in _specs(app) if spec["layer"][0]["mark"]["type"] == "bar")
    bar, text = spec["layer"]
    assert bar["mark"]["color"] == ui.BLUE and bar["encoding"]["x"]["field"] == "requests"
    assert text["encoding"]["text"]["field"] == "label"


def test_volume_rank_chip():
    from views.neighborhoods import volume_rank
    rows = [{"name": "B", "requests": 50}, {"name": "A", "requests": 50}, {"name": "C", "requests": 90}]
    assert volume_rank(rows, "C") == "most of any neighborhood"
    assert volume_rank(rows, "A") == "#2 of 3 neighborhoods by requests"  # ties ordered by name
    assert volume_rank(rows, "B") == "#3 of 3 neighborhoods by requests"
    assert volume_rank(rows, "Unknown") is None


def test_neighborhood_map_shows_the_selected_neighborhood():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    assert app.session_state["map_filter"] == ("Dorchester", 0.002)
    assert len(app.get("deck_gl_json_chart")) == 1
    assert "PROPOSED" not in _html(app).upper().replace("B311-TAG-PROPOSED", "")
    assert any("without a usable location are not shown" in c.value for c in app.caption)
