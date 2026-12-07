from streamlit.testing.v1 import AppTest

DEMO = """
from types import SimpleNamespace
from views import explore
explore.render(SimpleNamespace(mode="demo"))
"""

LIVE = """
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
import streamlit as st
from services.analytics import DemoAnalytics
from views import explore

class Recording(DemoAnalytics):
    def kpis(self, filters):
        st.session_state.setdefault("seen", []).append(filters)
        return {"requests": 874190, "on_time": 0.8431, "median_hours": 10.07, "open_now": 75097}
    def by_neighborhood(self, filters):
        st.session_state["neighborhood_queries"] = st.session_state.get("neighborhood_queries", 0) + 1
        return super().by_neighborhood(filters)
    def data_as_of(self):
        return {"loaded_at": datetime(2026, 11, 30, 17, 3, tzinfo=timezone.utc), "latest_opened": date(2026, 11, 29)}

with patch.object(explore, "analytics_for", lambda settings: Recording()):
    explore.render(SimpleNamespace(mode="live"))
"""

BROKEN = """
from types import SimpleNamespace
from unittest.mock import patch
from services.settings import ServiceError
from views import explore

class Broken:
    def options(self):
        raise ServiceError("BigQuery read failed. Check credentials, dataset location and query budget.")

with patch.object(explore, "analytics_for", lambda settings: Broken()):
    explore.render(SimpleNamespace(mode="live"))
"""


def _html(app):
    return " ".join(block.value for block in app.get("html"))


def test_explore_demo_shows_labelled_figures_charts_and_tables():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    assert ">1,200<" in _html(app) and "Demo figures, not live data" in _html(app)
    assert len(app.dataframe) == 2  # category and department tables
    assert len(_specs(app)) == 3  # monthly chart, highest and lowest neighborhood bars
    assert [h.value for h in app.subheader][:2] == ["Requests per month", "By service category"]


def test_explore_live_figures_and_data_load_date():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    assert ">874,190<" in _html(app) and ">84.3%<" in _html(app)
    assert "Latest data load Nov 30, 2026" in app.caption[0].value


def test_filters_apply_only_when_the_button_is_clicked():
    app = AppTest.from_string(LIVE).run()
    neighborhood = lambda: next(box for box in app.selectbox if box.label == "Neighborhood")
    apply = lambda: next(button for button in app.button if button.label == "Apply filters")
    neighborhood().select("Dorchester").run()  # changed but not applied
    assert app.session_state["seen"][-1].neighborhood == ""
    neighborhood().select("Dorchester")
    apply().click().run()  # a form sends its values together with the click
    assert app.session_state["seen"][-1].neighborhood == "Dorchester"
    assert neighborhood().value == "Dorchester"  # the applied choice stays selected


def test_explore_shows_a_warning_when_bigquery_fails():
    app = AppTest.from_string(BROKEN).run()
    assert not app.exception
    assert "BigQuery read failed" in app.warning[0].value


def test_explore_without_settings_shows_no_numbers():
    app = AppTest.from_string("from views import explore\nexplore.render()").run()
    assert not app.exception
    assert "No data source connected" in _html(app)


def _specs(app):
    import json
    return [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]


def _chart_mark(app):
    spec = _specs(app)[0]  # the monthly chart comes first
    mark = spec.get("mark") or spec["layer"][0]["mark"]
    return mark["type"] if isinstance(mark, dict) else mark


def test_monthly_toggle_switches_between_volume_and_on_time():
    app = AppTest.from_string(DEMO).run()
    toggle = app.button_group[0]
    assert toggle.value == "Volume" and len(_specs(app)) == 3
    assert _chart_mark(app) == "area"  # stacked volume, as in the approved design
    toggle.set_value("% on time").run()
    assert not app.exception
    assert len(_specs(app)) == 3 and _chart_mark(app) == "line"


def _bar_specs(app):
    return [spec for spec in _specs(app) if "layer" in spec and spec["layer"][0]["mark"]["type"] == "bar"]


def test_neighborhood_comparison_has_bars_for_top_and_bottom_three():
    app = AppTest.from_string(DEMO).run()
    assert len(_bar_specs(app)) == 2  # highest and lowest blocks
    assert [m.value for m in app.markdown if m.value in ("**Highest**", "**Lowest**")] == ["**Highest**", "**Lowest**"]


def test_neighborhood_bars_are_red_below_80_percent():
    from views import ui
    spec = _bar_specs(AppTest.from_string(DEMO).run())[0]
    color = spec["layer"][0]["encoding"]["color"]
    assert "on_time_pct < 80" in color["condition"]["test"]
    assert color["condition"]["value"] == ui.RED and color["value"] == ui.BLUE


def test_neighborhood_comparison_is_hidden_for_one_neighborhood():
    app = AppTest.from_string(LIVE).run()
    assert app.session_state["neighborhood_queries"] == 1
    next(box for box in app.selectbox if box.label == "Neighborhood").select("Dorchester")
    next(button for button in app.button if button.label == "Apply filters").click().run()
    assert not app.exception
    assert app.session_state["neighborhood_queries"] == 1  # no comparison query for one neighborhood
    assert any("Showing Dorchester only" in caption.value for caption in app.caption)
    assert len(app.dataframe) == 2  # category and department tables remain


def test_explore_map_follows_the_filters():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    assert len(app.get("deck_gl_json_chart")) == 1
    assert "Proposed" not in _html(app).replace("b311-tag-proposed", "")
    assert any("without a usable location are not shown" in c.value for c in app.caption)


def test_map_dot_colors():
    from views.maps import BLUE, GREY, RED, dot_color
    assert dot_color(0.79, 50) == RED and dot_color(0.80, 50) == BLUE
    assert dot_color(0.5, 9) == GREY and dot_color(None, 50) == GREY
