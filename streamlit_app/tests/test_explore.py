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
    assert len(app.dataframe) == 4  # category, department, highest and lowest neighborhoods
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
