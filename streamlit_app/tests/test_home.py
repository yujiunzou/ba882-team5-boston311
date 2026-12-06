from streamlit.testing.v1 import AppTest

DEMO = """
from types import SimpleNamespace
from views import home
home.render(SimpleNamespace(mode="demo"))
"""

BROKEN = """
from types import SimpleNamespace
from unittest.mock import patch
from services.settings import ServiceError
from views import home

class Broken:
    def options(self):
        raise ServiceError("BigQuery read failed. Check credentials, dataset location and query budget.")
    def kpis(self):
        raise ServiceError("BigQuery read failed. Check credentials, dataset location and query budget.")

with patch.object(home, "analytics_for", lambda settings: Broken()):
    home.render(SimpleNamespace(mode="live"))
"""

LIVE = """
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from views import home

class Fake:
    def options(self):
        return {"neighborhoods": ["Allston / Brighton", "Dorchester", "West Roxbury"]}
    def kpis(self):
        return {"requests": 874190, "on_time": 0.8431, "median_hours": 10.07, "open_now": 75097}
    def data_as_of(self):
        return {"loaded_at": datetime(2026, 11, 30, 17, 3, tzinfo=timezone.utc), "latest_opened": date(2026, 11, 29)}

with patch.object(home, "analytics_for", lambda settings: Fake()):
    home.render(SimpleNamespace(mode="live"))
"""


def _cards(app):
    return " ".join(block.value for block in app.get("html"))


def test_home_without_settings_shows_dashes():
    app = AppTest.from_string("from views import home\nhome.render()").run()
    assert not app.exception
    assert _cards(app).count('class="b311-kpi-value">—<') == 4


def test_home_demo_figures_are_labelled_demo():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    assert ">1,200<" in _cards(app) and ">80.0%<" in _cards(app)
    assert "Demo figures, not live data" in _cards(app)


def test_home_live_figures_and_data_load_date():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    html = _cards(app)
    for value in (">874,190<", ">84.3%<", ">10.1<", ">75,097<"):
        assert value in html
    assert "latest data load Nov 30, 2026" in app.caption[0].value


def test_home_shows_a_warning_when_bigquery_fails():
    app = AppTest.from_string(BROKEN).run()
    assert not app.exception
    assert "BigQuery read failed" in app.warning[0].value
    assert _cards(app).count('class="b311-kpi-value">—<') == 4


def test_home_picker_lists_neighborhoods_from_the_data_source():
    app = AppTest.from_string(LIVE).run()
    assert app.selectbox[0].options == ["Allston / Brighton", "Dorchester", "West Roxbury"]


def test_home_picker_falls_back_to_the_seed_list_when_bigquery_fails():
    app = AppTest.from_string(BROKEN).run()
    assert "Dorchester" in app.selectbox[0].options and len(app.selectbox[0].options) == 18
