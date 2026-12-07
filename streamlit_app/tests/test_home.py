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
    def by_neighborhood(self, filters):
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
        return {"neighborhoods": ["Allston / Brighton", "Dorchester", "West Roxbury"],
                "first": date(2024, 1, 1), "last": date(2026, 11, 29)}
    def by_neighborhood(self, filters):
        assert filters.neighborhood == ""  # citywide comparison, whatever is selected
        return [
            {"name": "Chestnut Hill", "on_time": 0.99, "rated": 27, "median_hours": 3.0},
            {"name": "Beacon Hill / West End", "on_time": 0.908, "rated": 23572, "median_hours": 6.2},
            {"name": "South End", "on_time": 0.88, "rated": 45353, "median_hours": 7.5},
            {"name": "Dorchester", "on_time": 0.847, "rated": 85716, "median_hours": 12.4},
            {"name": "Hyde Park", "on_time": 0.782, "rated": 22549, "median_hours": 15.0},
            {"name": "Charlestown", "on_time": 0.774, "rated": 18187, "median_hours": 14.1},
        ]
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
    assert _cards(app).count('class="b311-glance-value">—<') == 4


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
    assert _cards(app).count('class="b311-glance-value">—<') == 4


def test_home_picker_lists_neighborhoods_from_the_data_source():
    app = AppTest.from_string(LIVE).run()
    assert app.selectbox[0].options == ["Allston / Brighton", "Dorchester", "West Roxbury"]


def test_home_picker_falls_back_to_the_seed_list_when_bigquery_fails():
    app = AppTest.from_string(BROKEN).run()
    assert "Dorchester" in app.selectbox[0].options and len(app.selectbox[0].options) == 18


def test_glance_cards_have_fixed_slots_and_skip_small_neighborhoods():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    html = _cards(app)
    slots = [html.index(name) for name in ("Beacon Hill / West End", "South End", "Charlestown", "Hyde Park")]
    assert slots == sorted(slots)  # highest, second highest, lowest, second lowest
    assert html.count("Highest on-time rate") == 2 and html.count("Lowest on-time rate") == 2
    assert "Chestnut Hill" not in html and "Dorchester" not in html  # 27 rated requests; middle of the pack
    assert "citywide 10.1" in html


def test_glance_cards_flag_rates_below_target():
    html = _cards(AppTest.from_string(LIVE).run())
    charlestown = html[html.index("Charlestown") - 200:html.index("Charlestown")]
    south_end = html[html.index("South End") - 200:html.index("South End")]
    assert "b311-kpi-alert" in charlestown and "b311-kpi-alert" not in south_end


def test_glance_caption_uses_the_data_period():
    app = AppTest.from_string(LIVE).run()
    captions = " ".join(caption.value for caption in app.caption)
    assert "Jan 2024 – Nov 2026" in captions and "at least 1,000 rated requests" in captions
    assert captions.startswith("Red top edge = below 80% closed on time.") or "Red top edge = below 80% closed on time." in captions


def test_glance_cards_ignore_the_selected_neighborhood():
    app = AppTest.from_string(LIVE)
    app.session_state["b311_neighborhood"] = "Dorchester"
    app.run()
    assert not app.exception
    assert "Dorchester" not in _cards(app)  # the Fake also asserts the query is citywide


def test_rank_neighborhoods_orders_ties_alphabetically():
    from views.home import rank_neighborhoods
    rows = [{"name": name, "on_time": rate, "rated": 5000}
            for name, rate in (("Roxbury", 0.9), ("Allston", 0.9), ("Mattapan", 0.7), ("Fenway", 0.7), ("Hyde Park", 0.8))]
    assert [row["name"] for _, row in rank_neighborhoods(rows)] == ["Allston", "Roxbury", "Fenway", "Mattapan"]
    assert rank_neighborhoods(list(reversed(rows))) == rank_neighborhoods(rows)


def test_rank_neighborhoods_needs_four_reliable_neighborhoods():
    from views.home import rank_neighborhoods
    rows = [{"name": "A", "on_time": 0.9, "rated": 5000}, {"name": "B", "on_time": 0.8, "rated": 5000},
            {"name": "C", "on_time": 0.7, "rated": 5000}, {"name": "D", "on_time": 0.6, "rated": 999},
            {"name": "E", "on_time": None, "rated": 5000}]
    assert rank_neighborhoods(rows) is None


def test_glance_shows_demo_cards_in_demo_mode():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    assert _cards(app).count("Highest on-time rate") == 2


def test_date_labels_follow_the_data():
    from datetime import date
    from views.home import since_label, years_label
    assert years_label(date(2025, 3, 1), date(2026, 11, 29)) == "2025–2026"
    assert years_label(date(2026, 1, 1), date(2026, 11, 29)) == "2026"
    assert years_label(None, None) == ""
    assert since_label(date(2025, 3, 1)) == "Since Mar 2025"
    assert since_label(None) == "All available data"


def test_home_header_and_caption_use_the_data_period():
    script = LIVE.replace('"first": date(2024, 1, 1)', '"first": date(2025, 3, 1)')
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert "City of Boston 311 data · 2025–2026" in _cards(app)
    assert app.caption[0].value.startswith("Since Mar 2025 · latest data load")


def test_home_intro_keeps_the_original_first_sentence():
    html = _cards(AppTest.from_string(DEMO).run())
    assert ("Every pothole, streetlight and missed pickup reported to 311 tells a story about city services. "
            "See how quickly the city responds") in html


def test_entry_cards_use_the_design_icons_and_text():
    import base64
    import re
    from html import escape
    html = _cards(AppTest.from_string(DEMO).run())
    icons = [base64.b64decode(data).decode() for data in re.findall(r"data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)", html)]
    assert len(icons) == 3
    assert 'd="M6 34V6M6 34h28M12 26l7-8 6 5 9-11"' in icons[0]  # line chart, copied from F-Home.dc.html
    assert '<circle cx="20" cy="21" r="13"></circle><path d="M20 13v8l6 4">' in icons[1]  # clock
    assert 'd="M5 8h30v19H17l-8 7v-7H5z"' in icons[2]  # speech bubble
    for text in ("Citywide trends, and how your neighborhood compares.",
                 "A model flags open requests likely to miss their target date.",
                 "Ask about today's open and overdue backlog in plain language."):
        assert escape(text) in html


def test_see_my_neighborhood_stays_disabled_until_a_choice():
    app = AppTest.from_string(DEMO).run()
    assert app.button[0].label == "See my neighborhood" and app.button[0].disabled
    app.selectbox[0].select("Dorchester").run()
    assert not app.button[0].disabled
