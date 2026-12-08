"""Weekly AI insights section on Home: reads the newest genai_weekly_insights row, never calls Gemini."""
from datetime import date, datetime, timezone

from streamlit.testing.v1 import AppTest

# The row the GenAI DAG wrote on Dec 7, 2026 (boston311_analytics.genai_weekly_insights).
SCRIPT = """
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
from services.settings import ServiceError
from views import home

ROW = {{"week_start": date(2026, 11, 23), "week_end_exclusive": date(2026, 11, 30),
        "latest_source_date": date({seen}), "generated_at": datetime(2026, 12, 8, 3, 31, 56, tzinfo=timezone.utc),
        "model_name": "gemini-3.5-flash-lite",
        "key_findings": ["Newly opened requests decreased by 28.5 percent to 3805 for the week starting 2026-11-23.",
                         "Illegal Parking represents the largest service type backlog <b>x</b>."],
        "recommendations": ["Review resource allocation for the Boston Transportation Department."]}}

class Fake:
    def options(self):
        return {{"neighborhoods": ["Dorchester"], "first": date(2024, 1, 1), "last": date(2026, 12, 7)}}
    def by_neighborhood(self, filters):
        return []
    def kpis(self):
        return {{"requests": 1, "on_time": 0.8, "median_hours": 1.0, "open_now": 1}}
    def data_as_of(self):
        return {{"loaded_at": None, "latest_opened": date(2026, 12, 7)}}
    def latest_insight(self):
        {body}

with patch.object(home, "analytics_for", lambda settings: Fake()):
    home.render(SimpleNamespace(mode="live"))
"""


def _run(body="return ROW", seen="2026, 12, 6"):
    app = AppTest.from_string(SCRIPT.format(body=body, seen=seen)).run()
    assert not app.exception
    html = " ".join(block.value for block in app.get("html"))
    notes = html
    captions = " ".join(c.value for c in app.caption)
    return app, html, captions, notes


def test_insights_show_week_findings_recommendations_and_time():
    app, html, captions, _ = _run()
    assert "Week of Nov 23 – 29, 2026" in html
    assert "decreased by 28.5 percent to 3805" in html
    assert "Review resource allocation" in html
    assert "Generated Dec 7, 2026, 10:31 PM" in captions  # 03:31 UTC shown in Boston time
    assert "from an earlier week" not in html


def test_insight_text_is_escaped():
    _, html, _, _ = _run()
    assert "&lt;b&gt;x&lt;/b&gt;" in html and "<b>x</b>" not in html


def test_outdated_insight_is_flagged():
    _, html, _, _ = _run(seen="2026, 11, 22")  # newest request Dec 7 is 15 days later
    assert "from an earlier week" in html


def test_missing_table_or_failed_query_shows_a_quiet_note():
    for body in ('raise ServiceError("BigQuery read failed.")', "return None"):
        app, html, _, _ = _run(body=body)
        assert "appear here after the weekly pipeline has run" in html
        assert "Week of" not in html
        assert not app.warning  # no red error on Home for this optional section


def test_labels():
    from views.home import generated_label, insight_outdated, week_label
    assert week_label({"week_start": date(2026, 11, 30), "week_end_exclusive": date(2026, 12, 7)}) == \
        "Week of Nov 30 – Dec 6, 2026"
    assert generated_label(datetime(2026, 7, 1, 16, 5, tzinfo=timezone.utc)) == "Jul 1, 2026, 12:05 PM"
    assert not insight_outdated({"latest_source_date": None}, date(2026, 12, 7))


def test_demo_mode_labels_the_sample_insight():
    app = AppTest.from_string("from types import SimpleNamespace\nfrom views import home\n"
                              "home.render(SimpleNamespace(mode='demo'))").run()
    assert not app.exception
    html = " ".join(block.value for block in app.get("html"))
    assert "Demo finding" in html and "Demo insight, not live data" in html
