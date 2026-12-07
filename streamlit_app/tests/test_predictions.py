from streamlit.testing.v1 import AppTest

PAGE = """
from types import SimpleNamespace
from unittest.mock import patch
from views import predictions

with patch.object(predictions.planning, "render", lambda settings, departments=None: None), \\
        patch.object(predictions.risk, "render", lambda settings: None):
    predictions.render(SimpleNamespace(mode="{mode}", endpoint="{endpoint}"))
"""


def _run(mode, endpoint):
    app = AppTest.from_string(PAGE.format(mode=mode, endpoint=endpoint), default_timeout=30)
    app.run()
    assert not app.exception
    return " ".join(c.value for c in app.caption), " ".join(h.value for h in app.get("html"))


def test_about_tab_names_live_service():
    captions, html = _run("live", "https://predict.example.test")
    assert "deployed prediction service" in captions
    assert "once the live endpoint is connected" not in html
    assert "not configured" not in html


def test_about_tab_flags_missing_endpoint():
    captions, html = _run("live", "")
    assert "Prediction service not configured" in html


def test_about_tab_in_demo_mode():
    captions, html = _run("demo", "")
    assert "example scores" in captions


def test_page_restores_the_design_cards_and_limits():
    captions, html = _run("demo", "")
    assert any(h.value == "Limits to keep in mind" for h in AppTest.from_string(PAGE.format(mode="demo", endpoint="")).run().subheader)
    assert "Risk score, 0 to 1" in html and "Which requests" in html
    assert "A High flag is a reason to check a request first" in html
    assert "How well it works" not in html and "46%" not in html  # left out until the deployed model's numbers exist


def test_ranking_table_cells():
    from datetime import datetime
    from views import planning
    assert planning.target_text(datetime(2026, 12, 7, 8, 14)) == "Dec 7, 8:14 AM"
    assert planning.target_text("unknown") == "unknown"
    assert "width:86.0%" in planning.score_cell(0.86, "High") and ">0.86<" in planning.score_cell(0.86, "High")
    assert "#9E1C14" in planning.level_pill("High") and ">Low<" in planning.level_pill("Low")
