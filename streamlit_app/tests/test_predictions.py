from streamlit.testing.v1 import AppTest

PAGE = """
from types import SimpleNamespace
from unittest.mock import patch
from views import predictions

with patch.object(predictions.planning, "render", lambda settings: None), \\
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
