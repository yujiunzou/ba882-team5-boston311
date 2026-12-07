"""The shared frame from the design: full-width square header and footer, no Streamlit top bar."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def _html(app):
    return " ".join(block.value for block in app.get("html"))


def test_header_has_badge_tagline_and_current_page(monkeypatch):
    monkeypatch.setenv("OPS_MODE", "demo")
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    html = _html(app)
    assert '<span class="b311-badge">311</span>' in html
    assert "A student civic-tech project · not an official City service" in html  # Home only, as in the design
    assert len(app.get("page_link")) >= 6


def test_footer_has_credit_status_and_data_mode(monkeypatch):
    monkeypatch.setenv("OPS_MODE", "demo")
    html = _html(AppTest.from_file(str(APP)).run())
    assert "Student project · not an official City of Boston service" in html
    assert 'class="b311-footer-mode">Demo · Fictional records and scores' in html
    assert "Looker" not in html


def test_frame_css_is_square_and_removes_the_white_strip():
    from views import ui
    css = ui._CSS
    assert '[data-testid="stHeader"] { display: none; }' in css
    assert "padding: 0 clamp(16px, 3vw, 32px)" in css  # no 4rem top padding above the header
    assert "border-radius: 0 0 12px 12px" not in css and "border-radius: 12px 12px 0 0" not in css
    assert "left: calc(50% - 50vw); right: calc(50% - 50vw)" in css  # bands run edge to edge
