from streamlit.testing.v1 import AppTest

PAGE = "from views import about\nabout.render()"


def _text(app):
    parts = [block.value for block in app.markdown] + [block.value for block in app.get("html")]
    return " ".join(parts)


def test_about_renders_without_placeholders():
    app = AppTest.from_string(PAGE).run()
    assert not app.exception
    text = _text(app)
    assert "b311-tag b311-tag-placeholder" not in text
    assert "Phase 5" not in text and "added later" not in text


def test_about_header_and_sources():
    text = _text(AppTest.from_string(PAGE).run())
    assert "BA882 Deploying Analytics Pipelines at Boston University Questrom (Fall 2026)" in text
    assert "https://data.boston.gov/dataset/311-service-requests" in text
    assert "Coverage:** all available data" in text  # no data source in this test
    for name in ("Tzu-Chun (Andy) Chen", "Rita Feng", "Purnima Khemka", "Bill Odiase", "Yu-Jiun (Janice) Zou"):
        assert name in text


def test_about_model_and_assistant_descriptions():
    text = _text(AppTest.from_string(PAGE).run())
    assert "overdue-risk prediction model" in text and "classifier" not in text
    assert "compares several candidate models" in text
    assert "Which neighborhoods have the most overdue open requests?" in text
    assert "No addresses or request IDs are sent to Gemini." in text


def test_about_coverage_comes_from_the_data():
    app = AppTest.from_string("from types import SimpleNamespace\nfrom views import about\n"
                              "about.render(SimpleNamespace(mode='demo'))").run()
    assert not app.exception
    assert "Coverage:** Jan 2024 to Nov 2026" in _text(app)


def test_about_limitations_match_the_implementation():
    text = _text(AppTest.from_string(PAGE).run())
    assert "Figures refresh weekly, not live." in text
    assert "Under 1 in 100 requests have no usable location" in text
    assert "a High flag is not a prediction that a request will be late" in text
    assert "answers may be unavailable when the AI service is busy" in text
    assert "most High flags still close on time" not in text  # unverified for the deployed model
