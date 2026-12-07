from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from services.data import BigQueryData
from services.settings import ServiceError
from views import ask

FIRST = "Which neighborhoods have the most overdue open requests?"


def demo_page():
    from types import SimpleNamespace
    from views import ask
    ask.render(SimpleNamespace(mode="demo", provider="demo", freshness_hours=192))


def live_page():
    from services.settings import Settings
    from views import ask
    ask.render(Settings.from_env())


def _html(app):
    return " ".join(block.value for block in app.get("html"))


def _live(monkeypatch, *answers):
    monkeypatch.setenv("OPS_MODE", "live")
    monkeypatch.setenv("OPS_DATASET", "boston311_case_dev")
    monkeypatch.setenv("OPS_PREDICTION_URL", "https://dev.example.test")
    monkeypatch.setenv("OPS_LLM_MODEL", "gemini-test")
    client = Mock()
    client.query.return_value.result.return_value = [
        dict(group_name="Public Works", open_requests=7, overdue_open_requests=2,
             source_loaded_at=None, excluded_for_freshness=3),
    ]
    llm = Mock()
    llm.generate.side_effect = ['{"supported":true,"group":"department","metric":"overdue"}', *answers]
    monkeypatch.setattr(ask, "services", lambda settings: (BigQueryData(settings, client), None, llm))
    return client, llm


def test_layout_has_intro_try_one_and_no_demo_fixture_wording():
    app = AppTest.from_function(demo_page).run()
    assert not app.exception
    html = _html(app)
    assert "The AI picks a safe, read-only query, runs it on our data, and explains the result." in html
    assert [button.label for button in app.button] == ask.TRY_ONE
    assert "fixtures" not in html.lower() and all("fixtures" not in c.value.lower() for c in app.caption)
    assert any("Sample data" in caption.value for caption in app.caption)


def test_try_one_shows_question_answer_evidence_and_311_avatar():
    app = AppTest.from_function(demo_page).run()
    app.button[0].click().run()
    assert not app.exception
    html = _html(app)
    assert f'class="b311-ask">{FIRST}<' in html and 'class="b311-avatar">311<' in html
    assert app.dataframe[0].value.iloc[0]["Neighborhood"] == "East Boston"
    assert any(caption.value == "Answer · sample response (demo mode)" for caption in app.caption)


def test_out_of_scope_question_is_answered_in_the_conversation():
    app = AppTest.from_function(demo_page).run()
    app.chat_input[0].set_value("Why were requests overdue last month?").run()
    assert not app.exception
    assert any("open or overdue backlog" in block.value for block in app.markdown)
    assert any("try Explore" in caption.value for caption in app.caption)


def test_live_answer_uses_gemini_once_and_keeps_it(monkeypatch):
    client, llm = _live(monkeypatch, "Public Works has the most overdue open requests.")
    app = AppTest.from_function(live_page).run()
    app.button[0].click().run()
    assert not app.exception
    assert any(block.value == "Public Works has the most overdue open requests." for block in app.markdown)
    assert any(c.value == "Answer · written by Gemini from the data below" for c in app.caption)
    assert any("Excluded 3 open records" in warning.value for warning in app.warning)
    app.run()  # redrawing the page must not ask Gemini or BigQuery again
    assert llm.generate.call_count == 2 and client.query.call_count == 1


def test_live_gemini_failure_keeps_the_evidence(monkeypatch):
    client, llm = _live(monkeypatch, ServiceError("Gemini unavailable."))
    app = AppTest.from_function(live_page).run()
    app.button[1].click().run()
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["Overdue"] == 2
    assert any("Gemini unavailable" in warning.value for warning in app.warning)


def test_gemini_outage_is_a_warning_not_an_out_of_scope_reply(monkeypatch):
    _live(monkeypatch)
    llm = Mock()
    llm.generate.side_effect = ServiceError("Gemini was unavailable. The underlying evidence is still available.")
    monkeypatch.setattr(ask, "services", lambda settings: (None, None, llm))
    app = AppTest.from_function(live_page).run()
    app.button[0].click().run()
    assert not app.exception
    assert any("Gemini was unavailable" in w.value and "Try again in a minute" in w.value for w in app.warning)
    assert not any("try Explore" in caption.value for caption in app.caption)
