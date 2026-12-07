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


def _first_row(app):
    """Cells of the first row of the evidence table, as {header: text}."""
    import re
    html = _html(app)
    table = html[html.index('<table class="b311-table">'):]
    headers = [re.sub("<[^>]+>", "", cell) for cell in re.findall(r"<th[^>]*>(.*?)</th>", table.split("</thead>")[0])]
    first = re.search(r"<tbody><tr>(.*?)</tr>", table).group(1)
    cells = [re.sub("<[^>]+>", "", cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", first)]
    return dict(zip(headers, cells))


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
    assert _first_row(app)["Neighborhood"] == "East Boston"
    assert any(caption.value == "Answer · sample response (demo mode)" for caption in app.caption)


def test_out_of_scope_question_is_answered_in_the_conversation():
    app = AppTest.from_function(demo_page).run()
    app.chat_input[0].set_value("Why were requests overdue last month?").run()
    assert not app.exception
    assert any("open or overdue backlog" in block.value for block in app.markdown)
    assert any("try Explore" in caption.value for caption in app.caption)


TYPED = "Which departments have the most overdue requests?"


def test_live_answer_uses_gemini_once_and_keeps_it(monkeypatch):
    client, llm = _live(monkeypatch, "Public Works has the most overdue open requests.")
    app = AppTest.from_function(live_page).run()
    app.chat_input[0].set_value(TYPED).run()  # a typed question: Gemini plans it, then summarizes
    assert not app.exception
    assert any(block.value == "Public Works has the most overdue open requests." for block in app.markdown)
    assert any(c.value == "Answer · written by Gemini from the data below" for c in app.caption)
    assert any("Excluded 3 open records" in warning.value for warning in app.warning)
    app.run()  # redrawing the page must not ask Gemini or BigQuery again
    assert llm.generate.call_count == 2 and client.query.call_count == 1


def test_live_gemini_failure_keeps_the_evidence(monkeypatch):
    client, llm = _live(monkeypatch, ServiceError("Gemini unavailable."))
    app = AppTest.from_function(live_page).run()
    app.chat_input[0].set_value(TYPED).run()
    assert not app.exception
    assert _first_row(app)["Overdue"] == "2"
    assert any("Gemini unavailable" in warning.value for warning in app.warning)


def test_gemini_outage_is_a_warning_not_an_out_of_scope_reply(monkeypatch):
    _live(monkeypatch)
    llm = Mock()
    llm.generate.side_effect = ServiceError("Gemini was unavailable. The underlying evidence is still available.")
    monkeypatch.setattr(ask, "services", lambda settings: (None, None, llm))
    app = AppTest.from_function(live_page).run()
    app.chat_input[0].set_value(TYPED).run()  # the planning call itself fails
    assert not app.exception
    assert any("Gemini was unavailable" in w.value and "Try again in a minute" in w.value for w in app.warning)
    assert not any("try Explore" in caption.value for caption in app.caption)


def test_every_try_one_example_has_a_valid_known_plan():
    from services.data import GROUPS
    assert set(ask.KNOWN_PLANS) == set(ask.TRY_ONE)
    for group, metric in ask.KNOWN_PLANS.values():
        assert group in GROUPS and metric in ("open", "overdue")


def test_try_one_skips_the_planning_call_and_says_so(monkeypatch):
    client, llm = _live(monkeypatch)
    llm.generate.side_effect = ["Public Works leads the open backlog."]  # only the summary call
    app = AppTest.from_function(live_page).run()
    app.button[1].click().run()
    assert not app.exception
    assert llm.generate.call_count == 1 and client.query.call_count == 1
    assert any(block.value == "Public Works leads the open backlog." for block in app.markdown)
    assert any("Try one example, so the app used its known plan" in block.value for block in app.markdown)


def test_try_one_still_shows_its_data_when_gemini_is_busy(monkeypatch):
    from services.assistant import BUSY
    client, llm = _live(monkeypatch)
    llm.generate.side_effect = ServiceError(BUSY)
    app = AppTest.from_function(live_page).run()
    app.button[1].click().run()
    assert not app.exception
    assert _first_row(app)["Open"] == "7"  # the evidence appears even though Gemini failed
    assert any("busy" in warning.value for warning in app.warning)


def test_backup_model_is_noted_on_the_answer(monkeypatch):
    client, llm = _live(monkeypatch)
    llm.generate.side_effect = ["Public Works leads."]
    llm.last_model = "gemini-backup"
    app = AppTest.from_function(live_page).run()
    app.button[1].click().run()
    assert any("backup model" in caption.value for caption in app.caption)


def test_configuration_errors_are_not_told_to_try_again(monkeypatch):
    from services.assistant import NOT_ALLOWED
    _live(monkeypatch)
    llm = Mock()
    llm.generate.side_effect = ServiceError(NOT_ALLOWED)
    monkeypatch.setattr(ask, "services", lambda settings: (None, None, llm))
    app = AppTest.from_function(live_page).run()
    app.chat_input[0].set_value(TYPED).run()
    assert any(w.value == NOT_ALLOWED for w in app.warning)


def test_neighborhood_answers_report_requests_without_a_location(monkeypatch):
    client, llm = _live(monkeypatch)
    client.query.return_value.result.return_value = [
        dict(group_name="Dorchester", open_requests=9, overdue_open_requests=4, source_loaded_at=None,
             excluded_for_freshness=0, unassigned_open_requests=12)]
    llm.generate.side_effect = ["Dorchester leads."]
    app = AppTest.from_function(live_page).run()
    app.button[0].click().run()
    assert any("12 open requests have no usable location" in c.value for c in app.caption)
    evidence = llm.generate.call_args[0][1]
    assert evidence["open_requests_without_a_usable_location"] == 12 and "location" in evidence["neighborhood_basis"]
    sql = client.query.call_args[0][0]
    assert "neighborhood_geo AS group_name" in sql and "neighborhood_boundaries" in sql and "WHERE assigned AND" in sql


def test_evidence_table_and_bars_follow_the_design():
    app = AppTest.from_function(demo_page).run()
    app.button[0].click().run()
    html = _html(app)
    assert '<th class="num">Open</th><th class="num">Overdue</th>' in html  # light table, numbers right-aligned
    assert "<strong>1</strong>" in html  # the measured column (Overdue) is bold
    assert "Overdue open requests" in html and html.count('class="b311-row"') == 3  # one blue bar per group
    assert html.count("b311-bar") >= 3
