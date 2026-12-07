from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from services.data import BigQueryData
from services.settings import ServiceError, Settings
from views import assistant

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_entrypoint(monkeypatch):
    monkeypatch.setenv("OPS_MODE", "demo")
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert app.title[0].value == "How is 311 working in your neighborhood?"


def test_risk_flow():
    app = AppTest.from_function(risk_page).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "0.86"  # risk scores are shown from 0 to 1
    app.text_input[0].set_value("demo:1005")
    app.button[0].click().run()
    assert "ineligible" in app.error[0].value


def test_planning_flow():
    app = AppTest.from_function(planning_page).run()
    app.button[0].click().run()
    assert not app.exception
    html = " ".join(block.value for block in app.get("html"))
    first_row = html[html.index("<tbody>"):html.index("</tr>", html.index("<tbody>"))]
    assert "demo:1001" in first_row and "0.86" in first_row  # rank 1, with its risk score from 0 to 1
    assert "Suggested review" in html


def test_qa_flow():
    app = AppTest.from_function(assistant_page).run()
    app.text_input[0].set_value("Which neighborhoods have the most overdue requests?")
    app.button[0].click().run()
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["group_name"] == "East Boston"


def test_llm_answer_failure_preserves_query_evidence(monkeypatch):
    client = Mock()
    client.query.return_value.result.return_value = [
        dict(group_name="Public Works", open_requests=7, overdue_open_requests=2,
             source_loaded_at=None, excluded_for_freshness=3),
    ]
    settings = live_settings(monkeypatch)
    llm = Mock()
    llm.generate.side_effect = [
        '{"supported":true,"group":"department","metric":"overdue"}',
        ServiceError("Gemini unavailable."),
    ]
    monkeypatch.setattr(assistant, "services", lambda settings: (BigQueryData(settings, client), None, llm))
    app = AppTest.from_function(assistant_page).run()
    app.text_input[0].set_value("Which departments have the most overdue requests?")
    app.button[0].click().run()
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["overdue_open_requests"] == 2
    assert any("Gemini unavailable" in warning.value for warning in app.warning)
    assert client.query.call_count == 1


def test_bigquery_candidates_parameterize_department(monkeypatch):
    client = Mock()
    client.query.return_value = SimpleNamespace(result=lambda timeout: [{"service_request_key": "new:1"}])
    settings = live_settings(monkeypatch)
    department = "test' department"
    assert BigQueryData(settings, client).candidates(12, department) == [{"service_request_key": "new:1"}]
    args, kwargs = client.query.call_args
    assert department not in args[0]
    assert "`ba882-team5-project.boston311_case_dev.fct_service_requests`" in args[0]
    assert kwargs["location"] == "us-central1"
    config = kwargs["job_config"]
    assert config.maximum_bytes_billed == settings.max_bytes
    assert {p.name: p.value for p in config.query_parameters}["department"] == department


def live_settings(monkeypatch):
    monkeypatch.setenv("OPS_MODE", "live")
    monkeypatch.setenv("OPS_DATASET", "boston311_case_dev")
    monkeypatch.setenv("OPS_PREDICTION_URL", "https://dev.example.test")
    return Settings.from_env()


def risk_page():
    from services.settings import Settings
    from views import risk
    risk.render(Settings.from_env())


def planning_page():
    from services.settings import Settings
    from views import planning
    planning.render(Settings.from_env())


def assistant_page():
    from services.settings import Settings
    from views import assistant
    assistant.render(Settings.from_env())
