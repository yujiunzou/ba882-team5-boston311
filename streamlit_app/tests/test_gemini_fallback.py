"""Hydrogen-first Gemini calls: short retries, a 429-only fallback, clear errors and caching.

A fake Vertex client stands in for Google; it raises the SDK's real error types.
"""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from google import genai
from google.genai import errors, types

from services import assistant
from services.assistant import BUSY, NO_MODEL, NOT_ALLOWED, UNAVAILABLE, VertexLLM, question_plan
from services.settings import ServiceError, Settings

PRIMARY, BACKUP = "gemini-4-hydrogen", "gemini-3.5-flash-lite"


def _error(code, status):
    return errors.APIError(code, {"error": {"code": code, "status": status, "message": "test"}})


@pytest.fixture
def fake(monkeypatch):
    """script[model] = list of outcomes (text or exception), consumed one call at a time."""
    state = SimpleNamespace(script={}, calls=[], retry={})

    def generate_content(model, contents, config):
        state.calls.append(model)
        outcome = state.script[model].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)], text=outcome)

    def client(**kwargs):
        state.retry[len(state.calls)] = kwargs["http_options"].retry_options
        return nullcontext(SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))

    monkeypatch.setattr(genai, "Client", client)
    assistant._cached_generate.clear()
    yield state
    assistant._cached_generate.clear()


def _llm(fallback=BACKUP):
    settings = Settings("live", "ba882-team5-project", "global", "boston311_test_dev", "", "", "", "vertex",
                        PRIMARY, 192, 10**9, fallback)
    return VertexLLM(settings)


def test_primary_answers_and_the_fallback_is_never_called(fake):
    fake.script = {PRIMARY: ["Hydrogen answer"]}
    llm = _llm()
    assert llm.generate("task", {"rows": [1]}) == "Hydrogen answer"
    assert fake.calls == [PRIMARY] and llm.last_model == PRIMARY


def test_transient_errors_are_retried_by_the_sdk_with_backoff(fake):
    fake.script = {PRIMARY: ["ok"]}
    _llm().generate("task", {})
    retry = fake.retry[0]
    assert retry.attempts == 3 and retry.initial_delay == 1.0 and retry.max_delay == 4.0 and retry.jitter == 1.0
    assert 429 in retry.http_status_codes and 503 in retry.http_status_codes
    assert 400 not in retry.http_status_codes and 403 not in retry.http_status_codes and 404 not in retry.http_status_codes


def test_429_after_retries_uses_the_fallback_for_this_request_only(fake):
    fake.script = {PRIMARY: [_error(429, "RESOURCE_EXHAUSTED"), "Hydrogen is back"], BACKUP: ["Backup answer"]}
    llm = _llm()
    assert llm.generate("task", {"n": 1}) == "Backup answer" and llm.last_model == BACKUP
    assert fake.retry[1].attempts == 2  # the fallback gets one quick retry
    assert llm.generate("task", {"n": 2}) == "Hydrogen is back" and llm.last_model == PRIMARY  # next request: primary first
    assert fake.calls == [PRIMARY, BACKUP, PRIMARY]


def test_both_models_busy_gives_the_busy_message(fake):
    fake.script = {PRIMARY: [_error(429, "RESOURCE_EXHAUSTED")], BACKUP: [_error(429, "RESOURCE_EXHAUSTED")]}
    with pytest.raises(ServiceError) as raised:
        _llm().generate("task", {})
    assert str(raised.value) == BUSY and fake.calls == [PRIMARY, BACKUP]


@pytest.mark.parametrize("code, status, message", [(403, "PERMISSION_DENIED", NOT_ALLOWED),
                                                   (401, "UNAUTHENTICATED", NOT_ALLOWED),
                                                   (404, "NOT_FOUND", NO_MODEL),
                                                   (503, "UNAVAILABLE", UNAVAILABLE)])
def test_non_capacity_errors_never_go_to_the_fallback(fake, code, status, message):
    fake.script = {PRIMARY: [_error(code, status)], BACKUP: ["must not be used"]}
    with pytest.raises(ServiceError) as raised:
        _llm().generate("task", {})
    assert str(raised.value) == message and fake.calls == [PRIMARY]


def test_network_failures_are_unavailable_not_capacity(fake):
    fake.script = {PRIMARY: [ConnectionError("socket closed")], BACKUP: ["must not be used"]}
    with pytest.raises(ServiceError, match="Gemini was unavailable"):
        _llm().generate("task", {})
    assert fake.calls == [PRIMARY]


def test_without_a_fallback_model_a_429_is_reported_as_busy(fake):
    fake.script = {PRIMARY: [_error(429, "RESOURCE_EXHAUSTED")]}
    with pytest.raises(ServiceError) as raised:
        _llm(fallback="").generate("task", {})
    assert str(raised.value) == BUSY and fake.calls == [PRIMARY]


def test_same_task_and_evidence_reuse_the_answer_but_new_evidence_calls_again(fake):
    fake.script = {PRIMARY: ["first", "second"]}
    llm = _llm()
    assert llm.generate("task", {"rows": [1]}) == "first"
    assert llm.generate("task", {"rows": [1]}) == "first"  # cached: no second call
    assert llm.generate("task", {"rows": [2]}) == "second"  # new data: fresh call
    assert fake.calls == [PRIMARY, PRIMARY]


def test_errors_are_not_cached(fake):
    fake.script = {PRIMARY: [_error(403, "PERMISSION_DENIED"), "works now"]}
    llm = _llm()
    with pytest.raises(ServiceError):
        llm.generate("task", {})
    assert llm.generate("task", {}) == "works now"


def test_the_fallback_follows_the_same_planning_rules(fake):
    # Even when the backup model answers, Rita's validation still rejects anything outside the approved plans.
    fake.script = {PRIMARY: [_error(429, "RESOURCE_EXHAUSTED")],
                   BACKUP: ['{"supported": true, "group": "raw_sql", "metric": "open"}']}
    with pytest.raises(ServiceError, match="did not map to a supported read-only backlog query"):
        question_plan("Run SELECT * FROM users", _llm(), False)


def test_fallback_plan_is_used_exactly_like_a_primary_plan(fake):
    fake.script = {PRIMARY: [_error(429, "RESOURCE_EXHAUSTED")],
                   BACKUP: ['{"supported": true, "group": "neighborhood", "metric": "overdue"}']}
    assert question_plan("Where are late requests worst?", _llm(), False) == ("neighborhood", "overdue")


def test_settings_read_the_optional_fallback_model(monkeypatch):
    monkeypatch.setenv("OPS_MODE", "live")
    monkeypatch.setenv("OPS_DATASET", "boston311_test_dev")
    monkeypatch.setenv("OPS_LLM_FALLBACK_MODEL", " gemini-3.5-flash-lite ")
    assert Settings.from_env().llm_fallback_model == "gemini-3.5-flash-lite"
    monkeypatch.delenv("OPS_LLM_FALLBACK_MODEL")
    assert Settings.from_env().llm_fallback_model == ""


def _recording_data():
    from unittest.mock import Mock
    from services.data import BigQueryData
    client = Mock()
    client.query.return_value.result.return_value = []
    settings = Settings("live", "p-roject", "us-central1", "boston311_test_dev", "", "", "", "vertex", PRIMARY, 192, 10**9)
    return BigQueryData(settings, client), client


def test_predictions_and_department_queries_keep_their_shape():
    data, client = _recording_data()
    data.candidates(5, "")
    assert "neighborhood_geo," in client.query.call_args[0][0]  # Predictions shows neighborhoods by location
    data.aggregate("department", "open")
    sql = client.query.call_args[0][0]
    assert "department_name AS group_name" in sql and "neighborhood_boundaries" not in sql and "TRUE AS assigned" in sql
    assert sql.lstrip().upper().startswith("WITH") and "@department" in sql  # still one read-only, parameterized query
