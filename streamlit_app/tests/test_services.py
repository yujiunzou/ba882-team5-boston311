from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import requests

from services.assistant import question_plan
from services.demo import DemoPredictor
from services.prediction import PredictionAPI, is_stale, rank_predictions
from services.settings import ServiceError, Settings


@pytest.fixture
def settings(monkeypatch):
    for name in ("OPS_MODE", "OPS_LLM_PROVIDER", "OPS_FRESHNESS_HOURS", "OPS_MAX_BYTES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPS_PREDICTION_URL", "https://dev.example.test")
    return Settings.from_env()


def prediction_body():
    now = datetime.now(timezone.utc).isoformat()
    return dict(service_request_key="new:1", model_version_id="test-version", model_type="fixture",
                feature_set="test-features", model_status="candidate", risk_score=.8,
                classification_threshold=.63, prediction=1, risk_level="High",
                environment="development", source_loaded_at=now, predicted_at=now)


def test_authenticated_prediction_contract(settings):
    def post(url, **kwargs):
        assert url == "https://dev.example.test"
        assert kwargs["json"] == {"service_request_key": "new:1"}
        assert kwargs["headers"] == {"Authorization": "Bearer test-token"}
        assert kwargs["allow_redirects"] is False
        return SimpleNamespace(status_code=200, json=prediction_body)

    api = PredictionAPI(replace(settings, endpoint="https://dev.example.test"), lambda _: "test-token", post)
    assert api.predict(" new:1 ").threshold == .63


@pytest.mark.parametrize(("status", "message"), [
    (401, "ID token"), (403, "invoke"), (404, "not found"), (422, "ineligible"),
    (429, "rate limited"), (500, "unexpected error"),
])
def test_api_failures(settings, status, message):
    api = PredictionAPI(settings, lambda _: "test-token", lambda *a, **k: SimpleNamespace(status_code=status))
    with pytest.raises(ServiceError, match=message):
        api.predict("new:1")


@pytest.mark.parametrize(("field", "value"), [
    ("risk_score", float("nan")), ("model_version_id", ""), ("environment", "production"),
    ("model_status", "production"), ("model_status", "retired"), ("service_request_key", "new:2"), ("classification_threshold", 0),
    ("prediction", 0), ("predicted_at", None),
])
def test_invalid_prediction_contract(settings, field, value):
    api = PredictionAPI(settings, lambda _: "test-token", lambda *a, **k: SimpleNamespace(
        status_code=200, json=lambda: prediction_body() | {field: value}))
    with pytest.raises(ServiceError, match="invalid metadata"):
        api.predict("new:1")


def test_production_prediction_accepted(settings):
    body = prediction_body() | {"environment": "production", "model_status": "production"}
    api = PredictionAPI(settings, lambda _: "test-token",
                        lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: body))
    assert api.predict("new:1").environment == "production"


def test_network_timeout(settings):
    def timeout(*args, **kwargs):
        raise requests.Timeout()
    with pytest.raises(ServiceError, match="reached"):
        PredictionAPI(settings, lambda _: "test-token", timeout).predict("new:1")


def test_freshness():
    now = datetime.now(timezone.utc)
    assert is_stale(None, 24, now)
    assert is_stale(now + timedelta(seconds=1), 24, now)
    assert is_stale(now - timedelta(hours=25), 24, now)
    assert not is_stale(now - timedelta(hours=24), 24, now)


def test_top_k_with_failed_record():
    results, failures = rank_predictions(DemoPredictor(), ["demo:1002", "missing", "demo:1001", "demo:1001"], 1, 24)
    assert [prediction.key for prediction in results] == ["demo:1001"]
    assert list(failures) == ["missing"]


def test_stale_score_is_excluded():
    class Stale(DemoPredictor):
        def predict(self, key, token=None):
            return replace(super().predict(key, token), source_loaded_at=None)
    results, failures = rank_predictions(Stale(), ["demo:1001"], 1, 24)
    assert results == []
    assert "stale" in failures["demo:1001"]


def test_model_rollover_disables_ranking():
    class Rollover(DemoPredictor):
        def predict(self, key, token=None):
            return replace(super().predict(key, token), version=key)
    with pytest.raises(ServiceError, match="changed"):
        rank_predictions(Rollover(), ["demo:1001", "demo:1002"], 1, 24)


@pytest.mark.parametrize("result", [
    "DROP TABLE x",
    '{"supported":true,"group":"anything","metric":"overdue"}',
    '{"supported":false,"group":"department","metric":"overdue"}',
    '{"supported":true,"group":"department","metric":"overdue","sql":"SELECT 1"}',
])
def test_reject_invalid_llm_plan(result):
    llm = SimpleNamespace(generate=lambda *args: result)
    with pytest.raises(ServiceError, match="supported read-only"):
        question_plan("Question", llm, False)


def test_valid_llm_plan():
    llm = SimpleNamespace(generate=lambda *args: '{"supported":true,"group":"service_type","metric":"open"}')
    assert question_plan("Which service types have the most open requests?", llm, False) == ("service_type", "open")


@pytest.mark.parametrize("dataset", ["boston311", "boston311_mlops", "boston311_analytics_copy", ""])
def test_live_rejects_other_shared_datasets(monkeypatch, dataset):
    monkeypatch.setenv("OPS_MODE", "live")
    monkeypatch.setenv("OPS_DATASET", dataset)
    with pytest.raises(ServiceError, match="isolated"):
        Settings.from_env()


def test_live_accepts_the_production_dataset(monkeypatch):
    monkeypatch.setenv("OPS_MODE", "live")
    monkeypatch.setenv("OPS_DATASET", "boston311_analytics")
    monkeypatch.setenv("OPS_LLM_PROVIDER", "vertex")
    assert Settings.from_env().dataset == "boston311_analytics"


def test_live_assistant_without_prediction_endpoint(monkeypatch):
    monkeypatch.setenv("OPS_MODE", "live")
    monkeypatch.setenv("OPS_DATASET", "boston311_fengqing_dev")
    monkeypatch.setenv("OPS_LLM_PROVIDER", "vertex")
    monkeypatch.delenv("OPS_PREDICTION_URL", raising=False)
    config = Settings.from_env()
    assert config.endpoint == ""
    def unexpected_auth(_):
        pytest.fail("Prediction auth must not run without an endpoint")
    with pytest.raises(ServiceError, match="OPS_PREDICTION_URL"):
        PredictionAPI(config, token_provider=unexpected_auth).token()


@pytest.mark.parametrize("endpoint", [
    "http://dev.example.test",
    "https://user:password@dev.example.test",
    "https://dev.example.test?token=x",
    "https://dev.example.test#fragment",
])
def test_optional_prediction_endpoint_still_validated(monkeypatch, endpoint):
    monkeypatch.setenv("OPS_MODE", "live")
    monkeypatch.setenv("OPS_DATASET", "boston311_fengqing_dev")
    monkeypatch.setenv("OPS_LLM_PROVIDER", "vertex")
    monkeypatch.setenv("OPS_PREDICTION_URL", endpoint)
    with pytest.raises(ServiceError, match="HTTPS development prediction URL"):
        Settings.from_env()


def test_truncated_gemini_response_is_not_presented(monkeypatch, settings):
    from contextlib import nullcontext
    from google import genai
    from google.genai import types
    from services.assistant import VertexLLM
    response = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)],
        text="Partial explanation",
    )
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: response))
    monkeypatch.setattr(genai, "Client", lambda **kwargs: nullcontext(client))
    llm = VertexLLM(replace(settings, llm_model="gemini-4-hydrogen"))
    with pytest.raises(ServiceError, match="generation limit"):
        llm.generate("Summarize verified counts", {})
