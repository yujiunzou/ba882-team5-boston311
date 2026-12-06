from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import requests

from services.settings import ServiceError

BATCH_LIMIT = 20


def timestamp(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def is_stale(value, hours, now=None):
    loaded = timestamp(value)
    current = now or datetime.now(timezone.utc)
    return loaded is None or current - loaded > timedelta(hours=hours) or loaded > current


# (environment, model_status) pairs the app accepts. Production is the deployed
# model; development/candidate is kept for testing against the dev endpoint.
ACCEPTED_DEPLOYMENTS = {("production", "production"), ("development", "candidate")}


@dataclass(frozen=True)
class Prediction:
    key: str
    version: str
    model_type: str
    feature_set: str
    threshold: float | None
    score: float
    level: str
    source_loaded_at: datetime | None
    predicted_at: datetime
    environment: str

    @classmethod
    def from_response(cls, key, data):
        if data["service_request_key"] != key:
            raise ValueError("Unexpected request key")
        if (data["environment"], data["model_status"]) not in ACCEPTED_DEPLOYMENTS:
            raise ValueError("Expected a development candidate or the production model")
        for field in ("model_version_id", "model_type", "feature_set"):
            if not isinstance(data[field], str) or not data[field].strip():
                raise ValueError("Missing model metadata")
        score = float(data["risk_score"])
        threshold = float(data["classification_threshold"])
        predicted_at = timestamp(data["predicted_at"])
        level = data["risk_level"]
        prediction = data["prediction"]
        # The endpoint rounds scores to six places after applying its threshold.
        if (not 0 <= score <= 1 or not 0 < threshold < 1 or predicted_at is None
                or prediction not in (0, 1) or level != ("High" if prediction else "Low")
                or (abs(score - threshold) > 0.0000005 and prediction != int(score >= threshold))):
            raise ValueError("Invalid score, classification or timestamp")
        return cls(key, data["model_version_id"], data["model_type"], data["feature_set"],
                   threshold, score, level, timestamp(data["source_loaded_at"]),
                   predicted_at, data["environment"])


def google_token(settings, service_identity=None):
    import google.auth
    from google.auth import impersonated_credentials
    from google.auth.transport.requests import Request
    from google.oauth2 import id_token

    request = Request()
    if service_identity is not None:
        from google.oauth2.service_account import IDTokenCredentials

        credentials = IDTokenCredentials(
            service_identity.signer,
            service_account_email=service_identity.service_account_email,
            token_uri="https://oauth2.googleapis.com/token",
            target_audience=settings.audience,
        )
        credentials.refresh(request)
        return credentials.token
    if not settings.impersonate:
        return id_token.fetch_id_token(request, settings.audience)
    source, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    target = impersonated_credentials.Credentials(
        source_credentials=source, target_principal=settings.impersonate,
        target_scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    credentials = impersonated_credentials.IDTokenCredentials(
        target, target_audience=settings.audience, include_email=True,
    )
    credentials.refresh(request)
    return credentials.token


class PredictionAPI:
    def __init__(self, settings, token_provider=google_token, post=requests.post):
        self.settings = settings
        self.token_provider = token_provider
        self.post = post

    def token(self):
        if not self.settings.endpoint:
            raise ServiceError("Set OPS_PREDICTION_URL to use request risk prediction.")
        try:
            return self.token_provider(self.settings)
        except Exception as exc:
            raise ServiceError("Could not obtain a Google ID token for the prediction API.") from exc

    def predict(self, key, token=None):
        key = key.strip()
        if not key or len(key) > 200:
            raise ServiceError("Enter a service request key of 1 to 200 characters.")
        token = token or self.token()
        try:
            response = self.post(
                self.settings.endpoint, json={"service_request_key": key},
                headers={"Authorization": f"Bearer {token}"}, timeout=(5, 15),
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise ServiceError("Prediction API could not be reached.") from exc
        errors = {
            401: "Prediction API rejected the ID token.",
            403: "The current identity cannot invoke the prediction API.",
            404: "Request was not found in the prediction feature table.",
            422: "Request is ineligible for prediction. Check status, freshness and target dates.",
            429: "Prediction API is rate limited. Try again later.",
        }
        if response.status_code != 200:
            raise ServiceError(errors.get(response.status_code, "Prediction API returned an unexpected error."))
        try:
            return Prediction.from_response(key, response.json())
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise ServiceError("Prediction API returned invalid metadata or an unexpected model.") from exc


def rank_predictions(predictor, keys, top_k, freshness_hours):
    keys = list(dict.fromkeys(keys))
    if not 1 <= top_k <= BATCH_LIMIT or len(keys) > BATCH_LIMIT:
        raise ServiceError(f"Use up to {BATCH_LIMIT} candidates and a valid Top-K.")
    if not keys:
        return [], {}
    token = predictor.token()

    def score(key):
        try:
            return key, predictor.predict(key, token)
        except ServiceError as exc:
            return key, str(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(score, keys))
    predictions = [result for result in results.values() if isinstance(result, Prediction)]
    signatures = {(p.version, p.model_type, p.feature_set, p.threshold, p.environment) for p in predictions}
    if len(signatures) > 1:
        raise ServiceError("Model metadata changed during scoring. The batch cannot be ranked. Rerun it.")
    failures = {key: result for key, result in results.items() if isinstance(result, str)}
    fresh = []
    for prediction in predictions:
        if is_stale(prediction.source_loaded_at, freshness_hours):
            failures[prediction.key] = "Prediction input is stale or has no load timestamp."
        else:
            fresh.append(prediction)
    return sorted(fresh, key=lambda p: (-p.score, p.key))[:top_k], failures
