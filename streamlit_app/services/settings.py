import os
import re
from dataclasses import dataclass
from urllib.parse import urlsplit


class ServiceError(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    mode: str
    project: str
    location: str
    dataset: str
    endpoint: str
    audience: str
    impersonate: str
    provider: str
    llm_model: str
    freshness_hours: int
    max_bytes: int
    llm_fallback_model: str = ""  # optional second Gemini model, used only when the first returns 429

    @classmethod
    def from_env(cls):
        project = os.getenv("OPS_PROJECT", "ba882-team5-project")
        dataset = os.getenv("OPS_DATASET", "")
        mode = os.getenv("OPS_MODE", "demo")
        endpoint = os.getenv("OPS_PREDICTION_URL", "")
        location = os.getenv("OPS_LOCATION", "us-central1")
        provider = os.getenv("OPS_LLM_PROVIDER", "vertex" if mode == "live" else "demo")
        if mode not in {"demo", "live"} or provider not in {"vertex", "demo", "off"}:
            raise ServiceError("Invalid app mode or LLM provider.")
        if mode == "live":
            url = urlsplit(endpoint)
            if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project):
                raise ServiceError("Set a valid BigQuery project ID.")
            # Production (read-only from the app) or an isolated developer dataset; nothing else.
            if not re.fullmatch(r"boston311_analytics|boston311_[a-zA-Z0-9_]+_dev", dataset):
                raise ServiceError("Set OPS_DATASET to boston311_analytics or your isolated boston311_<name>_dev dataset.")
            if endpoint and (url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment):
                raise ServiceError("Set an HTTPS development prediction URL without credentials or query parameters.")
            if provider == "demo":
                raise ServiceError("Use Vertex or disable AI in live mode.")
        if mode == "demo" and provider == "vertex":
            raise ServiceError("Demo mode uses local fixtures. Select demo or off for the AI provider.")
        hours = int(os.getenv("OPS_FRESHNESS_HOURS", "192"))
        max_bytes = int(os.getenv("OPS_MAX_BYTES", "1000000000"))
        if hours < 1 or max_bytes < 1:
            raise ServiceError("Freshness and query cost limits must be positive.")
        return cls(mode, project, location, dataset, endpoint,
                   os.getenv("OPS_PREDICTION_AUDIENCE") or endpoint,
                   os.getenv("OPS_IMPERSONATE_SERVICE_ACCOUNT", ""), provider,
                   os.getenv("OPS_LLM_MODEL", ""), hours, max_bytes,
                   os.getenv("OPS_LLM_FALLBACK_MODEL", "").strip())
