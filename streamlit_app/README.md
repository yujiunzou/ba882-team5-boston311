# Boston 311 AI Operations Assistant

| Page | Workflow |
| --- | --- |
| Request Risk Analysis | Score one eligible open request. Show the model version, feature set, threshold, timestamps, and a Gemini summary when configured and fresh. |
| Priority and Resource Planning | Select up to 20 fresh candidates by nearest deadline, optionally by department. Score through the single-request API with up to four concurrent calls. Rank the successful fresh results by score and request key. Discard the ranking if any successful responses disagree on model metadata. Gemini suggests triage checks. |
| AI Assistant | Interpret a question about the current open or overdue backlog, run a fixed BigQuery aggregate, display its evidence, and let Gemini summarize the counts. |

Demo mode runs entirely locally. The request keys and scores are fictional and the narratives are scripted. Use `demo:1001` for success and `demo:1005` for an ineligible request. In live mode, an unavailable backend surfaces an error and demo records are never substituted.

## Branch and contract review

- Target branch `main` contains the staging, intermediate and marts models. This app only adds `streamlit_app/`. The root Dockerfile and dependency file still belong to Airflow.
- Read-only reference `janice/ml-final-integration` at `54840bc6` supplies the V1/V2 feature schemas and the prediction function. The API accepts an authenticated POST with `{"service_request_key":"new:<case_id>"}`. It returns a score, threshold, classification, feature set, model type, version, environment and timestamps. The API determines eligibility and returns 404 for missing features and 422 for ineligible requests.
- The API resolves the registered version using the `model_version`, `training_run` and `dataset` tables. Development requires a configured candidate version with a successful run. Production uses an approved version with an active full-traffic deployment. The deployment DAG records registry metadata. The prediction function is deployed separately. The app accepts a development candidate (`environment=development`, `model_status=candidate`) or the production model (`environment=production`, `model_status=production`). Mixed or unknown pairs are rejected. It has no direct access to registry tables or artifacts.
- Live reads use the development copy of `fct_service_requests`. `service_request_key`, `case_status`, `is_closed`, `is_status_current`, `opened_at`, `target_close_at`, and `_loaded_at` govern eligibility and freshness. The username-scoped dataset must already contain the mart. Keep the model endpoint's development feature dataset aligned with the mart.
- Q&A uses one aggregate tool with fixed dimension and metric enums and displays up to ten groups. It uses `SELECT` only, bounds bytes billed, and sends neither addresses nor individual request keys to the LLM. Counts exclude stale/unknown status records and use Boston local time for the overdue comparison. Historical analysis, arbitrary SQL, filtered questions, and forecasts are out of scope.

## Cloud Shell demo

Clone the repository and run the app locally in Cloud Shell. Until PR #38 is merged, use `--branch bill/streamlit-app` instead of `main`.

```bash
git clone --single-branch --branch main https://github.com/yujiunzou/ba882-team5-boston311.git
cd ba882-team5-boston311/streamlit_app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
OPS_MODE=demo python -m streamlit run app.py --server.headless=true --server.address=0.0.0.0 --server.port=8080
```

Open Cloud Shell Web Preview on port 8080.

## Streamlit Community Cloud

### Demo deployment

1. Sign in at [share.streamlit.io](https://share.streamlit.io/) with a GitHub account that can deploy from this repository.
2. Select **Create app** → **Deploy a public app from GitHub** (or the GitHub deployment option shown in your workspace). Enter repository `yujiunzou/ba882-team5-boston311`, branch `main`, and main file path `streamlit_app/app.py`. Community Cloud reads the theme from the repository-root `.streamlit/config.toml`, which matches `streamlit_app/.streamlit/config.toml`.
3. Open **Advanced settings**, select **Python 3.12**, and leave **Secrets** empty for the default demo. Optionally set `OPS_MODE = "demo"` in Secrets. Keep GCP and OAuth credentials out of the demo deployment.
4. Click **Deploy**. Community Cloud uses `streamlit_app/requirements.txt`, which takes precedence over the repository's Airflow dependencies. Try `demo:1001` on the risk page.

### Optional private live deployment

Set app visibility to private and invite approved viewers by email. Use only an existing OAuth web client approved for the app's exact callback URL and an existing approved service-account credential with the least privileges needed for the isolated mart, endpoint and Vertex access. A public demo can stay credential-free. If either live credential is unavailable, stay in demo mode until it has been provided through approved channels.

In the Community Cloud app's **Settings → Secrets**, use this TOML layout. The placeholders require approved values. Keep this configuration in the app settings.

```toml
OPS_MODE = "live"
OPS_HOST = "community"
OPS_PROJECT = "ba882-team5-project"
OPS_LOCATION = "us-central1"
OPS_DATASET = "boston311_YOURNAME_dev"
OPS_PREDICTION_URL = "https://YOUR_EXISTING_DEVELOPMENT_PREDICTOR"
OPS_PREDICTION_AUDIENCE = "https://YOUR_PREDICTOR_AUDIENCE"
OPS_LLM_PROVIDER = "vertex"
OPS_LLM_MODEL = "YOUR_APPROVED_GEMINI_MODEL"

[ops_community]
allowed_emails = ["operator@example.com"]

[auth]
redirect_uri = "https://YOUR-APP.streamlit.app/oauth2callback"
cookie_secret = "REPLACE_WITH_A_STRONG_RANDOM_VALUE"
client_id = "YOUR_APPROVED_GOOGLE_OAUTH_CLIENT_ID"
client_secret = "YOUR_APPROVED_GOOGLE_OAUTH_CLIENT_SECRET"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"

[ops_gcp_service_account]
type = "service_account"
client_email = "YOUR_EXISTING_APPROVED_SERVICE_ACCOUNT_EMAIL"
token_uri = "https://oauth2.googleapis.com/token"
private_key = "YOUR_EXISTING_APPROVED_PRIVATE_KEY_WITH_ESCAPED_NEWLINES"
```

The app validates a signed-in Google's verified email against the allowlist before loading the service identity. It uses that identity for BigQuery, Vertex, and audience-bound prediction ID tokens. If the endpoint URL already matches its token audience, omit `OPS_PREDICTION_AUDIENCE`. Cloud Shell and Cloud Run continue to use their ADC-based paths. Community Cloud live mode does not use `OPS_IMPERSONATE_SERVICE_ACCOUNT`.

## Cloud Shell live development

Use an existing, approved development endpoint, dataset, ADC principal, and Vertex model. For local development, use a loopback listener or a trusted authenticated front end. The app performs its backend calls under a single configured server identity.

```bash
cd ~/ba882-team5-boston311/streamlit_app
source .venv/bin/activate
cp -n .env.example .env
${EDITOR:-nano} .env
gcloud auth application-default login
set -a
source .env
set +a
python -m streamlit run app.py --server.headless=true --server.address=127.0.0.1 --server.port=8080
```

Set `OPS_MODE=live`, `OPS_DATASET=boston311_<name>_dev`, `OPS_PREDICTION_URL` to the existing development function URL, and `OPS_LLM_MODEL` to an approved Gemini model available in `OPS_LOCATION`. If the token audience differs from the endpoint URL, set `OPS_PREDICTION_AUDIENCE` to the invoker audience. For user ADC, configure `OPS_IMPERSONATE_SERVICE_ACCOUNT` with an existing service account that can invoke the predictor and that your ADC principal can already impersonate for ID tokens. Attached Cloud Run identities can use metadata-issued ID tokens by leaving this field empty.

Gemini fallback: set `OPS_LLM_FALLBACK_MODEL` (for example `gemini-3.5-flash-lite`) to use a second model only when `OPS_LLM_MODEL` returns HTTP 429 (`RESOURCE_EXHAUSTED`, Google's shared capacity for that model is full) after two short SDK retries with exponential backoff. The fallback gets the same policy, task, evidence and JSON schema, so it has no extra permissions, and every request starts again with the primary model. Permission (401/403), missing model (404), bad request (400) and network errors are never sent to the fallback; they show a specific message, and the details go to the server log. Leave it empty for no fallback. Answers are cached for an hour by task and exact evidence, so repeated questions do not call Gemini again, and new data always gets a fresh answer. The three Try one examples on Ask use their known plans and skip the planning call.

Neighborhood questions in Ask and the Predictions table use `neighborhood_geo` (neighborhood by request location, from dbt), the same as Home, Explore and Neighborhoods. Only the 17 neighborhoods with a City boundary are listed; open requests without a usable location are counted and reported separately.

Vertex is the default live provider. `OPS_LLM_PROVIDER=off` leaves prediction and ranking available and disables AI features. Alternate providers can implement the `generate(task, evidence, schema=None)` interface. The default freshness window is 192 hours to accommodate weekly ingestion. The default BigQuery per-query cap is 1 GB. Both are configurable.

### Production prediction endpoint

To score with the deployed production model while still reading analytics from your development dataset, set:

```bash
OPS_PREDICTION_URL=https://boston311-ml-predict-rv6refc6pq-uc.a.run.app
OPS_PREDICTION_AUDIENCE=https://boston311-ml-predict-rv6refc6pq-uc.a.run.app
OPS_IMPERSONATE_SERVICE_ACCOUNT=boston311-streamlit@ba882-team5-project.iam.gserviceaccount.com
```

The function reads its own features (`boston311_analytics`), so the app sends only request keys. Keys from the development mart that are missing from the production features return 404 and are listed as excluded. To go back to the development model, set `OPS_PREDICTION_URL` and `OPS_PREDICTION_AUDIENCE` to the development function URL.

**Cloud Shell note:** if the terminal is set to a personal project, `GOOGLE_CLOUD_QUOTA_PROJECT` charges token requests to that project. They then fail with "Could not obtain a Google ID token" (IAM Credentials API `SERVICE_DISABLED`). Start the app with `unset GOOGLE_CLOUD_PROJECT GOOGLE_CLOUD_QUOTA_PROJECT` first.

**Gemini note:** "Gemini was unavailable" is often a temporary rate limit (HTTP 429). Wait a minute and retry. Predictions and figures still work.

## Cloud Run commands for an approved deployment

Use a new private development service name and an existing runtime service account with BigQuery job access, read access to the isolated dataset, prediction invoker access, and Vertex access if enabled. Use existing Cloud Build/Artifact Registry setup. Run these commands only after deployment and billing approval. Refuse API enablement prompts and leave IAM unchanged unless separately approved. Cloud Run source deploy uploads and builds the standalone Dockerfile from this directory.

```bash
cd ~/ba882-team5-boston311/streamlit_app
: "${OPS_DEV_RUNTIME_SA:?Set the approved runtime service account email}"
: "${OPS_DEV_RUN_SERVICE:?Set the new private development service name}"
: "${OPS_DATASET:?Set the isolated development dataset}"
: "${OPS_PREDICTION_URL:?Set the existing development prediction URL}"
: "${OPS_LLM_MODEL:?Set the approved Gemini model}"
gcloud run deploy "$OPS_DEV_RUN_SERVICE" \
  --project=ba882-team5-project --region=us-central1 --source=. \
  --service-account="$OPS_DEV_RUNTIME_SA" --no-allow-unauthenticated \
  --port=8080 --session-affinity --max-instances=2 --timeout=900 \
  --set-env-vars="OPS_MODE=live,OPS_PROJECT=ba882-team5-project,OPS_LOCATION=us-central1,OPS_DATASET=$OPS_DATASET,OPS_PREDICTION_URL=$OPS_PREDICTION_URL,OPS_PREDICTION_AUDIENCE=${OPS_PREDICTION_AUDIENCE:-$OPS_PREDICTION_URL},OPS_LLM_MODEL=$OPS_LLM_MODEL"
gcloud run services proxy "$OPS_DEV_RUN_SERVICE" \
  --project=ba882-team5-project --region=us-central1 --port=8080
```

Open the authenticated local proxy at http://localhost:8080. The operator needs existing permission to invoke the app service. Do not place credential files in the build context.

## Validation and limitations

The app flags stale single scores and excludes stale scores from planning. A valid rank is relative to eligible cases scored within the bounded candidate set. It is not a citywide ranking. The score is a model output and no calibration is assumed. Staffing recommendations require crew schedules, capacity, duration and dispatch constraints. No RAG is used.

Unit and mock integration tests cover API payload and status handling, freshness, model rollover, BigQuery parameterization, tool selection and Streamlit page flows. See [AI evaluation examples](AI_EVALUATION.md). Live BigQuery execution, Vertex generation, private prediction invocation and container deployment need validation in the approved environment.

### Implementation verification

- The original 32 tests and five Community Cloud authentication tests passed on Python 3.12.
- The Streamlit health endpoint returned HTTP 200. A Chromium smoke test exercised request scoring, candidate ranking and Q&A in demo mode.
- No approved live credentials were available. BigQuery and prediction contracts used mocks, and the Vertex planner and failure path used mocked responses. Docker was unavailable for a container build.
