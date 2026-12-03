# BA882 Team 5 — Boston 311

Boston 311 data pipeline, analytics, and overdue service request ML workflow.

## dbt (existing analytics workflow)

Connection settings are in `dbt/profiles.yml` (no secrets; authenticate with your Google account).

```bash
export DBT_DEV_DATASET=boston311_<yourname>_dev
cd dbt
dbt build --profiles-dir .
```

For the shared dashboard target, use `dbt build --target prod --profiles-dir .` from an up-to-date `main` checkout.

## Boston 311 MLOps architecture

The ML workflow uses the professor's five metadata tables in the configured BigQuery MLOps dataset:

| Table | Purpose |
| --- | --- |
| `model` | Business model definition and compatibility records for existing candidates |
| `dataset` | Versioned feature snapshot, temporal split metadata, row counts, and SHA-256 fingerprint |
| `training_run` | One training attempt, configuration, validation/test metrics, artifact, and evaluation gate fields |
| `model_version` | Candidate, production, and archived model versions |
| `deployment` | Active endpoint and traffic assignment history |

`boston311_mlops_schema_setup` creates missing objects and applies additive column migrations. It uses `CREATE TABLE IF NOT EXISTS` and `ALTER TABLE ADD COLUMN IF NOT EXISTS`; it does not drop, truncate, or replace metadata tables or historical rows. Run this DAG once before the training DAG, then again after future schema upgrades.

### Training and selection

`boston311_ml_training` registers the model, generates the existing three preserved training configurations, and maps authenticated training-function calls in parallel. The function retains its OIDC authentication, stable run IDs, retry behavior, dataset fingerprinting, feature processing, frozen model parameters, and temporal train/validation split. Airflow registers the shared fingerprinted dataset once, maps `register_run` idempotently over the run responses, selects a winner using validation F1 followed by average precision and ROC-AUC, and records a candidate `model_version`.

The branch blocks production promotion unless all three conditions hold:

1. A successful independent held-out test evaluation is recorded on the selected `training_run`, with a named evaluator other than the training service.
2. `promotion_approved` is explicitly set to `TRUE` by the independent approval process.
3. The test F1, ROC-AUC, and average precision meet all configured thresholds.

Set these Airflow environment variables only after the evaluation policy has been agreed and approved:

```text
MLOPS_PROMOTION_MIN_TEST_F1
MLOPS_PROMOTION_MIN_TEST_ROC_AUC
MLOPS_PROMOTION_MIN_TEST_AP
```

Unset thresholds fail closed. The training function does not populate held-out test results, evaluator identity, or approval. Until an independent evaluation and approval workflow supplies these fields, runs remain candidates and no deployment DAG is triggered.

### Deployment

After a gated promotion, the training DAG triggers `boston311_ml_deployment` with the promoted `model_version_id`. The deployment DAG verifies the version remains in production, checks that the artifact is under `ML_ARTIFACT_BUCKET`, archives the previous active traffic record, and writes an idempotent active deployment record. It requires `MLOPS_PREDICTION_ENDPOINT_URL`. It records the endpoint; it does not deploy or update the Cloud Function itself.

### Airflow environment

Configure the existing training variables plus the MLOps values in Airflow:

```text
ML_PROJECT_ID=ba882-team5-project
ML_FEATURE_DATASET=<approved feature dataset>
ML_ARTIFACT_BUCKET=<approved model bucket>
ML_TRAIN_FUNCTION_URL=<authenticated Cloud Function URL>
MLOPS_PROJECT_ID=ba882-team5-project
MLOPS_DATASET=boston311_janice_mlops
MLOPS_LOCATION=us-central1
MLOPS_PREDICTION_ENDPOINT_URL=<prediction endpoint URL>
```

The training task continues to use Google OIDC ID-token authentication. Configure the Airflow identity with BigQuery dataset create/table/metadata write permissions, BigQuery job permissions, and read access to the model artifact bucket. The training function identity needs its existing feature-table, metadata-table, and artifact-bucket access.

### Tests

Run the local, dependency-light architecture and promotion-gate checks with:

```bash
python -m unittest discover -s tests -v
```

The scripts under `scripts/mlops/` include additional live BigQuery checks; run those only in the isolated development project after credentials and environment variables are configured.
