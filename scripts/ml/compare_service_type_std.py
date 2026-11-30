"""
Compare service_type vs service_type_std as ML features (Boston 311 overdue model).

Independent experiment on Bill's branch. Reads feature tables from
boston311_bill_dev only (read-only SELECTs), trains locally, and writes
results to files under ~/boston311-ml-results-bill/. It never writes to
BigQuery, never calls the training Cloud Function, and never touches
Janice's MLOps tables or bucket.

Design (agreed Nov 30, 2026):
  Five runs, identical settings except the service type column(s):
    v1            Janice's V1 features (service_type)
    v1_std        V1 with service_type_std instead of service_type
    v1_both       V1 plus service_type_std
    v2_a          Janice's V2-A features (service_type)
    v2_a_std      V2-A with service_type_std instead of service_type
  Settings: gradient boosting (default hyperparameters), positive class
  weight 3.0, threshold 0.45, combined training scope, Janice's split dates.
  Each trained model is scored on two evaluation sets:
    set1_closed_only   Janice's method (closed cases, closed before cutoff)
    set2_all_labeled   same opening dates, all cases with a known label
                       (adds open-but-already-overdue and closed-late cases)

Stages:
  --stage check      Load data and print split counts only. No training.
  --stage validate   Train the selected runs; score both validation sets;
                     save models and results.
  --stage test       Score saved models on both test sets. Use once, for the
                     validation winner and its paired baseline only.

The preprocessing, model and metric code is copied from
functions/ml-train-model/main.py (janice/ml-pipeline_v2 @ 3975b4a) so results
are comparable. One deliberate change: service_type_std is added to the list
of categorical columns (her list would silently drop it).
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from google.cloud import bigquery
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ==================================================
# 1. Configuration
# ==================================================

PROJECT_ID = "ba882-team5-project"
LOCATION = "us-central1"

# Safety: this experiment reads only from Bill's development dataset.
DATASET = "boston311_bill_dev"
ALLOWED_DATASETS = {"boston311_bill_dev"}

# V2 table holds every V1 column (dbt test assert_ml_v2_matches_v1) plus the
# V2 extras, so one table serves all five runs.
FEATURE_TABLE = "service_request_features_v2"

OUTPUT_DIR = Path.home() / "boston311-ml-results-bill" / "service_type_std"

TARGET_COLUMN = "overdue_label"
RANDOM_STATE = 42

# Janice's selected configuration (PR #18; training_run 09459683, v1_w2)
MODEL_TYPE = "gradient_boosting"
GB_HYPERPARAMETERS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_samples_leaf": 1,
    "subsample": 1.0,
}
POSITIVE_CLASS_WEIGHT = 3.0
CLASSIFICATION_THRESHOLD = 0.45

# Janice's V1 feature list (main.py FEATURE_COLUMNS)
V1_FEATURES = [
    "source_system",
    "opened_month",
    "opened_day_of_week",
    "opened_hour",
    "is_weekend",
    "service_type",
    "service_category",
    "neighborhood_group",
    "report_source",
]

V2_A_EXTRA = ["zip_code", "city_council_district", "weekday_hour"]


def replace_type(features):
    return [
        "service_type_std" if c == "service_type" else c
        for c in features
    ]


RUNS = {
    "v1": V1_FEATURES,
    "v1_std": replace_type(V1_FEATURES),
    "v1_both": V1_FEATURES + ["service_type_std"],
    "v2_a": V1_FEATURES + V2_A_EXTRA,
    "v2_a_std": replace_type(V1_FEATURES) + V2_A_EXTRA,
}

# Paired baseline for each standardized run (used to choose test-set runs)
PAIRS = {"v1_std": "v1", "v1_both": "v1", "v2_a_std": "v2_a"}

# Janice's categorical list plus service_type_std (the one deliberate change)
CATEGORICAL_COLUMNS = [
    "source_system",
    "service_type",
    "service_type_std",
    "service_category",
    "neighborhood_group",
    "report_source",
    "zip_code",
    "city_council_district",
    "weekday_hour",
    "department",
]
TEMPORAL_COLUMNS = [
    "opened_month",
    "opened_day_of_week",
    "opened_hour",
    "is_weekend",
]

# Reference numbers from Janice's tracking tables / PR #18 (Set 1 method)
REFERENCE = {
    "train_records": 503652,
    "validation_set1_records": 25549,
    "validation_set1_positives": 3887,
    "test_set1_records": 9891,
    "test_set1_positives": 1440,
    "janice_v1_w2_validation": {"f1": 0.5455, "precision": 0.4896},
    "janice_v1_w2_test": {"f1": 0.3916, "precision": 0.2677},
}


# ==================================================
# 2. Load data (read-only)
# ==================================================

def build_query():
    """One row per case with its split membership.

    Split dates and maturity rules are Janice's split_definition
    (boston311_janice_mlops.dataset, dataset_id v1_combined).
    Set 1 = her closed-only rule. Set 2 = same opening dates, any known label.
    """

    columns = sorted(
        set(c for features in RUNS.values() for c in features)
    )
    column_sql = ",\n            ".join(columns)

    return f"""
        WITH base AS (
            SELECT
                service_request_key,
                {column_sql},
                {TARGET_COLUMN},
                source_system AS _source_system,
                opened_date,
                is_closed,
                closed_at
            FROM `{PROJECT_ID}.{DATASET}.{FEATURE_TABLE}`
            WHERE is_training_eligible = TRUE
        ),

        assigned AS (
            SELECT
                *,

                -- Training: Janice's rule (closed-only, closed before 2026-07-01,
                -- maturity 60 days legacy / 30 days new)
                (
                    is_closed
                    AND opened_date < DATE '2026-06-01'
                    AND closed_at < DATETIME '2026-07-01 00:00:00'
                    AND opened_date <= DATE_SUB(
                        DATE '2026-07-01',
                        INTERVAL IF(_source_system = 'legacy', 60, 30) DAY
                    )
                ) AS is_train,

                -- Validation cohort: new system, opened Jul 1 - Aug 31
                (
                    _source_system = 'new'
                    AND opened_date >= DATE '2026-07-01'
                    AND opened_date < DATE '2026-09-01'
                ) AS in_validation_cohort,

                -- Test cohort: new system, opened Oct 1 - Oct 23
                (
                    _source_system = 'new'
                    AND opened_date BETWEEN DATE '2026-10-01' AND DATE '2026-10-23'
                ) AS in_test_cohort

            FROM base
        )

        SELECT
            * EXCEPT (_source_system, opened_date, is_closed, closed_at),

            in_validation_cohort
                AND is_closed
                AND closed_at < DATETIME '2026-10-01 00:00:00'
                AS validation_set1,
            in_validation_cohort AS validation_set2,

            in_test_cohort
                AND is_closed
                AND closed_at < DATETIME '2026-11-23 00:00:00'
                AS test_set1,
            in_test_cohort AS test_set2

        FROM assigned
        WHERE is_train OR in_validation_cohort OR in_test_cohort
    """


def load_data():

    if DATASET not in ALLOWED_DATASETS:
        raise ValueError("This experiment may only read boston311_bill_dev")

    client = bigquery.Client(project=PROJECT_ID, location=LOCATION)

    print(f"Reading {PROJECT_ID}.{DATASET}.{FEATURE_TABLE} (read-only) ...")
    started = time.perf_counter()

    job = client.query(build_query())

    try:
        # Fast path: BigQuery Storage API (needs pyarrow, db-dtypes,
        # google-cloud-bigquery-storage; e.g. the /tmp/ml-venv environment).
        dataframe = job.to_dataframe(create_bqstorage_client=True)
    except ImportError:
        # Fallback without those packages: slow row-by-row download.
        rows = job.result(page_size=50000)
        dataframe = pd.DataFrame([dict(row.items()) for row in rows])

    print(
        f"Loaded {len(dataframe):,} rows in "
        f"{time.perf_counter() - started:.0f}s (job {job.job_id})"
    )

    dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype(int)

    return dataframe, job.job_id


def split_summary(dataframe):

    summary = {}

    for name in [
        "is_train",
        "validation_set1",
        "validation_set2",
        "test_set1",
        "test_set2",
    ]:
        part = dataframe[dataframe[name]]
        summary[name] = {
            "records": int(len(part)),
            "positives": int(part[TARGET_COLUMN].sum()),
            "overdue_rate": round(float(part[TARGET_COLUMN].mean()), 4),
        }

    return summary


def check_against_reference(summary):

    checks = {
        "train_records": summary["is_train"]["records"],
        "validation_set1_records": summary["validation_set1"]["records"],
        "validation_set1_positives": summary["validation_set1"]["positives"],
        "test_set1_records": summary["test_set1"]["records"],
        "test_set1_positives": summary["test_set1"]["positives"],
    }

    print("\nComparison with Janice's documented split counts:")

    for name, value in checks.items():
        expected = REFERENCE[name]
        status = "MATCH" if value == expected else f"DIFFERS (expected {expected:,})"
        print(f"  {name:28s} {value:>9,}  {status}")


# ==================================================
# 3. Model (copied from Janice's main.py, + service_type_std)
# ==================================================

def build_pipeline(feature_columns):

    categorical = [c for c in CATEGORICAL_COLUMNS if c in feature_columns]
    temporal = [c for c in TEMPORAL_COLUMNS if c in feature_columns]

    unused = set(feature_columns) - set(categorical) - set(temporal)
    if unused:
        raise ValueError(f"Features without a preprocessing step: {unused}")

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="(unknown)")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    temporal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical),
            ("temporal", temporal_pipeline, temporal),
        ],
        sparse_threshold=1.0,
    )

    model = GradientBoostingClassifier(
        random_state=RANDOM_STATE,
        **GB_HYPERPARAMETERS,
    )

    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def train(feature_columns, train_df):

    pipeline = build_pipeline(feature_columns)

    X = train_df[feature_columns].copy()
    y = train_df[TARGET_COLUMN]

    sample_weights = y.map({0: 1.0, 1: POSITIVE_CLASS_WEIGHT}).to_numpy(dtype=float)

    pipeline.fit(X, y, model__sample_weight=sample_weights)

    return pipeline


def evaluate(pipeline, feature_columns, eval_df):

    X = eval_df[feature_columns].copy()
    y = eval_df[TARGET_COLUMN]

    probabilities = pipeline.predict_proba(X)[:, 1]
    predictions = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()

    return {
        "records": int(len(y)),
        "positives": int(y.sum()),
        "overdue_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, predictions)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "flagged_rate": float(predictions.mean()),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


# ==================================================
# 4. Stages
# ==================================================

def run_metadata():

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], text=True).strip()
        except Exception:
            return None

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "feature_table": f"{PROJECT_ID}.{DATASET}.{FEATURE_TABLE}",
        "model_type": MODEL_TYPE,
        "hyperparameters": GB_HYPERPARAMETERS,
        "positive_class_weight": POSITIVE_CLASS_WEIGHT,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "runs": RUNS,
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {path}")


def stage_check(dataframe, job_id):

    summary = split_summary(dataframe)
    print(json.dumps(summary, indent=2))
    check_against_reference(summary)
    print("\nCheck only: no models were trained.")


def stage_validate(dataframe, job_id, run_names):

    summary = split_summary(dataframe)
    check_against_reference(summary)

    train_df = dataframe[dataframe["is_train"]]
    results = {}

    for name in run_names:

        features = RUNS[name]
        print(f"\n=== {name}: training on {len(train_df):,} rows, {len(features)} features")
        started = time.perf_counter()

        pipeline = train(features, train_df)
        seconds = time.perf_counter() - started

        model_path = OUTPUT_DIR / "models" / f"{name}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_path)

        results[name] = {
            "features": features,
            "training_seconds": round(seconds, 1),
            "model_path": str(model_path),
            "validation_set1_closed_only": evaluate(
                pipeline, features, dataframe[dataframe["validation_set1"]]
            ),
            "validation_set2_all_labeled": evaluate(
                pipeline, features, dataframe[dataframe["validation_set2"]]
            ),
        }

        for set_name in ["validation_set1_closed_only", "validation_set2_all_labeled"]:
            m = results[name][set_name]
            print(
                f"  {set_name:28s} AP {m['average_precision']:.4f}  "
                f"AUC {m['roc_auc']:.4f}  P {m['precision']:.4f}  "
                f"R {m['recall']:.4f}  F1 {m['f1']:.4f}  flagged {m['flagged_rate']:.3f}"
            )

    write_json(
        OUTPUT_DIR / "validation_results.json",
        {
            "metadata": run_metadata(),
            "bigquery_job_id": job_id,
            "split_summary": summary,
            "reference": REFERENCE,
            "results": results,
        },
    )


def stage_test(dataframe, job_id, run_names):

    result_path = OUTPUT_DIR / "test_results.json"

    # One look only: refuse to overwrite an existing test evaluation.
    if result_path.exists():
        raise SystemExit(
            f"{result_path} already exists. The test set is evaluated once."
        )

    if not (OUTPUT_DIR / "validation_results.json").exists():
        raise SystemExit("Run --stage validate first.")

    summary = split_summary(dataframe)
    results = {}

    for name in run_names:

        model_path = OUTPUT_DIR / "models" / f"{name}.joblib"
        if not model_path.exists():
            raise SystemExit(f"No saved model for {name}; validate it first.")

        pipeline = joblib.load(model_path)
        features = RUNS[name]

        results[name] = {
            "test_set1_closed_only": evaluate(
                pipeline, features, dataframe[dataframe["test_set1"]]
            ),
            "test_set2_all_labeled": evaluate(
                pipeline, features, dataframe[dataframe["test_set2"]]
            ),
        }
        print(f"{name}: {json.dumps(results[name], indent=2)}")

    write_json(
        result_path,
        {
            "metadata": run_metadata(),
            "bigquery_job_id": job_id,
            "split_summary": summary,
            "reference": REFERENCE,
            "results": results,
        },
    )


def main():

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stage", choices=["check", "validate", "test"], required=True)
    parser.add_argument(
        "--runs",
        default=",".join(RUNS),
        help="Comma-separated run names (default: all five)",
    )
    args = parser.parse_args()

    run_names = [r.strip() for r in args.runs.split(",") if r.strip()]
    unknown = set(run_names) - set(RUNS)
    if unknown:
        raise SystemExit(f"Unknown runs: {sorted(unknown)}")

    if args.stage == "test" and len(run_names) > 2:
        raise SystemExit(
            "Test stage is for the validation winner and its paired baseline only "
            "(e.g. --runs v1,v1_std)."
        )

    dataframe, job_id = load_data()

    if args.stage == "check":
        stage_check(dataframe, job_id)
    elif args.stage == "validate":
        stage_validate(dataframe, job_id, run_names)
    else:
        stage_test(dataframe, job_id, run_names)


if __name__ == "__main__":
    sys.exit(main())
