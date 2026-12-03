"""
Boston 311 ML Training Function.

Trains overdue risk classification models using BigQuery
feature datasets and temporal evaluation splits.
"""

import logging
import os
import re
import tempfile
import time
from uuid import uuid4

import functions_framework
import joblib
from catboost import CatBoostClassifier
from catboost_preprocessing import CatBoostPreprocessor
from metadata import SPLIT_DEFINITION
from training_window import (
    get_split_definition,
    RECENT_TRAINING_START,
    WINDOW_FIELDS,
    validate_training_window,
)

from google.cloud import bigquery, bigquery_storage, storage

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ==================================================
# 1. Model configuration
# ==================================================

FEATURE_COLUMNS = [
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

FEATURE_SETS = {
    "v1": FEATURE_COLUMNS.copy(),

    "v2_a": FEATURE_COLUMNS + [
        "zip_code",
        "city_council_district",
        "weekday_hour",
    ],

    "v2_b": FEATURE_COLUMNS + [
        "zip_code",
        "city_council_district",
        "weekday_hour",
        "department",
    ],

    "v2_c": FEATURE_COLUMNS + [
        "zip_code",
        "city_council_district",
        "weekday_hour",
        "department",
        "sla_hours",
    ],
}

FEATURE_TABLES = {
    "v1": "service_request_features",
    "v2_a": "service_request_features_v2",
    "v2_b": "service_request_features_v2",
    "v2_c": "service_request_features_v2",
}

TARGET_COLUMN = "overdue_label"
RANDOM_STATE = 42

GB_DEFAULT_HYPERPARAMETERS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_samples_leaf": 1,
    "subsample": 1.0,
}

CATBOOST_DEFAULT_HYPERPARAMETERS = {
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.05,
}

SUPPORTED_MODELS = {
    "catboost",
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
}

SUPPORTED_SCOPES = {
    "combined",
    "new_only",
}


# ==================================================
# 2. Validate configuration
# ==================================================

def validate_hyperparameters(model_type, parameters):

    if not isinstance(parameters, dict):
        raise ValueError("hyperparameters must be an object")

    if model_type == "catboost":

        unknown = (
            set(parameters) - set(CATBOOST_DEFAULT_HYPERPARAMETERS)
        )

        if unknown:
            raise ValueError(
                f"Unsupported hyperparameters: {sorted(unknown)}"
            )

        validated = {
            **CATBOOST_DEFAULT_HYPERPARAMETERS,
            **parameters,
        }

        for name, lower, upper in [
            ("iterations", 50, 1000),
            ("depth", 2, 10),
        ]:
            value = validated[name]

            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(
                    f"Invalid hyperparameter: {name}"
                )

        rate = validated["learning_rate"]

        if (
            type(rate) not in (int, float)
            or not 0.01 <= rate <= 0.3
        ):
            raise ValueError(
                "Invalid hyperparameter: learning_rate"
            )

        validated["learning_rate"] = float(rate)

        return validated

    if model_type != "gradient_boosting":

        if parameters:
            raise ValueError(
                "Custom hyperparameters are currently supported "
                "only for gradient_boosting"
            )

        return {}

    unknown = (
        set(parameters) - set(GB_DEFAULT_HYPERPARAMETERS)
    )

    if unknown:
        raise ValueError(
            f"Unsupported hyperparameters: {sorted(unknown)}"
        )

    validated = {
        **GB_DEFAULT_HYPERPARAMETERS,
        **parameters,
    }

    integer_ranges = {
        "n_estimators": (50, 300),
        "max_depth": (2, 5),
        "min_samples_leaf": (1, 100),
    }

    for name, (lower, upper) in integer_ranges.items():

        value = validated[name]

        if (
            type(value) is not int
            or not lower <= value <= upper
        ):
            raise ValueError(
                f"Invalid hyperparameter: {name}"
            )

    float_ranges = {
        "learning_rate": (0.01, 0.2),
        "subsample": (0.5, 1.0),
    }

    for name, (lower, upper) in float_ranges.items():

        value = validated[name]

        if (
            type(value) not in (int, float)
            or not lower <= value <= upper
        ):
            raise ValueError(
                f"Invalid hyperparameter: {name}"
            )

        validated[name] = float(value)

    return validated


def validate_config(config):

    required_fields = [
        "project_id",
        "feature_dataset",
        "model_bucket",
        "model_type",
        "training_scope",
    ]

    for field in required_fields:
        if not isinstance(config.get(field), str) or not config[field]:
            raise ValueError(f"Missing or invalid field: {field}")

    config.setdefault("feature_set", "v1")

    feature_set = config["feature_set"]

    if (
        not isinstance(feature_set, str)
        or feature_set not in FEATURE_SETS
    ):
        raise ValueError("Unsupported feature_set")

    config.setdefault(
        "feature_table",
        FEATURE_TABLES[feature_set],
    )

    config.setdefault("location", "us-central1")
    config.setdefault("run_id", str(uuid4()))

    for field in [
        "feature_dataset",
        "feature_table",
        "project_id",
        "run_id",
    ]:
        if not isinstance(config[field], str):
            raise ValueError(f"Invalid field: {field}")

        if not re.fullmatch(r"[A-Za-z0-9_-]+", config[field]):
            raise ValueError(f"Invalid identifier: {field}")

    if config["model_type"] not in SUPPORTED_MODELS:
        raise ValueError("Unsupported model_type")

    if config["training_scope"] not in SUPPORTED_SCOPES:
        raise ValueError("Unsupported training_scope")

    # Restrict access to resources configured for this function.
    allowed_resources = {
        "project_id": "ML_ALLOWED_PROJECT",
        "feature_dataset": "ML_ALLOWED_DATASET",
        "model_bucket": "ML_ALLOWED_BUCKET",
    }

    for field, env_name in allowed_resources.items():
        allowed_value = os.environ.get(env_name)

        if not allowed_value or config[field] != allowed_value:
            raise ValueError(f"Resource not allowed: {field}")

    if config["feature_table"] != FEATURE_TABLES[feature_set]:
        raise ValueError(
            "Feature table does not match feature_set"
        )

    if config["model_type"] == "catboost" and feature_set != "v1":
        raise ValueError(
            "CatBoost currently supports only feature set v1"
        )

    config["feature_columns"] = FEATURE_SETS[feature_set].copy()

    config["hyperparameters"] = validate_hyperparameters(
        config["model_type"],
        config.get("hyperparameters", {}),
    )

    positive_class_weight = config.get(
        "positive_class_weight",
        3.0 if config["model_type"] == "catboost" else 1.0
    )

    if (
        type(positive_class_weight) not in (int, float)
        or not 1.0 <= positive_class_weight <= 10.0
    ):
        raise ValueError(
            "positive_class_weight must be between 1.0 and 10.0"
        )

    if (
        config["model_type"] not in {"gradient_boosting", "catboost"}
        and positive_class_weight != 1.0
    ):
        raise ValueError(
            "Custom class weighting is currently supported "
            "only for gradient_boosting and catboost"
        )

    config["positive_class_weight"] = float(
        positive_class_weight
    )

    threshold = config.get(
        "classification_threshold",
        0.45 if config["model_type"] == "catboost" else 0.5
    )

    if (
        type(threshold) not in (int, float)
        or not 0.0 < threshold < 1.0
    ):
        raise ValueError(
            "classification_threshold must be between 0 and 1"
        )

    config["classification_threshold"] = float(threshold)

    return validate_training_window(config)


# ==================================================
# 3. Read BigQuery training dataset
# ==================================================

def load_dataset(config):

    config = validate_training_window(dict(config))

    monthly = (
        config["training_strategy"] == "monthly_expanding"
    )

    recent_condition = ""

    validation_start_sql = "DATE '2026-07-01'"
    validation_end_sql = "DATE '2026-09-01'"
    validation_cutoff_sql = "DATETIME '2026-10-01 00:00:00'"

    if monthly:

        recent_condition = '''
                    WHEN source_system = 'new'
                        AND opened_date >= @recent_training_start
                        AND opened_date < @recent_training_end
                        AND closed_at < DATETIME(@training_cutoff)
                        THEN 'train'
        '''

        validation_start_sql = "@validation_start"
        validation_end_sql = "@validation_end"
        validation_cutoff_sql = "DATETIME(@validation_label_cutoff)"


    client = bigquery.Client(
        project=config["project_id"],
        location=config["location"],
    )

    table_id = (
        f'{config["project_id"]}.'
        f'{config["feature_dataset"]}.'
        f'{config["feature_table"]}'
    )

    feature_sql = ", ".join(config["feature_columns"])

    query = f"""
        WITH eligible_cases AS (

            SELECT *
            FROM `{table_id}`
            WHERE is_training_eligible = TRUE
              AND is_closed = TRUE

        ),

        assigned_splits AS (

            SELECT
                *,
                CASE

                    WHEN opened_date < DATE '2026-06-01'
                        AND closed_at <
                            DATETIME '2026-07-01 00:00:00'
                        AND opened_date <= DATE_SUB(
                            DATE '2026-07-01',
                            INTERVAL
                                CASE
                                    WHEN source_system = 'legacy'
                                        THEN 60
                                    ELSE 30
                                END DAY
                        )
                        THEN 'train'

                    {recent_condition}

                    WHEN source_system = 'new'
                        AND opened_date >= {validation_start_sql}
                        AND opened_date < {validation_end_sql}
                        AND closed_at < {validation_cutoff_sql}
                        THEN 'validation'

                    ELSE 'excluded'

                END AS dataset_split

            FROM eligible_cases

        )

        SELECT
            service_request_key,
            {feature_sql},
            overdue_label,
            dataset_split

        FROM assigned_splits

        WHERE dataset_split IN ('train', 'validation')

          AND (
              dataset_split = 'validation'
              OR @training_scope = 'combined'
              OR source_system = 'new'
          )
    """

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter(
                "training_scope",
                "STRING",
                config["training_scope"],
            )
        ]
    )

    if monthly:

        from datetime import date

        job_config.query_parameters = [
            *job_config.query_parameters,
            bigquery.ScalarQueryParameter(
                "recent_training_start",
                "DATE",
                date.fromisoformat(RECENT_TRAINING_START),
            ),
            *[
                bigquery.ScalarQueryParameter(
                    field,
                    "DATE",
                    date.fromisoformat(config[field]),
                )
                for field in WINDOW_FIELDS
            ],
        ]

    query_start = time.perf_counter()

    logging.info("Starting BigQuery query")

    job = client.query(
        query,
        job_config=job_config,
    )

    logging.info("BigQuery job ID: %s", job.job_id)

    rows = job.result()

    logging.info(
        "BigQuery query completed in %.2f seconds; rows=%s",
        time.perf_counter() - query_start,
        rows.total_rows,
    )

    download_start = time.perf_counter()

    logging.info("Downloading via BigQuery Storage API")

    with bigquery_storage.BigQueryReadClient() as storage_client:

        dataframe = rows.to_dataframe(
            bqstorage_client=storage_client
        )

    logging.info(
        "Downloaded %s rows in %.2f seconds",
        len(dataframe),
        time.perf_counter() - download_start,
    )

    logging.info(
        "Loaded %s records from %s",
        len(dataframe),
        table_id,
    )

    return dataframe


# ==================================================
# 4. Prepare training and validation splits
# ==================================================

def prepare_splits(dataframe, feature_columns):

    train = dataframe[
        dataframe["dataset_split"] == "train"
    ]

    validation = dataframe[
        dataframe["dataset_split"] == "validation"
    ]

    if train.empty or validation.empty:
        raise ValueError(
            "Training or validation dataset is empty"
        )

    X_train = train[feature_columns].copy()
    X_validation = validation[feature_columns].copy()

    y_train = train[TARGET_COLUMN].astype(int)
    y_validation = validation[TARGET_COLUMN].astype(int)

    if set(y_train.unique()) != {0, 1}:
        raise ValueError(
            "Training dataset must contain both classes"
        )

    if set(y_validation.unique()) != {0, 1}:
        raise ValueError(
            "Validation dataset must contain both classes"
        )

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
    )


# ==================================================
# 5. Build ML pipeline
# ==================================================

def build_pipeline(
    model_type,
    feature_columns,
    hyperparameters=None,
    positive_class_weight=None,
):

    hyperparameters = validate_hyperparameters(
        model_type,
        {} if hyperparameters is None else hyperparameters,
    )

    if model_type == "catboost":

        if list(feature_columns) != FEATURE_SETS["v1"]:
            raise ValueError(
                "CatBoost requires the V1 feature contract"
            )

        weight = (
            3.0 if positive_class_weight is None
            else positive_class_weight
        )

        preprocessor = CatBoostPreprocessor()

        model = CatBoostClassifier(
            **hyperparameters,
            loss_function="Logloss",
            class_weights=[1.0, weight],
            cat_features=list(feature_columns),
            random_seed=RANDOM_STATE,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )

        return Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])

    categorical_columns = [
        "source_system",
        "service_type",
        "service_category",
        "neighborhood_group",
        "report_source",
        "zip_code",
        "city_council_district",
        "weekday_hour",
        "department",
    ]

    categorical_columns = [
        column for column in categorical_columns
        if column in feature_columns
    ]

    numerical_columns = [
        column for column in ["sla_hours"]
        if column in feature_columns
    ]

    temporal_columns = [
        "opened_month",
        "opened_day_of_week",
        "opened_hour",
        "is_weekend",
    ]

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="(unknown)",
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
    ])

    temporal_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
    ])

    transformers = [
        (
            "categorical",
            categorical_pipeline,
            categorical_columns,
        ),
        (
            "temporal",
            temporal_pipeline,
            temporal_columns,
        ),
    ]

    if numerical_columns:

        numerical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ])

        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_columns,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        sparse_threshold=1.0,
    )

    if model_type == "logistic_regression":

        model = LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )

    elif model_type == "random_forest":

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
            n_jobs=2,
        )

    elif model_type == "gradient_boosting":

        model = GradientBoostingClassifier(
            random_state=RANDOM_STATE,
            **hyperparameters,
        )

    else:
        raise ValueError("Unsupported model type")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


# ==================================================
# 6. Train model
# ==================================================

def train_model(
    pipeline,
    X_train,
    y_train,
    positive_class_weight=1.0,
):

    if isinstance(
        pipeline.named_steps["model"],
        CatBoostClassifier,
    ):

        model = pipeline.named_steps["model"]

        model.set_params(
            class_weights=[1.0, positive_class_weight]
        )

        pipeline.fit(X_train, y_train)

    elif positive_class_weight == 1.0:

        pipeline.fit(X_train, y_train)

    else:

        sample_weights = (
            y_train.map({
                0: 1.0,
                1: positive_class_weight,
            }).to_numpy(dtype=float)
        )

        logging.info(
            "Applying sample weights: negative=1.0 positive=%s",
            positive_class_weight,
        )

        pipeline.fit(
            X_train,
            y_train,
            model__sample_weight=sample_weights,
        )

    return pipeline


# ==================================================
# 7. Evaluate model
# ==================================================

def evaluate_model(
    pipeline,
    X_validation,
    y_validation,
    classification_threshold=0.5,
    service_request_keys=None,
):

    probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    predictions = (
        probabilities >= classification_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(y_validation, predictions)
        ),
        "roc_auc": float(
            roc_auc_score(y_validation, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y_validation,
                probabilities,
            )
        ),
        "precision": float(
            precision_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_validation,
                predictions,
                zero_division=0,
            )
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }

    if service_request_keys is not None:

        from topk_metrics import evaluate_topk

        metrics.update(
            evaluate_topk(
                y_validation,
                probabilities,
                service_request_keys,
            )
        )

    return metrics



# ==================================================
# 8. Save complete pipeline to GCS
# ==================================================

def save_model(pipeline, config):

    client = storage.Client(
        project=config["project_id"]
    )

    bucket = client.bucket(config["model_bucket"])

    feature_path = (
        ""
        if config["feature_set"] == "v1"
        else f'feature_set={config["feature_set"]}/'
    )

    blob_path = (
        "models/"
        f'model_type={config["model_type"]}/'
        f'training_scope={config["training_scope"]}/'
        f'{feature_path}'
        f'run_id={config["run_id"]}/'
        "model.joblib"
    )

    blob = bucket.blob(blob_path)

    with tempfile.TemporaryDirectory() as temp_dir:

        model_path = os.path.join(
            temp_dir,
            "model.joblib",
        )

        joblib.dump(pipeline, model_path)

        blob.upload_from_filename(
            model_path,
            if_generation_match=0,
        )

    return (
        f'gs://{config["model_bucket"]}/'
        f'{blob_path}'
    )


# ==================================================
# 9. HTTP Cloud Function entry point
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

logging.getLogger().setLevel(logging.INFO)



from datetime import datetime, timezone

from metadata import (
    MetadataRegistry,
    build_dataset_record,
)


def normalize_json(value):

    import json

    if isinstance(value, str):
        return json.loads(value)

    return value


def validate_existing_run(run, dataset, config):

    if dataset is None:
        raise RuntimeError(
            "Existing run has no dataset metadata"
        )

    expected_table = (
        f'{config["project_id"]}.'
        f'{config["feature_dataset"]}.'
        f'{config["feature_table"]}'
    )

    checks = [
        run["model_type"] == config["model_type"],
        run["positive_class_weight"]
            == config["positive_class_weight"],
        run["classification_threshold"]
            == config["classification_threshold"],
        normalize_json(run["hyperparameters"])
            == config["hyperparameters"],
        run["experiment_id"] == config.get("experiment_id"),
        dataset["feature_table"] == expected_table,
        dataset["feature_set"] == config["feature_set"],
        dataset["training_scope"] == config["training_scope"],
        list(dataset["feature_columns"])
            == config["feature_columns"],
    ]

    expected_split = get_split_definition(
        config, SPLIT_DEFINITION
    )

    actual_split = normalize_json(
        dataset["split_definition"]
    )

    checks.append(actual_split == expected_split)

    if not all(checks):
        raise ValueError(
            "Run ID already exists with different configuration"
        )


def build_training_response(run, dataset, config, reused=False):

    return {
        "status": "success",
        "run_id": run["run_id"],
        "dataset_id": dataset["dataset_id"],
        "dataset_fingerprint": dataset["dataset_fingerprint"],
        "model_type": run["model_type"],
        "training_scope": dataset["training_scope"],
        "training_strategy": normalize_json(
            dataset["split_definition"]
        ).get("training_strategy", "fixed"),
        "split_definition": normalize_json(
            dataset["split_definition"]
        ),
        "training_records": dataset["training_records"],
        "validation_records": dataset["validation_records"],
        "training_overdue_rate": dataset["training_overdue_rate"],
        "validation_overdue_rate": dataset["validation_overdue_rate"],
        "feature_set": dataset["feature_set"],
        "feature_table": config["feature_table"],
        "feature_count": len(dataset["feature_columns"]),
        "feature_columns": list(dataset["feature_columns"]),
        "hyperparameters": normalize_json(run["hyperparameters"]),
        "positive_class_weight": run["positive_class_weight"],
        "classification_threshold": run["classification_threshold"],
        "metrics": normalize_json(run["validation_metrics"]),
        "artifact_uri": run["artifact_uri"],
        "metadata_registered": True,
        "reused_existing_run": reused,
    }


@functions_framework.http
def main(request):

    if request.method != "POST":
        return {"error": "POST required"}, 405

    try:

        config = request.get_json(silent=True)

        if not isinstance(config, dict):
            return {"error": "Invalid JSON body"}, 400

        config = validate_config(config)

        experiment_id = config.get("experiment_id")

        if experiment_id is not None and (
            not isinstance(experiment_id, str)
            or len(experiment_id) > 200
        ):
            raise ValueError("Invalid experiment_id")

    except ValueError as exc:

        return {"error": str(exc)}, 400

    registry = None
    registration_completed = False
    artifact_uri = None
    upload_started = False

    started_at = datetime.now(timezone.utc)
    total_start = time.perf_counter()

    try:

        registry = MetadataRegistry()

        existing_run = registry.get_training_run(
            config["run_id"]
        )

        if existing_run is not None:

            existing_dataset = registry.get_dataset(
                existing_run["dataset_id"]
            )

            try:

                validate_existing_run(
                    existing_run,
                    existing_dataset,
                    config,
                )

            except ValueError as exc:

                return {
                    "error": str(exc),
                    "run_id": config["run_id"],
                }, 409

            status = existing_run["training_status"]

            if status == "success":

                logging.info(
                    "Reusing successful run: %s",
                    config["run_id"],
                )

                return build_training_response(
                    existing_run,
                    existing_dataset,
                    config,
                    reused=True,
                ), 200

            return {
                "status": status,
                "run_id": config["run_id"],
                "error": (
                    "Run ID already exists. "
                    "Running attempts require reconciliation; "
                    "failed attempts require a new run ID."
                ),
            }, 409

        logging.info(
            "Starting training: run_id=%s model=%s scope=%s",
            config["run_id"],
            config["model_type"],
            config["training_scope"],
        )

        dataframe = load_dataset(config)

        # Stable training order for improved reproducibility.
        dataframe = dataframe.sort_values(
            "service_request_key",
            kind="stable",
        ).reset_index(drop=True)

        (
            X_train,
            X_validation,
            y_train,
            y_validation,
        ) = prepare_splits(
            dataframe,
            config["feature_columns"],
        )

        dataset_record = build_dataset_record(
            dataframe,
            config,
        )

        logging.info(
            "Dataset ID: %s",
            dataset_record["dataset_id"],
        )

        registry.register_training_start(
            dataset_record,
            config,
            started_at,
        )

        registration_completed = True

        logging.info(
            "Training run registered with running status"
        )

        pipeline = build_pipeline(
            config["model_type"],
            config["feature_columns"],
            config["hyperparameters"],
            positive_class_weight=config["positive_class_weight"],
        )

        stage_start = time.perf_counter()

        pipeline = train_model(
            pipeline,
            X_train,
            y_train,
            config["positive_class_weight"],
        )

        logging.info(
            "Training completed in %.2f seconds",
            time.perf_counter() - stage_start,
        )

        validation_keys = dataframe.loc[
            X_validation.index,
            "service_request_key",
        ]

        if not X_validation.index.equals(
            y_validation.index
        ):
            raise ValueError(
                "Validation feature and label index mismatch"
            )

        if not X_validation.index.equals(
            validation_keys.index
        ):
            raise ValueError(
                "Validation case key index mismatch"
            )

        metrics = evaluate_model(
            pipeline,
            X_validation,
            y_validation,
            config["classification_threshold"],
            service_request_keys=validation_keys,
        )

        upload_started = True

        artifact_uri = save_model(
            pipeline,
            config,
        )

        logging.info(
            "Model artifact saved: %s",
            artifact_uri,
        )

        registry.register_training_success(
            config["run_id"],
            metrics,
            artifact_uri,
        )

        completed_run = registry.get_training_run(
            config["run_id"]
        )

        if (
            completed_run is None
            or completed_run["training_status"] != "success"
        ):
            raise RuntimeError(
                "Successful metadata registration not verified"
            )

        logging.info(
            "Training and registration completed in %.2f seconds",
            time.perf_counter() - total_start,
        )

        return build_training_response(
            completed_run,
            dataset_record,
            config,
        ), 200

    except Exception as exc:

        logging.exception(
            "Training pipeline failed: run_id=%s",
            config["run_id"],
        )

        if registration_completed and not upload_started:

            try:

                registry.register_training_failure(
                    config["run_id"],
                    f"{type(exc).__name__}: training pipeline failed",
                )

            except Exception:

                logging.exception(
                    "Failed to update training failure metadata"
                )

        elif registration_completed and upload_started:

            logging.error(
                "Artifact upload or metadata finalization "
                "requires reconciliation: run_id=%s artifact=%s",
                config["run_id"],
                artifact_uri,
            )

        return {
            "status": "failed",
            "run_id": config["run_id"],
            "error": "Training pipeline failed",
            "artifact_uri": artifact_uri,
            "reconciliation_required": upload_started,
        }, 500
