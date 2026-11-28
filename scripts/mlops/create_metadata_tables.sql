-- Boston 311 MLOps metadata infrastructure.
-- PROJECT_ID and MLOPS_DATASET are replaced at execution time.

-- ==================================================
-- 1. Dataset Metadata
-- ==================================================

CREATE TABLE IF NOT EXISTS
    `__PROJECT_ID__.__MLOPS_DATASET__.dataset`
(
    dataset_id STRING NOT NULL,

    dataset_name STRING NOT NULL,

    feature_table STRING NOT NULL,

    feature_set STRING NOT NULL,

    feature_columns ARRAY<STRING>,

    target_column STRING,

    training_scope STRING,

    split_definition JSON,

    training_records INT64,

    validation_records INT64,

    test_records INT64,

    training_overdue_rate FLOAT64,

    validation_overdue_rate FLOAT64,

    test_overdue_rate FLOAT64,

    dataset_fingerprint STRING,

    test_dataset_fingerprint STRING,

    created_at TIMESTAMP NOT NULL,

    notes STRING,

    PRIMARY KEY (dataset_id) NOT ENFORCED
);


-- ==================================================
-- 2. Training Run Metadata
-- ==================================================

CREATE TABLE IF NOT EXISTS
    `__PROJECT_ID__.__MLOPS_DATASET__.training_run`
(
    run_id STRING NOT NULL,

    dataset_id STRING NOT NULL,

    experiment_id STRING,

    model_type STRING NOT NULL,

    hyperparameters JSON,

    positive_class_weight FLOAT64,

    classification_threshold FLOAT64,

    validation_metrics JSON,

    test_metrics JSON,

    diagnostic_summary JSON,

    artifact_uri STRING,

    training_status STRING NOT NULL,

    selection_status STRING,

    started_at TIMESTAMP,

    completed_at TIMESTAMP,

    registered_at TIMESTAMP NOT NULL,

    error_message STRING,

    notes STRING,

    PRIMARY KEY (run_id) NOT ENFORCED,

    FOREIGN KEY (dataset_id)
        REFERENCES
        `__PROJECT_ID__.__MLOPS_DATASET__.dataset`
        (dataset_id)
        NOT ENFORCED
)
PARTITION BY DATE(registered_at)
CLUSTER BY model_type, training_status;


-- ==================================================
-- 3. Model Registry
-- ==================================================

CREATE TABLE IF NOT EXISTS
    `__PROJECT_ID__.__MLOPS_DATASET__.model`
(
    model_id STRING NOT NULL,

    model_name STRING NOT NULL,

    model_version STRING NOT NULL,

    run_id STRING NOT NULL,

    model_type STRING NOT NULL,

    feature_set STRING NOT NULL,

    feature_columns ARRAY<STRING>,

    artifact_uri STRING NOT NULL,

    classification_threshold FLOAT64 NOT NULL,

    model_status STRING NOT NULL,

    deployment_environment STRING,

    promotion_eligible BOOL,

    promotion_reason STRING,

    traffic_weight FLOAT64,

    registered_at TIMESTAMP NOT NULL,

    deployed_at TIMESTAMP,

    archived_at TIMESTAMP,

    notes STRING,

    PRIMARY KEY (model_id) NOT ENFORCED,

    FOREIGN KEY (run_id)
        REFERENCES
        `__PROJECT_ID__.__MLOPS_DATASET__.training_run`
        (run_id)
        NOT ENFORCED
)
CLUSTER BY model_name, model_status;
