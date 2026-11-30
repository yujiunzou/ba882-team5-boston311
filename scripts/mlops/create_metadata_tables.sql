-- Five-table Boston 311 MLOps schema. This is additive and rerunnable.
-- Existing tables and historical rows are never dropped or replaced.
-- Replace __PROJECT_ID__ and __MLOPS_DATASET__ before execution.

CREATE TABLE IF NOT EXISTS `__PROJECT_ID__.__MLOPS_DATASET__.model` (
  model_id STRING, name STRING, business_problem STRING, ticket_number STRING,
  owner STRING, created_at TIMESTAMP,
  model_name STRING, model_version STRING, run_id STRING, model_type STRING,
  feature_set STRING, feature_columns ARRAY<STRING>, artifact_uri STRING,
  classification_threshold FLOAT64, model_status STRING,
  deployment_environment STRING, promotion_eligible BOOL,
  promotion_reason STRING, traffic_weight FLOAT64, registered_at TIMESTAMP,
  deployed_at TIMESTAMP, archived_at TIMESTAMP, notes STRING
);

CREATE TABLE IF NOT EXISTS `__PROJECT_ID__.__MLOPS_DATASET__.dataset` (
  dataset_id STRING, model_id STRING, dataset_name STRING, data_version STRING,
  gcs_path STRING, feature_table STRING, feature_set STRING,
  feature_columns ARRAY<STRING>, target_column STRING, training_scope STRING,
  split_definition JSON, row_count INT64, feature_count INT64,
  training_records INT64, validation_records INT64, test_records INT64,
  training_overdue_rate FLOAT64, validation_overdue_rate FLOAT64,
  test_overdue_rate FLOAT64, dataset_fingerprint STRING,
  test_dataset_fingerprint STRING, created_at TIMESTAMP, notes STRING
);

CREATE TABLE IF NOT EXISTS `__PROJECT_ID__.__MLOPS_DATASET__.training_run` (
  run_id STRING, model_id STRING, dataset_id STRING, airflow_run_id STRING,
  experiment_id STRING, model_type STRING, params JSON, hyperparameters JSON,
  positive_class_weight FLOAT64, classification_threshold FLOAT64,
  metrics JSON, validation_metrics JSON, test_metrics JSON,
  diagnostic_summary JSON, artifact STRING, artifact_uri STRING,
  status STRING, training_status STRING, selection_status STRING,
  independent_evaluation_status STRING, independent_evaluator STRING,
  promotion_approved BOOL, started_at TIMESTAMP, completed_at TIMESTAMP,
  registered_at TIMESTAMP, error_message STRING, notes STRING
)
PARTITION BY DATE(registered_at)
CLUSTER BY model_type, training_status;

CREATE TABLE IF NOT EXISTS `__PROJECT_ID__.__MLOPS_DATASET__.model_version` (
  model_version_id STRING, model_id STRING, training_run_id STRING,
  artifact_path STRING, metrics JSON, status STRING, created_at TIMESTAMP,
  independent_evaluation_status STRING, independent_evaluator STRING,
  promotion_approved BOOL, promoted_at TIMESTAMP, archived_at TIMESTAMP,
  notes STRING
)
CLUSTER BY model_id, status;

CREATE TABLE IF NOT EXISTS `__PROJECT_ID__.__MLOPS_DATASET__.deployment` (
  deployment_id STRING, model_version_id STRING, endpoint_url STRING,
  traffic_split FLOAT64, deployed_at TIMESTAMP, status STRING,
  notes STRING
)
CLUSTER BY model_version_id;

-- Additive compatibility migration for pre-existing Boston 311 metadata tables.
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS name STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS business_problem STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS ticket_number STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS owner STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS model_name STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS model_version STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS run_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS model_type STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS feature_set STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS feature_columns ARRAY<STRING>;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS artifact_uri STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS classification_threshold FLOAT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS model_status STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS deployment_environment STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS promotion_eligible BOOL;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS promotion_reason STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS traffic_weight FLOAT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS registered_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS deployed_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS archived_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS notes STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS dataset_name STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS model_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS data_version STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS gcs_path STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS row_count INT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS feature_count INT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS feature_table STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS feature_set STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS feature_columns ARRAY<STRING>;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS target_column STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS split_definition JSON;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS training_scope STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS training_records INT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS validation_records INT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS training_overdue_rate FLOAT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS validation_overdue_rate FLOAT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS dataset_fingerprint STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.dataset` ADD COLUMN IF NOT EXISTS created_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS experiment_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS model_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS airflow_run_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS params JSON;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS metrics JSON;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS artifact STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS status STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS model_type STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS hyperparameters JSON;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS positive_class_weight FLOAT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS classification_threshold FLOAT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS validation_metrics JSON;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS test_metrics JSON;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS artifact_uri STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS training_status STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS selection_status STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS independent_evaluation_status STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS independent_evaluator STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS promotion_approved BOOL;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS completed_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.training_run` ADD COLUMN IF NOT EXISTS registered_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS independent_evaluation_status STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS model_version_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS model_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS training_run_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS artifact_path STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS metrics JSON;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS status STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS created_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS independent_evaluator STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS promotion_approved BOOL;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS promoted_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model_version` ADD COLUMN IF NOT EXISTS archived_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.deployment` ADD COLUMN IF NOT EXISTS status STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.deployment` ADD COLUMN IF NOT EXISTS deployment_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.deployment` ADD COLUMN IF NOT EXISTS model_version_id STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.deployment` ADD COLUMN IF NOT EXISTS endpoint_url STRING;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.deployment` ADD COLUMN IF NOT EXISTS traffic_split FLOAT64;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.deployment` ADD COLUMN IF NOT EXISTS deployed_at TIMESTAMP;
ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.deployment` ADD COLUMN IF NOT EXISTS notes STRING;

ALTER TABLE `__PROJECT_ID__.__MLOPS_DATASET__.model` ADD COLUMN IF NOT EXISTS created_at TIMESTAMP;
