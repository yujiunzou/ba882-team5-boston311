"""
Test model selection using completed Airflow training runs.

Read-only verification.
"""

import json
import sys
from pathlib import Path

from google.cloud import bigquery


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "dags"))

from mlops.model_selection import select_best_model


PROJECT = "ba882-team5-project"
LOCATION = "us-central1"
DATASET = "boston311_janice_mlops"


RUN_IDS = [
    "44b294d2-9bc8-5819-a493-582e712c2c36",
    "9d1803e1-1f5b-5c7d-a88b-163c6a8626c6",
    "5f634a56-5434-5eb9-b5a3-e23af64c7238",
]


client = bigquery.Client(
    project=PROJECT,
    location=LOCATION,
)

query = f"""
SELECT
    r.run_id,
    r.model_type,
    r.training_status AS status,
    r.dataset_id,
    d.dataset_fingerprint,
    d.feature_set,
    d.feature_columns,
    d.feature_table,
    d.training_scope,
    d.training_records,
    d.validation_records,
    r.positive_class_weight,
    r.classification_threshold,
    r.hyperparameters,
    r.validation_metrics AS metrics,
    r.artifact_uri
FROM `{PROJECT}.{DATASET}.training_run` r
JOIN `{PROJECT}.{DATASET}.dataset` d
USING (dataset_id)
WHERE r.run_id IN UNNEST(@run_ids)
"""

job_config = bigquery.QueryJobConfig(
    query_parameters=[
        bigquery.ArrayQueryParameter(
            "run_ids",
            "STRING",
            RUN_IDS,
        )
    ]
)

rows = list(
    client.query(
        query,
        job_config=job_config,
    ).result()
)

assert len(rows) == 3
assert {row.run_id for row in rows} == set(RUN_IDS)

results = []

for row in rows:

    result = dict(row)

    for field in ("metrics", "hyperparameters"):

        if isinstance(result[field], str):
            result[field] = json.loads(result[field])

    result["metadata_registered"] = True

    results.append(result)


selection = select_best_model(results)

print("\n=== Model Rankings ===")

for row in selection["rankings"]:

    print(
        f'Rank {row["rank"]}: '
        f'{row["model_type"]} | '
        f'F1={row["f1"]:.4f} | '
        f'AP={row["average_precision"]:.4f} | '
        f'AUC={row["roc_auc"]:.4f}'
    )

assert selection["selected_model_type"] == (
    "gradient_boosting"
)

assert selection["selected_run_id"] == (
    "5f634a56-5434-5eb9-b5a3-e23af64c7238"
)

print("\nSelected model:", selection["selected_model_type"])
print("Selected run:", selection["selected_run_id"])

output = (
    Path.home()
    / "boston311-ml-results"
    / "selection"
)

output.mkdir(parents=True, exist_ok=True)

(output / "model_selection_result.json").write_text(
    json.dumps(selection, indent=2, default=str)
)

print("\nPASS: Model selection verified")
print("PASS: Selection result saved")
print("PASS: No metadata modified")
