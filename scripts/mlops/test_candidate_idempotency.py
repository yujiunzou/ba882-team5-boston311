"""
Verify sequential retry idempotency for candidate registration.
"""

import hashlib
import json
import subprocess
import sys

from pathlib import Path
from google.cloud import bigquery


ROOT = Path(__file__).resolve().parents[2]

PROJECT = "ba882-team5-project"
DATASET = "boston311_janice_mlops"
LOCATION = "us-central1"

TABLES = {
    "dataset": "dataset_id",
    "training_run": "run_id",
    "model": "model_id",
}

EXPECTED_COUNTS = {
    "dataset": 6,
    "training_run": 28,
    # Two existing candidate rows plus the idempotent model definition row.
    "model": 3,
}

client = bigquery.Client(
    project=PROJECT,
    location=LOCATION,
)


def snapshot():

    result = {}

    for table, key in TABLES.items():

        query = f"""
        SELECT
            COUNT(*) AS records,
            COUNT(DISTINCT {key}) AS unique_ids,
            TO_HEX(
                SHA256(
                    STRING_AGG(
                        TO_JSON_STRING(t),
                        '\\n'
                        ORDER BY {key}
                    )
                )
            ) AS fingerprint
        FROM `{PROJECT}.{DATASET}.{table}` t
        """

        row = next(
            iter(client.query(query).result())
        )

        result[table] = dict(row)

    return result


before = snapshot()

for table, expected in EXPECTED_COUNTS.items():

    assert before[table]["records"] == expected, (
        f"Unexpected record count: {table}"
    )

    assert before[table]["unique_ids"] == expected, (
        f"Duplicate IDs: {table}"
    )


print("\n=== Metadata Before Retry ===")
print(json.dumps(before, indent=2))


subprocess.run(
    [
        sys.executable,
        str(
            ROOT
            / "scripts/mlops/test_candidate_registration.py"
        ),
        "--execute",
    ],
    check=True,
)


after = snapshot()

print("\n=== Metadata After Retry ===")
print(json.dumps(after, indent=2))


for table in TABLES:

    assert before[table] == after[table], (
        f"Metadata changed after retry: {table}"
    )

    print(
        f"PASS: {table} count, unique IDs "
        "and fingerprint unchanged"
    )


folder = (
    Path.home()
    / "boston311-ml-results"
    / "selection"
)

(folder / "candidate_idempotency_result.json").write_text(
    json.dumps(
        {
            "status": "PASS",
            "before": before,
            "after": after,
        },
        indent=2,
    )
)

print("\nPASS: Candidate registration is idempotent")
