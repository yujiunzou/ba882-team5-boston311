"""
Validate and register the selected Airflow candidate.

Default mode does not modify BigQuery.
Use --execute to register the candidate.
"""

import argparse
import json
import os
import sys

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "dags"))

from mlops.model_registry import ModelRegistry


parser = argparse.ArgumentParser()

parser.add_argument(
    "--execute",
    action="store_true",
)

args = parser.parse_args()


for line in (ROOT / ".env").read_text().splitlines():

    if line.startswith(("ML_", "MLOPS_")):
        key, value = line.split("=", 1)
        os.environ[key] = value


folder = (
    Path.home()
    / "boston311-ml-results"
    / "selection"
)

selection = json.loads(
    (folder / "model_selection_result.json").read_text()
)

registry = ModelRegistry()

candidate = registry.prepare_candidate(selection)

assert candidate["model_status"] == "candidate"
assert candidate["promotion_eligible"] is False
assert candidate["traffic_weight"] == 0.0

print("\n=== Candidate Model ===")

print(json.dumps(candidate, indent=2))

result = registry.register_candidate(
    candidate,
    execute=args.execute,
)

print("\n=== Registration Result ===")

print(json.dumps(result, indent=2))

filename = (
    "candidate_registration_result.json"
    if args.execute
    else "candidate_registration_dry_run.json"
)

(folder / filename).write_text(
    json.dumps(result, indent=2)
)

print("PASS: Candidate configuration validated")
print("PASS: GCS artifact verified")
print("PASS: Production promotion blocked")

if args.execute:
    print("PASS: Candidate registration transaction completed")
else:
    print("PASS: Dry run completed; no metadata modified")
