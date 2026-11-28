"""
Test automatic failure registration using an injected
training error.

Uses the real development BigQuery metadata registry.
Does not train or upload a model.
"""

import json
import sys
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "functions" / "ml-train-model"),
)

import main as training_function

from metadata import MetadataRegistry


def main():

    output_dir = (
        Path.home()
        / "boston311-ml-results"
        / "automation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = json.loads(
        (output_dir / "training_request.json").read_text()
    )

    config["run_id"] = str(uuid4())
    config["experiment_id"] = "automation_failure_test"

    print("Failure test run ID:", config["run_id"])

    request = Mock()
    request.method = "POST"
    request.get_json.return_value = config

    with patch.object(
        training_function,
        "train_model",
        side_effect=RuntimeError(
            "Intentional training failure for MLOps testing"
        ),
    ), patch.object(
        training_function,
        "save_model",
    ) as mock_save:

        response, status_code = training_function.main(
            request
        )

        assert status_code == 500, response
        assert response["status"] == "failed"

        print("PASS: Training failure returns HTTP 500")

        mock_save.assert_not_called()

        print("PASS: No model artifact uploaded")

    registry = MetadataRegistry()

    run = registry.get_training_run(
        config["run_id"]
    )

    assert run is not None

    print("PASS: Failed training run registered")

    assert run["training_status"] == "failed"

    print("PASS: Training status is failed")

    assert run["error_message"] is not None

    print("PASS: Error message recorded")

    assert run["started_at"] is not None
    assert run["completed_at"] is not None

    print("PASS: Start and completion timestamps recorded")

    assert run["artifact_uri"] is None
    assert run["validation_metrics"] is None

    print("PASS: No invalid artifact or metrics registered")

    assert run["selection_status"] == "not_selected"

    print("PASS: Failed model not selected")

    dataset = registry.get_dataset(
        run["dataset_id"]
    )

    assert dataset is not None

    print("PASS: Dataset relationship preserved")

    original = json.loads(
        (output_dir / "training_response.json").read_text()
    )

    assert run["dataset_id"] == original["dataset_id"]

    print("PASS: Existing dataset version reused")

    # Retry the failed run with the same ID.
    with patch.object(
        training_function,
        "load_dataset",
    ) as mock_load:

        retry_response, retry_status = (
            training_function.main(request)
        )

        assert retry_status == 409, retry_response

        mock_load.assert_not_called()

    print("PASS: Failed run cannot be silently retrained")

    result = {
        "run_id": config["run_id"],
        "dataset_id": run["dataset_id"],
        "training_status": run["training_status"],
        "error_message": run["error_message"],
        "started_at": str(run["started_at"]),
        "completed_at": str(run["completed_at"]),
        "artifact_uri": run["artifact_uri"],
        "http_status": status_code,
        "retry_http_status": retry_status,
        "test_passed": True,
    }

    output = output_dir / "failure_test_result.json"

    output.write_text(
        json.dumps(result, indent=2)
    )

    print("\n=== Failure Test Result ===")
    print(json.dumps(result, indent=2))

    print("\nPASS: All failure registration tests completed")
    print("Saved:", output)


if __name__ == "__main__":
    main()
