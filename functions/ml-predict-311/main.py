import logging
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import functions_framework
import numpy as np
import pandas as pd
from flask import jsonify

from model_loader import get_model_metadata, load_cached_model
from feature_loader import (
    load_features,
    ServiceRequestNotFoundError
)


logging.basicConfig(level=logging.INFO)


@functions_framework.http
def main(request):

    if request.method != "POST":
        return jsonify({
            "error": "Only POST requests are supported"
        }), 405

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return jsonify({
            "error": "A JSON object is required"
        }), 400

    service_request_key = payload.get("service_request_key")

    if (
        not isinstance(service_request_key, str)
        or not service_request_key.strip()
        or len(service_request_key) > 200
    ):
        return jsonify({
            "error": "A valid service_request_key is required"
        }), 400

    service_request_key = service_request_key.strip()

    try:
        # 1. Retrieve model metadata
        metadata = get_model_metadata()

        # 2. Retrieve request features
        dataframe = load_features(
            service_request_key,
            metadata
        )

        row = dataframe.iloc[0]

        # 3. Check prediction eligibility
        now = datetime.now(
            ZoneInfo("America/New_York")
        ).replace(tzinfo=None)

        if pd.isna(row["is_closed"]) or bool(row["is_closed"]):
            return jsonify({
                "error": "Request is closed or status is unknown"
            }), 422

        if (
            pd.isna(row["is_status_current"])
            or not bool(row["is_status_current"])
        ):
            return jsonify({
                "error": "Request status is not current"
            }), 422

        if (
            pd.isna(row["target_close_at"])
            or pd.isna(row["opened_at"])
        ):
            return jsonify({
                "error": "Request has missing dates"
            }), 422

        if row["target_close_at"] <= row["opened_at"]:
            return jsonify({
                "error": "Request has an invalid target close date"
            }), 422

        if row["target_close_at"] <= now:
            return jsonify({
                "error": "Request is already past its target close date"
            }), 422

        # 4. Load trained model
        pipeline = load_cached_model(metadata)

        # 5. Prepare features
        feature_columns = metadata["feature_columns"]
        X = dataframe[feature_columns].copy()

        # 6. Generate risk score
        positive_index = list(pipeline.classes_).index(1)

        risk_score = float(
            pipeline.predict_proba(X)[0, positive_index]
        )

        if not np.isfinite(risk_score) or not 0 <= risk_score <= 1:
            raise RuntimeError("Invalid model score")

        # 7. Apply registered threshold
        threshold = metadata["classification_threshold"]

        prediction = int(risk_score >= threshold)

        # 8. Return prediction
        return jsonify({
            "service_request_key": service_request_key,
            "model_version_id": metadata["model_version_id"],
            "model_type": metadata["model_type"],
            "feature_set": metadata["feature_set"],
            "model_status": metadata["status"],
            "risk_score": round(risk_score, 6),
            "classification_threshold": threshold,
            "prediction": prediction,
            "risk_level": "High" if prediction == 1 else "Low",
            "environment": os.environ.get(
                "PREDICTION_MODE", "development"
            ),
            "source_loaded_at": (
                row["source_loaded_at"].isoformat()
                if pd.notna(row["source_loaded_at"])
                else None
            ),
            "predicted_at": datetime.now(
                ZoneInfo("America/New_York")
            ).isoformat()
        }), 200

    except ServiceRequestNotFoundError:
        return jsonify({
            "error": "Service request not found"
        }), 404

    except Exception:
        logging.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed"
        }), 500
