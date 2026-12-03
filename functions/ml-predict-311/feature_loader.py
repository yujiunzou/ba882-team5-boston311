import os
import re

from google.cloud import bigquery


class ServiceRequestNotFoundError(LookupError):
    pass


def load_features(service_request_key, metadata):
    project = os.environ["MLOPS_PROJECT_ID"]
    location = os.environ.get("MLOPS_LOCATION", "us-central1")
    allowed_dataset = os.environ["ML_FEATURE_DATASET"]

    feature_table = metadata["feature_table"]
    feature_columns = list(metadata["feature_columns"])

    allowed_tables = {
        f"{project}.{allowed_dataset}.service_request_features",
        f"{project}.{allowed_dataset}.service_request_features_v2",
    }

    if feature_table not in allowed_tables:
        raise ValueError("Feature table is not allowed")

    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Invalid feature columns")

    for column in feature_columns:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", column):
            raise ValueError("Invalid feature column")

    columns = list(dict.fromkeys([
        "service_request_key",
        "opened_at",
        "target_close_at",
        "is_closed",
        "is_status_current",
        "source_loaded_at",
        *feature_columns
    ]))

    feature_sql = ", ".join(f"`{col}`" for col in columns)

    query = f"""
        SELECT {feature_sql}
        FROM `{feature_table}`
        WHERE service_request_key = @request_key
        LIMIT 2
    """

    client = bigquery.Client(
        project=project,
        location=location
    )

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter(
                "request_key",
                "STRING",
                service_request_key
            )
        ]
    )

    dataframe = client.query(
        query,
        job_config=job_config
    ).to_dataframe(
        create_bqstorage_client=False
    )

    if dataframe.empty:
        raise ServiceRequestNotFoundError("Service request not found")

    if len(dataframe) != 1:
        raise RuntimeError("Duplicate service request key")

    return dataframe
