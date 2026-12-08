import hashlib
import json
import re

from google.cloud import bigquery


PROMPT_VERSION = "v1"


def save_insights(project, dataset, metrics, insights):

    if not re.fullmatch(r"[A-Za-z0-9_-]+", project):
        raise ValueError("Invalid project")

    if not re.fullmatch(r"[A-Za-z0-9_]+", dataset):
        raise ValueError("Invalid dataset")

    if metrics["source_dataset"] != dataset:
        raise ValueError("Source and destination dataset mismatch")

    client = bigquery.Client(
        project=project,
        location="us-central1",
    )

    table_id = f"{project}.{dataset}.genai_weekly_insights"

    schema = [
        bigquery.SchemaField("insight_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("week_start", "DATE"),
        bigquery.SchemaField("week_end_exclusive", "DATE"),
        bigquery.SchemaField("latest_source_date", "DATE"),
        bigquery.SchemaField("source_dataset", "STRING"),
        bigquery.SchemaField("source_metrics", "JSON"),
        bigquery.SchemaField("ai_summary", "STRING"),
        bigquery.SchemaField(
            "key_findings", "STRING", mode="REPEATED"
        ),
        bigquery.SchemaField(
            "recommendations", "STRING", mode="REPEATED"
        ),
        bigquery.SchemaField("model_name", "STRING"),
        bigquery.SchemaField("prompt_version", "STRING"),
        bigquery.SchemaField("generated_at", "TIMESTAMP"),
    ]

    table = bigquery.Table(table_id, schema=schema)

    table.description = (
        "Weekly AI-generated Boston 311 operational insights"
    )

    table.time_partitioning = bigquery.TimePartitioning(
        field="week_start"
    )

    client.create_table(table, exists_ok=True)

    identity = (
        f"{project}:{dataset}:"
        f"{metrics['week_start']}"
    )

    insight_id = hashlib.sha256(
        identity.encode()
    ).hexdigest()

    sql = f"""
    MERGE `{table_id}` T

    USING (
        SELECT
            @insight_id AS insight_id,
            CAST(@week_start AS DATE) AS week_start,
            CAST(@week_end AS DATE) AS week_end_exclusive,
            CAST(@latest_date AS DATE) AS latest_source_date,
            @source_dataset AS source_dataset,
            PARSE_JSON(@source_metrics) AS source_metrics,
            @summary AS ai_summary,
            @key_findings AS key_findings,
            @recommendations AS recommendations,
            @model_name AS model_name,
            @prompt_version AS prompt_version,
            CURRENT_TIMESTAMP() AS generated_at
    ) S

    ON T.insight_id = S.insight_id

    WHEN MATCHED THEN
        UPDATE SET
            latest_source_date = S.latest_source_date,
            source_metrics = S.source_metrics,
            ai_summary = S.ai_summary,
            key_findings = S.key_findings,
            recommendations = S.recommendations,
            model_name = S.model_name,
            prompt_version = S.prompt_version,
            generated_at = S.generated_at

    WHEN NOT MATCHED THEN
        INSERT ROW
    """

    parameters = [
        bigquery.ScalarQueryParameter(
            "insight_id", "STRING", insight_id
        ),
        bigquery.ScalarQueryParameter(
            "week_start", "STRING", metrics["week_start"]
        ),
        bigquery.ScalarQueryParameter(
            "week_end", "STRING", metrics["week_end_exclusive"]
        ),
        bigquery.ScalarQueryParameter(
            "latest_date", "STRING", metrics["latest_source_date"]
        ),
        bigquery.ScalarQueryParameter(
            "source_dataset", "STRING", dataset
        ),
        bigquery.ScalarQueryParameter(
            "source_metrics", "STRING", json.dumps(metrics)
        ),
        bigquery.ScalarQueryParameter(
            "summary", "STRING", insights["summary"]
        ),
        bigquery.ArrayQueryParameter(
            "key_findings", "STRING", insights["key_findings"]
        ),
        bigquery.ArrayQueryParameter(
            "recommendations", "STRING", insights["recommendations"]
        ),
        bigquery.ScalarQueryParameter(
            "model_name", "STRING", insights["model_name"]
        ),
        bigquery.ScalarQueryParameter(
            "prompt_version", "STRING", PROMPT_VERSION
        ),
    ]

    config = bigquery.QueryJobConfig(
        query_parameters=parameters,
        maximum_bytes_billed=2_000_000_000,
    )

    client.query(sql, job_config=config).result()

    return {
        "table_id": table_id,
        "insight_id": insight_id,
        "week_start": metrics["week_start"],
        "model_name": insights["model_name"],
    }
