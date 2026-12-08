from datetime import datetime, timedelta, timezone
import re

from google.cloud import bigquery


def extract_weekly_metrics(project, dataset):
    if not re.fullmatch(r"[A-Za-z0-9_]+", dataset):
        raise ValueError("Invalid dataset")

    if not re.fullmatch(r"[A-Za-z0-9_-]+", project):
        raise ValueError("Invalid project")

    client = bigquery.Client(
        project=project,
        location="us-central1",
    )

    table = f"`{project}.{dataset}.fct_service_requests`"

    source = next(iter(client.query(
        f"""
        SELECT
            MAX(opened_date) AS latest_date,
            MAX(_loaded_at) AS latest_loaded_at
        FROM {table}
        """,
        job_config=bigquery.QueryJobConfig(
            maximum_bytes_billed=2_000_000_000
        ),
    ).result()))

    latest = source.latest_date

    if latest is None:
        raise ValueError("No source data available")

    week_end =     week_end = latest + timedelta(days=1) - timedelta(days=(latest + timedelta(days=1)).weekday())
    week_start = week_end - timedelta(days=7)
    previous_start = week_start - timedelta(days=7)

    sql = f"""
    SELECT
        COUNTIF(
            opened_date >= @week_start
            AND opened_date < @week_end
        ) AS weekly_requests,

        COUNTIF(
            opened_date >= @previous_start
            AND opened_date < @week_start
        ) AS previous_week_requests,

        COUNTIF(
            is_status_current AND NOT is_closed
        ) AS open_requests,

        COUNTIF(
            is_status_current AND NOT is_closed
            AND is_overdue
        ) AS overdue_requests,

        COUNTIF(
            is_status_current AND NOT is_closed
            AND is_overdue IS NOT NULL
        ) AS evaluable_open_requests

    FROM {table}
    """

    config = bigquery.QueryJobConfig(
        maximum_bytes_billed=2_000_000_000,
        query_parameters=[
            bigquery.ScalarQueryParameter(
                "week_start", "DATE", week_start
            ),
            bigquery.ScalarQueryParameter(
                "week_end", "DATE", week_end
            ),
            bigquery.ScalarQueryParameter(
                "previous_start", "DATE", previous_start
            ),
        ],
    )

    metrics = dict(next(iter(
        client.query(sql, job_config=config).result()
    )))

    metrics["week_start"] = week_start.isoformat()
    metrics["week_end_exclusive"] = week_end.isoformat()
    metrics["latest_source_date"] = latest.isoformat()

    metrics["latest_loaded_at"] = (
        source.latest_loaded_at.isoformat()
        if source.latest_loaded_at else None
    )

    metrics["extracted_at"] = (
        datetime.now(timezone.utc).isoformat()
    )

    metrics["source_dataset"] = dataset

    denominator = metrics["evaluable_open_requests"]

    metrics["open_overdue_rate"] = (
        round(metrics["overdue_requests"] / denominator, 4)
        if denominator else None
    )

    previous = metrics["previous_week_requests"]

    metrics["weekly_request_change_pct"] = (
        round(
            (metrics["weekly_requests"] - previous)
            / previous * 100,
            2,
        )
        if previous else None
    )

    for name, column in [
        ("departments", "department_name"),
        ("neighborhoods", "neighborhood_geo"),
        ("service_types", "service_type_std"),
    ]:
        query = f"""
        SELECT
            COALESCE(
                NULLIF(TRIM({column}), ''),
                'Unknown'
            ) AS name,
            COUNT(*) AS open_requests,
            COUNTIF(is_overdue) AS overdue_requests
        FROM {table}
        WHERE is_status_current
          AND NOT is_closed
        GROUP BY name
        ORDER BY overdue_requests DESC, name
        LIMIT 5
        """

        rows = client.query(
            query,
            job_config=bigquery.QueryJobConfig(
                maximum_bytes_billed=2_000_000_000
            ),
        ).result()

        metrics[name] = [dict(row) for row in rows]

    return metrics
