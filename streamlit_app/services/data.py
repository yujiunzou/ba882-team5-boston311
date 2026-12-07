from services.settings import ServiceError

GROUPS = {
    "department": "department_name",
    "neighborhood": "neighborhood_geo",  # by request location (dbt), the same as Home, Explore and Neighborhoods
    "service_type": "service_type_std",
}


class BigQueryData:
    def __init__(self, settings, client=None, credentials=None):
        self.settings = settings
        self.client = client
        self.credentials = credentials
        self.table = f"{settings.project}.{settings.dataset}.fct_service_requests"

    def _query(self, sql, *params):
        from google.cloud import bigquery

        config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter(*param) for param in params],
            maximum_bytes_billed=self.settings.max_bytes,
            use_legacy_sql=False,
        )
        try:
            if self.client is None:
                self.client = bigquery.Client(
                    project=self.settings.project, location=self.settings.location, credentials=self.credentials,
                )
            job = self.client.query(sql, job_config=config, location=self.settings.location, timeout=10)
            return [dict(row) for row in job.result(timeout=20)]
        except Exception as exc:
            raise ServiceError("BigQuery read failed. Check ADC, dataset location, mart access and query budget.") from exc

    def candidates(self, limit, department):
        return self._query(
            f"""SELECT service_request_key, department_name, neighborhood_geo,
                       service_type_std, target_close_at, _loaded_at AS source_loaded_at
                FROM `{self.table}`
                WHERE is_status_current IS TRUE AND is_closed IS FALSE
                  AND NULLIF(TRIM(case_status), '') IS NOT NULL
                  AND opened_at <= CURRENT_DATETIME('America/New_York')
                  AND target_close_at > opened_at
                  AND target_close_at > CURRENT_DATETIME('America/New_York')
                  AND TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), _loaded_at, SECOND)
                      BETWEEN 0 AND @freshness_seconds
                  AND (@department = '' OR department_name = @department)
                ORDER BY target_close_at, service_request_key
                LIMIT @limit""",
            ("department", "STRING", department), ("limit", "INT64", limit),
            ("freshness_seconds", "INT64", self.settings.freshness_hours * 3600),
        )

    def aggregate(self, group, metric, department=""):
        if group not in GROUPS or metric not in {"open", "overdue"}:
            raise ServiceError("Choose a supported group and metric.")
        column = GROUPS[group]
        # Neighborhoods: only the 17 with a City boundary count as neighborhoods; requests without a usable
        # location ('(unknown)', 'Boston (unspecified)') are counted separately, never shown as a neighborhood.
        if group == "neighborhood":
            boundaries = f"{self.settings.project}.{self.settings.dataset}.neighborhood_boundaries"
            assigned = "known.name IS NOT NULL"
            join = (f"LEFT JOIN (SELECT DISTINCT neighborhood_group AS name FROM `{boundaries}`) AS known "
                    f"ON known.name = {column}")
        else:
            assigned, join = "TRUE", ""
        return self._query(
            f"""WITH current_open AS (
                  SELECT {column} AS group_name, target_close_at, _loaded_at, {assigned} AS assigned
                  FROM `{self.table}` {join}
                  WHERE is_status_current IS TRUE AND is_closed IS FALSE
                    AND NULLIF(TRIM(case_status), '') IS NOT NULL
                    AND (@department = '' OR department_name = @department)
                ), counts AS (
                  SELECT group_name,
                         COUNT(*) AS open_requests,
                         COUNTIF(target_close_at < CURRENT_DATETIME('America/New_York')) AS overdue_open_requests
                  FROM current_open
                  WHERE assigned AND TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), _loaded_at, SECOND)
                        BETWEEN 0 AND @freshness_seconds
                  GROUP BY group_name
                ), freshness AS (
                  SELECT MAX(_loaded_at) AS source_loaded_at,
                         COUNTIF(_loaded_at IS NULL OR TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), _loaded_at, SECOND)
                                 NOT BETWEEN 0 AND @freshness_seconds) AS excluded_for_freshness,
                         COUNTIF(NOT assigned AND TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), _loaded_at, SECOND)
                                 BETWEEN 0 AND @freshness_seconds) AS unassigned_open_requests
                  FROM current_open
                )
                SELECT *
                FROM freshness
                LEFT JOIN (SELECT * FROM counts
                           ORDER BY {"open_requests" if metric == "open" else "overdue_open_requests"} DESC,
                                    group_name LIMIT 10) AS top_groups ON TRUE
                ORDER BY {"open_requests" if metric == "open" else "overdue_open_requests"} DESC, group_name""",
            ("department", "STRING", department),
            ("freshness_seconds", "INT64", self.settings.freshness_hours * 3600),
        )
