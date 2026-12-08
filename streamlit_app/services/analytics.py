"""Read-only analytics for Home, Explore and Neighborhoods (issue #32).

Queries the existing dbt marts (fct_service_requests and the dim_* tables) with parameterized,
cached SQL. Metric definitions reproduce the Phase 1 report (Jan 2024 - Sep 2026: 831,793 requests,
84.1% closed on time, 10.4 median hours) and match the About page. Demo mode returns small fictional
numbers and never contacts BigQuery.
"""
from dataclasses import dataclass
from datetime import date, datetime, timezone

import streamlit as st

from services.settings import ServiceError

SYSTEMS = {"": "Legacy + new", "legacy": "Legacy system", "new": "New system"}

# Shared metric definitions (closed on time uses requests with a target date only).
ON_TIME = ("SAFE_DIVIDE(COUNTIF(is_closed AND has_target AND is_overdue = FALSE), "
           "COUNTIF(is_closed AND has_target AND is_overdue IS NOT NULL))")
# Requests the on-time rate is computed from: closed, with a target date and a known outcome.
RATED = "COUNTIF(is_closed AND has_target AND is_overdue IS NOT NULL)"
MEDIAN_HOURS = "APPROX_QUANTILES(IF(is_closed AND resolution_hours >= 0, resolution_hours, NULL), 100)[OFFSET(50)]"
OPEN_NOW = "COUNTIF(NOT is_closed AND is_status_current)"
# Open now and already past the target date (Boston time), the same rule Ask 311 uses for "overdue".
OPEN_PAST_TARGET = ("COUNTIF(NOT is_closed AND is_status_current "
                    "AND target_close_at < CURRENT_DATETIME('America/New_York'))")

# Boston's bounding box. Requests outside it or without coordinates are left off the maps (about 0.4%).
LOCATED = "latitude BETWEEN 42.22 AND 42.41 AND longitude BETWEEN -71.20 AND -70.98"

# Neighborhoods are assigned by request location (dbt: fct_service_requests.neighborhood_geo, a spatial
# join to the City's boundaries). The 17 neighborhoods with a City boundary come from the
# neighborhood_boundaries seed table. Legacy labels (neighborhood_group) follow ZIP codes, so they are
# not used for neighborhood figures here.
WHERE = """(@start_date IS NULL OR opened_date >= @start_date)
  AND (@end_date IS NULL OR opened_date <= @end_date)
  AND (@neighborhood = '' OR neighborhood_geo = @neighborhood)
  AND (@category = '' OR service_category = @category)
  AND (@department = '' OR department_name = @department)
  AND (@system = '' OR source_system = @system)"""


# Weekly insights written by the boston311_genai_insights DAG (Airflow -> Gemini -> BigQuery).
# The app only reads the newest row; it never calls Gemini for these.
INSIGHT_COLUMNS = ("week_start, week_end_exclusive, latest_source_date, generated_at, model_name, "
                   "key_findings, recommendations")


@dataclass(frozen=True)
class Filters:
    start: date | None = None
    end: date | None = None
    neighborhood: str = ""
    category: str = ""
    department: str = ""
    system: str = ""

    def params(self):
        if self.system not in SYSTEMS:
            raise ServiceError("Choose a supported 311 system.")
        return (("start_date", "DATE", self.start), ("end_date", "DATE", self.end),
                ("neighborhood", "STRING", self.neighborhood), ("category", "STRING", self.category),
                ("department", "STRING", self.department), ("system", "STRING", self.system))


@st.cache_data(ttl=3600, max_entries=500, show_spinner=False)
def _cached_rows(project, location, max_bytes, sql, params, _credentials=None):
    """Run one read-only query; results are cached for an hour and shared across sessions.

    max_entries bounds memory when many filter combinations are explored: each entry is a small
    aggregate, and the least recently used entries are dropped first once 500 are stored.
    """
    from google.cloud import bigquery

    config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter(*param) for param in params],
        maximum_bytes_billed=max_bytes, use_legacy_sql=False,
    )
    try:
        client = bigquery.Client(project=project, location=location, credentials=_credentials)
        job = client.query(sql, job_config=config, location=location, timeout=10)
        return [dict(row) for row in job.result(timeout=30)]
    except Exception as exc:
        raise ServiceError("BigQuery read failed. Check credentials, dataset location and query budget.") from exc


class BigQueryAnalytics:
    def __init__(self, settings, credentials=None, runner=_cached_rows):
        self.settings = settings
        self.credentials = credentials
        self.runner = runner
        self.prefix = f"`{settings.project}.{settings.dataset}"

    def _rows(self, sql, params=()):
        return self.runner(self.settings.project, self.settings.location, self.settings.max_bytes,
                           sql, tuple(params), _credentials=self.credentials)

    def _grouped(self, column, filters, extra="", order="requests DESC", limit=None):
        limit_sql = f" LIMIT {int(limit)}" if limit else ""
        return self._rows(
            f"""SELECT {column} AS name, COUNT(*) AS requests, {ON_TIME} AS on_time, {RATED} AS rated,
                       {MEDIAN_HOURS} AS median_hours, {OPEN_NOW} AS open_now,
                       {OPEN_PAST_TARGET} AS open_past_target
                FROM {self.prefix}.fct_service_requests`
                WHERE {WHERE} {extra}
                GROUP BY name ORDER BY {order}{limit_sql}""",
            filters.params(),
        )

    def options(self):
        names = lambda sql: [row["name"] for row in self._rows(sql)]
        bounds = self._rows(f"SELECT MIN(opened_date) AS first, MAX(opened_date) AS last "
                            f"FROM {self.prefix}.fct_service_requests`")[0]
        return {
            "neighborhoods": names(f"SELECT DISTINCT neighborhood_group AS name "
                                   f"FROM {self.prefix}.neighborhood_boundaries` ORDER BY name"),
            "categories": names(f"SELECT DISTINCT service_category AS name FROM {self.prefix}.dim_service_type` "
                                "ORDER BY name"),
            "departments": names(f"SELECT department_name AS name FROM {self.prefix}.dim_department` "
                                 "WHERE department_name != '(unknown)' ORDER BY name"),
            "first": bounds["first"], "last": bounds["last"],
        }

    def data_as_of(self):
        """When the data was last loaded by ingestion (_loaded_at) and the newest request date.

        _loaded_at is the ingestion load time, not the time dbt rebuilt this dataset; a dataset
        rebuilt later from the same raw data keeps the same value.
        """
        return self._rows(f"SELECT MAX(_loaded_at) AS loaded_at, MAX(opened_date) AS latest_opened "
                          f"FROM {self.prefix}.fct_service_requests`")[0]

    def kpis(self, filters=Filters()):
        return self._rows(
            f"""SELECT COUNT(*) AS requests, {ON_TIME} AS on_time, {MEDIAN_HOURS} AS median_hours,
                       {OPEN_NOW} AS open_now, {OPEN_PAST_TARGET} AS open_past_target
                FROM {self.prefix}.fct_service_requests` WHERE {WHERE}""",
            filters.params(),
        )[0]

    def map_cells(self, filters=Filters(), cell=0.002):
        """Requests grouped into squares about `cell` degrees of latitude tall (0.002 is roughly 220 m).

        One row per square: its center, request count, on-time rate, rated count, closed late and open
        past target. Grouping in BigQuery
        keeps the map to a few thousand dots at most. `unlocated` (the same on every row) counts the
        matching requests left off the map because they have no usable Boston location.
        """
        return self._rows(
            f"""WITH base AS (
                  SELECT latitude, longitude, is_closed, has_target, is_overdue, is_status_current, target_close_at
                  FROM {self.prefix}.fct_service_requests` WHERE {WHERE})
                SELECT ROUND(latitude / @cell) * @cell AS lat,
                       ROUND(longitude / (@cell * 1.35)) * (@cell * 1.35) AS lon,
                       COUNT(*) AS requests, {ON_TIME} AS on_time, {RATED} AS rated,
                       COUNTIF(is_closed AND has_target AND is_overdue) AS closed_late,
                       {OPEN_PAST_TARGET} AS open_past_target,
                       (SELECT COUNTIF(NOT COALESCE({LOCATED}, FALSE)) FROM base) AS unlocated
                FROM base WHERE {LOCATED}
                GROUP BY lat, lon""",
            (*filters.params(), ("cell", "FLOAT64", cell)),
        )

    def monthly(self, filters=Filters()):
        return self._rows(
            f"""SELECT DATE_TRUNC(opened_date, MONTH) AS month, source_system AS system,
                       COUNT(*) AS requests, {ON_TIME} AS on_time
                FROM {self.prefix}.fct_service_requests` WHERE {WHERE}
                GROUP BY month, system ORDER BY month, system""",
            filters.params(),
        )

    def by_category(self, filters=Filters()):
        return self._grouped("service_category", filters)

    def by_department(self, filters=Filters()):
        return self._grouped("department_name", filters)

    def by_neighborhood(self, filters=Filters()):
        return self._grouped("neighborhood_geo", filters,
                             extra=f"AND neighborhood_geo IN (SELECT neighborhood_group FROM {self.prefix}.neighborhood_boundaries`)",
                             order="on_time DESC")

    def by_service_type(self, filters=Filters(), limit=5):
        """Most common standardized service types (service_type_std) for the filters."""
        return self._grouped("service_type_std", filters, order="requests DESC", limit=limit)

    def on_time_trend(self, filters=Filters()):
        """% closed on time per month across both systems (for neighborhood vs. citywide)."""
        return self._rows(
            f"""SELECT DATE_TRUNC(opened_date, MONTH) AS month, COUNT(*) AS requests, {ON_TIME} AS on_time
                FROM {self.prefix}.fct_service_requests` WHERE {WHERE}
                GROUP BY month ORDER BY month""",
            filters.params(),
        )


    def latest_insight(self):
        """Newest weekly GenAI insight, or None when the table has no rows yet."""
        rows = self._rows(f"SELECT {INSIGHT_COLUMNS} FROM {self.prefix}.genai_weekly_insights` "
                          "ORDER BY week_start DESC, generated_at DESC LIMIT 1")
        return rows[0] if rows else None


class DemoAnalytics:
    """Small fictional numbers so every page works without cloud access. Filters are ignored."""

    def options(self):
        return {"neighborhoods": ["Allston / Brighton", "Dorchester", "East Boston", "Jamaica Plain",
                                  "Roxbury", "South End"],
                "categories": ["Street Lights", "Streets & Sidewalks", "Trash & Recycling"],
                "departments": ["Public Works", "Transportation"],
                "first": date(2024, 1, 1), "last": date(2026, 11, 29)}

    def data_as_of(self):
        return {"loaded_at": None, "latest_opened": date(2026, 11, 29)}  # demo data has no load time

    def latest_insight(self):
        return {"week_start": date(2026, 11, 16), "week_end_exclusive": date(2026, 11, 23),
                "latest_source_date": date(2026, 11, 29),
                "generated_at": datetime(2026, 11, 30, 17, 30, tzinfo=timezone.utc), "model_name": "demo",
                "key_findings": ["Demo finding: requests opened this week were close to the week before."],
                "recommendations": ["Demo recommendation: review the oldest open requests first."]}

    def kpis(self, filters=Filters()):
        return {"requests": 1200, "on_time": 0.8, "median_hours": 12.0, "open_now": 60, "open_past_target": 25}

    def monthly(self, filters=Filters()):
        rows = []
        for month in range(1, 12):  # Jan-Nov 2026; the demo handover from legacy to new happens in July
            for system, requests in (("legacy", 60 if month <= 6 else 10), ("new", 20 if month <= 6 else 80)):
                rows.append({"month": date(2026, month, 1), "system": system, "requests": requests + month,
                             "on_time": 0.75 + (month % 4) / 50})
        return rows

    def _grouped(self, names):
        return [{"name": name, "requests": 400 - 60 * i, "on_time": 0.9 - 0.05 * i, "rated": 3000 - 200 * i,
                 "median_hours": 8.0 + 4 * i, "open_now": 20 - 3 * i,
                 "open_past_target": 12 - 2 * i} for i, name in enumerate(names)]

    def by_category(self, filters=Filters()):
        return self._grouped(self.options()["categories"])

    def by_department(self, filters=Filters()):
        return self._grouped(self.options()["departments"])

    def by_neighborhood(self, filters=Filters()):
        return self._grouped(self.options()["neighborhoods"])

    def by_service_type(self, filters=Filters(), limit=5):
        return self._grouped(["Pothole", "Street light outage", "Missed trash pickup", "Graffiti",
                              "Sidewalk repair"][:limit])

    def on_time_trend(self, filters=Filters()):
        return [{"month": date(2026, month, 1), "requests": 100 + month, "on_time": 0.75 + (month % 4) / 50}
                for month in range(1, 12)]

    def map_cells(self, filters=Filters(), cell=0.002):
        # A small fictional grid, centered on the chosen neighborhood (central Boston otherwise), so the
        # maps render in demo mode. The numbers are invented; only the outline is real.
        lat0, lon0 = _demo_center(filters.neighborhood)
        return [{"lat": lat0 + cell * (row - 1.5), "lon": lon0 + cell * 1.35 * (col - 1.5),
                 "requests": 40 + 15 * row + 9 * col,
                 "on_time": 0.70 + 0.04 * ((row + col) % 5), "rated": 30,
                 "closed_late": 9 - 2 * ((row + col) % 5), "open_past_target": (row * col) % 4, "unlocated": 4}
                for row in range(4) for col in range(4)]


def _demo_center(neighborhood):
    """Rough center of a neighborhood's boundary for the demo grid; central Boston if there is none."""
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "views" / "boston_neighborhoods.geojson"
    for feature in json.loads(path.read_text())["features"]:
        if feature["properties"]["neighborhood_group"] == neighborhood:
            geometry = feature["geometry"]
            ring = geometry["coordinates"][0] if geometry["type"] == "Polygon" else max(
                (polygon[0] for polygon in geometry["coordinates"]), key=len)
            return sum(p[1] for p in ring) / len(ring), sum(p[0] for p in ring) / len(ring)
    return 42.345, -71.06


def analytics_for(settings):
    """Demo fixtures in demo mode; cached BigQuery queries in live mode (never mixed)."""
    if settings.mode == "demo":
        return DemoAnalytics()
    return BigQueryAnalytics(settings, credentials=st.session_state.get("ops_gcp_identity"))
