from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from services.analytics import BigQueryAnalytics, DemoAnalytics, Filters, _cached_rows, analytics_for
from services.settings import ServiceError

SETTINGS = SimpleNamespace(mode="live", project="ba882-team5-project", location="us-central1",
                           dataset="boston311_test_dev", max_bytes=1_000_000_000)


class Recorder:
    """Stands in for BigQuery: records each query and returns one canned row."""

    def __init__(self, row=None):
        self.calls = []
        self.row = row or {"name": "x", "requests": 1, "on_time": 1.0, "median_hours": 1.0,
                           "open_now": 0, "first": date(2024, 1, 1), "last": date(2026, 11, 29)}

    def __call__(self, project, location, max_bytes, sql, params, _credentials=None):
        self.calls.append(SimpleNamespace(project=project, max_bytes=max_bytes, sql=sql, params=dict(
            (name, value) for name, _, value in params)))
        return [self.row]


def test_demo_mode_never_uses_bigquery():
    assert isinstance(analytics_for(SimpleNamespace(mode="demo")), DemoAnalytics)


def test_demo_returns_every_figure():
    demo = DemoAnalytics()
    assert set(demo.kpis()) == {"requests", "on_time", "median_hours", "open_now", "open_past_target"}
    assert set(demo.data_as_of()) == {"loaded_at", "latest_opened"}
    assert {row["system"] for row in demo.monthly()} == {"legacy", "new"}
    for rows in (demo.by_category(), demo.by_department(), demo.by_neighborhood()):
        assert rows and {"name", "requests", "on_time", "median_hours", "open_now"} <= set(rows[0])


def test_filters_are_parameters_not_sql_text():
    recorder = Recorder()
    filters = Filters(date(2024, 1, 1), date(2026, 9, 30), "Dorchester", "Street Lights", "Public Works", "new")
    BigQueryAnalytics(SETTINGS, runner=recorder).kpis(filters)
    call = recorder.calls[0]
    assert call.params == {"start_date": date(2024, 1, 1), "end_date": date(2026, 9, 30),
                           "neighborhood": "Dorchester", "category": "Street Lights",
                           "department": "Public Works", "system": "new"}
    for value in ("Dorchester", "Street Lights", "Public Works"):
        assert value not in call.sql
    assert "`ba882-team5-project.boston311_test_dev.fct_service_requests`" in call.sql
    assert call.max_bytes == 1_000_000_000


def test_metric_definitions_match_phase_1():
    recorder = Recorder()
    BigQueryAnalytics(SETTINGS, runner=recorder).kpis()
    sql = recorder.calls[0].sql
    assert "COUNTIF(is_closed AND has_target AND is_overdue = FALSE)" in sql
    assert "IF(is_closed AND resolution_hours >= 0, resolution_hours, NULL)" in sql
    assert "COUNTIF(NOT is_closed AND is_status_current)" in sql
    assert "target_close_at < CURRENT_DATETIME('America/New_York')" in sql  # open now, past target


def test_options_read_the_dimension_tables():
    recorder = Recorder()
    options = BigQueryAnalytics(SETTINGS, runner=recorder).options()
    sql = " ".join(call.sql for call in recorder.calls)
    for table in ("neighborhood_boundaries", "dim_service_type", "dim_department", "fct_service_requests"):
        assert f"boston311_test_dev.{table}`" in sql
    assert options["first"] == date(2024, 1, 1)


def test_unsupported_system_is_rejected():
    with pytest.raises(ServiceError):
        BigQueryAnalytics(SETTINGS, runner=Recorder()).kpis(Filters(system="both"))


def test_data_as_of_reads_the_load_timestamp():
    recorder = Recorder({"loaded_at": "2026-11-30 17:03:28", "latest_opened": date(2026, 11, 29)})
    result = BigQueryAnalytics(SETTINGS, runner=recorder).data_as_of()
    assert "MAX(_loaded_at) AS loaded_at" in recorder.calls[0].sql
    assert "boston311_test_dev.fct_service_requests`" in recorder.calls[0].sql
    assert result["latest_opened"] == date(2026, 11, 29)


@pytest.fixture
def empty_cache():
    _cached_rows.clear()
    yield
    _cached_rows.clear()


def test_repeated_queries_use_the_cache(empty_cache):
    params = (("neighborhood", "STRING", "Dorchester"),)
    with patch("google.cloud.bigquery.Client") as client:
        client.return_value.query.return_value.result.return_value = [{"requests": 5}]
        first = _cached_rows("ba882-team5-project", "us-central1", 10, "SELECT 1", params)
        second = _cached_rows("ba882-team5-project", "us-central1", 10, "SELECT 1", params)
        assert first == second == [{"requests": 5}]
        assert client.return_value.query.call_count == 1  # second call came from the cache
        _cached_rows("ba882-team5-project", "us-central1", 10, "SELECT 1",
                     (("neighborhood", "STRING", "Roxbury"),))
        assert client.return_value.query.call_count == 2  # a different filter is a new query


def test_service_types_are_limited_in_sql_and_filtered():
    recorder = Recorder()
    BigQueryAnalytics(SETTINGS, runner=recorder).by_service_type(Filters(neighborhood="Dorchester"))
    call = recorder.calls[0]
    assert "service_type_std AS name" in call.sql and call.sql.rstrip().endswith("LIMIT 5")
    assert call.params["neighborhood"] == "Dorchester"


def test_on_time_trend_is_monthly_across_both_systems():
    recorder = Recorder()
    BigQueryAnalytics(SETTINGS, runner=recorder).on_time_trend(Filters(neighborhood="Roxbury"))
    sql = recorder.calls[0].sql
    assert "DATE_TRUNC(opened_date, MONTH) AS month" in sql and "GROUP BY month" in sql
    assert "source_system AS system" not in sql
    assert recorder.calls[0].params["neighborhood"] == "Roxbury"


def test_map_cells_group_located_requests_with_the_filters():
    recorder = Recorder()
    BigQueryAnalytics(SETTINGS, runner=recorder).map_cells(Filters(neighborhood="Dorchester"), cell=0.002)
    call = recorder.calls[0]
    assert "latitude BETWEEN 42.22 AND 42.41 AND longitude BETWEEN -71.20 AND -70.98" in call.sql
    assert "ROUND(latitude / @cell) * @cell" in call.sql and "GROUP BY lat, lon" in call.sql
    assert call.params["neighborhood"] == "Dorchester" and call.params["cell"] == 0.002
    assert "AS closed_late" in call.sql and "AS open_past_target" in call.sql
    assert call.max_bytes == 1_000_000_000


def test_demo_map_cells_have_every_field():
    rows = DemoAnalytics().map_cells()
    assert rows and {"lat", "lon", "requests", "on_time", "rated", "closed_late", "open_past_target",
                    "unlocated"} <= set(rows[0])


def test_grouped_figures_include_open_past_target():
    recorder = Recorder()
    BigQueryAnalytics(SETTINGS, runner=recorder).by_neighborhood()
    assert "AS open_past_target" in recorder.calls[-1].sql
    assert all("open_past_target" in row for row in DemoAnalytics().by_neighborhood())


def test_neighborhood_figures_use_the_location_based_column():
    recorder = Recorder()
    analytics = BigQueryAnalytics(SETTINGS, runner=recorder)
    analytics.by_neighborhood()
    analytics.kpis(Filters(neighborhood="Dorchester"))
    by_hood, kpis = recorder.calls[-2].sql, recorder.calls[-1].sql
    assert "SELECT neighborhood_geo AS name" in by_hood and "neighborhood_boundaries`" in by_hood
    assert "neighborhood_geo = @neighborhood" in kpis and "neighborhood_group" not in kpis
