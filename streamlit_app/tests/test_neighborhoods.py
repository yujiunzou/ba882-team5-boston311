from streamlit.testing.v1 import AppTest

DEMO = """
from types import SimpleNamespace
import streamlit as st
from views import neighborhoods
st.session_state.setdefault("b311_neighborhood", "Dorchester")
neighborhoods.render(SimpleNamespace(mode="demo"))
"""

LIVE = """
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
import streamlit as st
from services.analytics import DemoAnalytics
from views import neighborhoods

class Recording(DemoAnalytics):
    def options(self):
        return {"neighborhoods": ["Dorchester", "Roxbury"]}
    def kpis(self, filters):
        st.session_state.setdefault("kpi_filters", []).append(filters.neighborhood)
        if filters.neighborhood == "Dorchester":
            return {"requests": 117789, "on_time": 0.847, "median_hours": 12.4, "open_now": 8654,
                    "open_past_target": 6120}
        return {"requests": 874190, "on_time": 0.8431, "median_hours": 10.07, "open_now": 75097,
                "open_past_target": 51000}
    def by_neighborhood(self, filters):
        assert filters.neighborhood == ""  # the rank chip compares with every neighborhood
        return [{"name": "Roxbury", "requests": 76848}, {"name": "Dorchester", "requests": 117789},
                {"name": "Allston / Brighton", "requests": 80632}]
    def map_cells(self, filters, cell=0.002):
        st.session_state["map_filter"] = (filters.neighborhood, cell)
        return super().map_cells(filters, cell)
    def by_service_type(self, filters, limit=5):
        st.session_state["type_filter"] = filters.neighborhood
        return super().by_service_type(filters, limit)
    def data_as_of(self):
        return {"loaded_at": datetime(2026, 11, 30, 17, 3, tzinfo=timezone.utc), "latest_opened": date(2026, 11, 29)}

st.session_state.setdefault("b311_neighborhood", "Dorchester")
with patch.object(neighborhoods, "analytics_for", lambda settings: Recording()):
    with patch("views.home.analytics_for", lambda settings: Recording()):
        neighborhoods.render(SimpleNamespace(mode="live"))
"""

BROKEN = """
from types import SimpleNamespace
from unittest.mock import patch
import streamlit as st
from services.settings import ServiceError
from views import neighborhoods

class Broken:
    def _fail(self, *args, **kwargs):
        raise ServiceError("BigQuery read failed. Check credentials, dataset location and query budget.")
    options = data_as_of = kpis = map_cells = by_neighborhood = _fail

st.session_state.setdefault("b311_neighborhood", "Dorchester")
with patch.object(neighborhoods, "analytics_for", lambda settings: Broken()):
    with patch("views.home.analytics_for", lambda settings: Broken()):
        neighborhoods.render(SimpleNamespace(mode="live"))
"""


def _specs(app):
    import json
    return [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]


def _html(app):
    return " ".join(block.value for block in app.get("html"))


def test_neighborhood_live_figures_with_city_chips():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    html = _html(app)
    for value in (">84.7%<", ">12.4<", ">117,789<", ">8,654 · 6,120<", "city 84.3%", "city 10.1",
                  "Open now · past target", "current statuses only", "most of any neighborhood"):
        assert value in html
    assert app.session_state["kpi_filters"] == ["Dorchester", ""]  # neighborhood, then citywide
    assert app.session_state["type_filter"] == "Dorchester"
    assert "latest data load Nov 30, 2026" in html and "<h2>Dorchester</h2>" in html  # name header, from the data


def test_neighborhood_picker_uses_the_data_source_list():
    app = AppTest.from_string(LIVE).run()
    assert app.selectbox[0].options == ["Dorchester", "Roxbury"]
    assert app.selectbox[0].value == "Dorchester"


def test_neighborhood_demo_shows_types_trend_and_demo_label():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    assert "Demo figures, not live data" in _html(app)
    assert len(app.dataframe) == 0
    assert len(_specs(app)) == 1  # the on-time trend; the top types are plain bar rows, as in the design


def test_neighborhood_trend_has_a_labelled_80_percent_target_line():
    import json
    from views import ui
    app = AppTest.from_string(DEMO).run()
    spec = next(spec for spec in _specs(app) if any(layer["mark"]["type"] == "rule" for layer in spec["layer"]))
    rules = [layer for layer in spec["layer"] if layer["mark"]["type"] == "rule"]
    texts = [layer for layer in spec["layer"] if layer["mark"]["type"] == "text"]
    assert len(rules) == 1 and rules[0]["mark"]["color"] == ui.RED and rules[0]["mark"]["strokeDash"]
    assert rules[0]["encoding"]["y"]["field"] == "target" and texts[0]["encoding"]["text"]["field"] == "label"
    assert sum(layer["mark"]["type"] == "line" for layer in spec["layer"]) == 1  # neighborhood + citywide series


def test_neighborhood_shows_a_warning_when_bigquery_fails():
    app = AppTest.from_string(BROKEN).run()
    assert not app.exception
    assert "BigQuery read failed" in app.warning[0].value


def test_neighborhood_without_a_choice_asks_for_one():
    app = AppTest.from_string("from views import neighborhoods\nneighborhoods.render()").run()
    assert not app.exception
    assert "Choose a neighborhood" in app.info[0].value


def test_top_types_are_blue_bars_sized_by_requests_with_labels():
    from views import ui
    html = _html(AppTest.from_string(DEMO).run())
    rows = html[html.index('<div class="b311-rows">'):]
    assert rows.count('class="b311-row b311-row-wide b311-row-muted"') == 5
    assert "width:100.0%;background:" + ui.BLUE in rows  # the most common type fills the track
    assert "400 · 90.0% on time" in rows


def test_tile_map_has_17_tiles_colored_from_the_data():
    app = AppTest.from_string(DEMO).run()
    tiles = [button for button in app.button if button.key and button.key.startswith("tile_")]
    assert len(tiles) == 17
    labels = {button.key: button.label for button in tiles}
    assert labels["tile_allston_brighton"].endswith("**90.0%**")  # demo rate for Allston / Brighton
    assert "No data" in labels["tile_hyde_park"]  # not in the demo data
    assert labels["tile_dorchester"].startswith("**Dorchester ✓**")  # the selected neighborhood


def test_clicking_a_tile_selects_that_neighborhood():
    app = AppTest.from_string(DEMO).run()
    app.button(key="tile_roxbury").click().run()
    assert not app.exception
    assert app.selectbox[0].value == "Roxbury"
    assert app.session_state["b311_neighborhood"] == "Roxbury"
    assert "<h2>Roxbury</h2>" in _html(app)


def test_tile_bands_follow_the_design_legend():
    from views.neighborhoods import tile_band
    assert tile_band({"on_time": 0.909, "rated": 23572}) == "high"
    assert tile_band({"on_time": 0.845, "rated": 85716}) == "mid"
    assert tile_band({"on_time": 0.769, "rated": 18187}) == "low"
    assert tile_band({"on_time": 0.99, "rated": 27}) == "none"  # too few rated requests
    assert tile_band(None) == "none"


def test_tiles_match_the_boundary_groups():
    import json
    from pathlib import Path
    from views.neighborhoods import TILES
    geo = json.loads((Path(__file__).resolve().parents[1] / "views" / "boston_neighborhoods.geojson").read_text())
    groups = {feature["properties"]["neighborhood_group"] for feature in geo["features"]}
    assert {name for name, *_ in TILES} == groups and len(TILES) == 17


def test_volume_rank_chip():
    from views.neighborhoods import volume_rank
    rows = [{"name": "B", "requests": 50}, {"name": "A", "requests": 50}, {"name": "C", "requests": 90}]
    assert volume_rank(rows, "C") == "most of any neighborhood"
    assert volume_rank(rows, "A") == "#2 of 3 neighborhoods by requests"  # ties ordered by name
    assert volume_rank(rows, "B") == "#3 of 3 neighborhoods by requests"
    assert volume_rank(rows, "Unknown") is None


def _deck(app):
    import json
    return json.loads(app.get("deck_gl_json_chart")[0].proto.json)


def test_hotspot_map_shows_squares_and_the_outline_of_the_selected_neighborhood():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    assert app.session_state["map_filter"] == ("Dorchester", 0.002)
    assert [h.value for h in app.subheader if "slow" in h.value] == ["Where in Dorchester is service slow?"]
    layers = _deck(app)["layers"]
    assert [layer["@@type"] for layer in layers] == ["PolygonLayer", "GeoJsonLayer"]
    assert layers[1]["data"]["features"][0]["properties"]["neighborhood_group"] == "Dorchester"
    assert "PROPOSED" not in _html(app).upper().replace("B311-TAG-PROPOSED", "")
    assert any("without a usable location are not shown" in c.value for c in app.caption)
    assert "20% (target)" in _html(app)  # legend for % closed late


def test_hotspot_switch_shows_open_past_target():
    app = AppTest.from_string(LIVE).run()
    late = len(_deck(app)["layers"][0]["data"])
    next(group for group in app.button_group if "% closed late" in group.options).set_value("backlog").run()
    assert not app.exception
    backlog = _deck(app)["layers"][0]["data"]
    assert len(backlog) != late and all(square["backlog"] != "0" for square in backlog)
    assert any("Squares with none are hidden" in c.value for c in app.caption)


def test_hotspot_colors_run_from_blue_through_light_to_red():
    from views.maps import RAMP, ramp_color
    assert ramp_color(0)[:3] == list(RAMP[0][1]) and ramp_color(1)[:3] == list(RAMP[2][1])
    assert ramp_color(0.5)[:3] == list(RAMP[1][1]) and ramp_color(7)[:3] == list(RAMP[2][1])


def test_hotspot_hides_squares_with_too_little_data():
    from views.maps import hotspot_cells
    rows = [{"lat": 42.3, "lon": -71.06, "requests": 50, "rated": 40, "closed_late": 8, "open_past_target": 0},
            {"lat": 42.31, "lon": -71.06, "requests": 12, "rated": 19, "closed_late": 1, "open_past_target": 3}]
    late, labels = hotspot_cells(rows, "late", 0.002)
    assert len(late) == 1 and late[0]["late"] == "20% of 40" and labels[1] == "20% (target)"
    backlog, _ = hotspot_cells(rows, "backlog", 0.002)
    assert len(backlog) == 1 and backlog[0]["backlog"] == "3"


def test_hotspot_without_a_boundary_zooms_to_its_squares():
    from views.maps import _view, hotspot_cells
    rows = [{"lat": 42.33, "lon": -71.16, "requests": 30, "rated": 25, "closed_late": 2, "open_past_target": 1}]
    squares, _ = hotspot_cells(rows, "late", 0.002)
    view = _view([p for s in squares for p in s["polygon"]])
    assert abs(view.latitude - 42.33) < 0.001 and 10 <= view.zoom <= 15


def test_hotspot_squares_are_trimmed_to_the_boundary():
    from shapely.geometry import Polygon, shape
    from views.maps import boundaries, hotspot_cells
    outline = next(f for f in boundaries()["features"] if f["properties"]["neighborhood_group"] == "Dorchester")
    boundary = shape(outline["geometry"]).buffer(0)
    edge = boundary.exterior.coords[0] if boundary.geom_type == "Polygon" else boundary.geoms[0].exterior.coords[0]
    rows = [{"lat": edge[1], "lon": edge[0], "requests": 50, "rated": 40, "closed_late": 4, "open_past_target": 1}]
    untrimmed, _ = hotspot_cells(rows, "late", 0.002)
    trimmed, _ = hotspot_cells(rows, "late", 0.002, boundary)
    assert trimmed and all(boundary.buffer(1e-9).contains(Polygon(s["polygon"])) for s in trimmed)
    assert sum(Polygon(s["polygon"]).area for s in trimmed) < Polygon(untrimmed[0]["polygon"]).area


def test_service_types_without_target_dates_say_so_instead_of_nan():
    import pandas as pd
    from views import ui
    from views.neighborhoods import type_labels
    # None arrives as NaN once the rows are in a DataFrame; both must read "No target date".
    types = pd.DataFrame([{"name": "Pothole", "requests": 1212, "on_time": 0.447},
                          {"name": "Bulk item pickup", "requests": 1025, "on_time": None}])
    assert type_labels(types) == ["1,212 · 44.7% on time", "1,025 · No target date"]
    assert ui.on_time_text(float("nan")) == "No target date" and ui.on_time_text(None) == "No target date"
    assert ui.on_time_text(0.8) == "80.0% on time"
