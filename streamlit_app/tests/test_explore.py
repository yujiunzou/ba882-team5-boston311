from streamlit.testing.v1 import AppTest

DEMO = """
from types import SimpleNamespace
from views import explore
explore.render(SimpleNamespace(mode="demo"))
"""

LIVE = """
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch
import streamlit as st
from services.analytics import DemoAnalytics
from views import explore

class Recording(DemoAnalytics):
    def kpis(self, filters):
        st.session_state.setdefault("seen", []).append(filters)
        return {"requests": 874190, "on_time": 0.8431, "median_hours": 10.07, "open_now": 75097}
    def by_neighborhood(self, filters):
        st.session_state["neighborhood_queries"] = st.session_state.get("neighborhood_queries", 0) + 1
        st.session_state.setdefault("neighborhood_filters", []).append(filters)
        return super().by_neighborhood(filters)
    def data_as_of(self):
        return {"loaded_at": datetime(2026, 11, 30, 17, 3, tzinfo=timezone.utc), "latest_opened": date(2026, 11, 29)}

with patch.object(explore, "analytics_for", lambda settings: Recording()):
    explore.render(SimpleNamespace(mode="live"))
"""

BROKEN = """
from types import SimpleNamespace
from unittest.mock import patch
from services.settings import ServiceError
from views import explore

class Broken:
    def options(self):
        raise ServiceError("BigQuery read failed. Check credentials, dataset location and query budget.")

with patch.object(explore, "analytics_for", lambda settings: Broken()):
    explore.render(SimpleNamespace(mode="live"))
"""


def _html(app):
    return " ".join(block.value for block in app.get("html"))


def test_explore_demo_shows_labelled_figures_charts_and_tables():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    assert ">1,200<" in _html(app) and "Demo figures, not live data" in _html(app)
    assert len(app.table) == 2  # category and department tables
    assert len(_specs(app)) == 1  # the monthly chart (the neighborhood bars are plain rows, as in the design)
    assert [h.value for h in app.subheader][:2] == ["Requests per month", "By service category"]


def test_explore_live_figures_and_data_load_date():
    app = AppTest.from_string(LIVE).run()
    assert not app.exception
    assert ">874,190<" in _html(app) and ">84.3%<" in _html(app)
    assert "Latest data load Nov 30, 2026" in app.caption[0].value


def test_filters_apply_only_when_the_button_is_clicked():
    app = AppTest.from_string(LIVE).run()
    neighborhood = lambda: next(box for box in app.selectbox if box.label == "Neighborhood")
    apply = lambda: next(button for button in app.button if button.label == "Apply filters")
    neighborhood().select("Dorchester").run()  # changed but not applied
    assert app.session_state["seen"][-1].neighborhood == ""
    neighborhood().select("Dorchester")
    apply().click().run()  # a form sends its values together with the click
    assert app.session_state["seen"][-1].neighborhood == "Dorchester"
    assert neighborhood().value == "Dorchester"  # the applied choice stays selected


def test_explore_shows_a_warning_when_bigquery_fails():
    app = AppTest.from_string(BROKEN).run()
    assert not app.exception
    assert "BigQuery read failed" in app.warning[0].value


def test_explore_without_settings_shows_no_numbers():
    app = AppTest.from_string("from views import explore\nexplore.render()").run()
    assert not app.exception
    assert "No data source connected" in _html(app)


def _specs(app):
    import json
    return [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]


def _chart_mark(app):
    spec = _specs(app)[0]  # the monthly chart comes first
    mark = spec.get("mark") or spec["layer"][0]["mark"]
    return mark["type"] if isinstance(mark, dict) else mark


def test_monthly_toggle_switches_between_volume_and_on_time():
    app = AppTest.from_string(DEMO).run()
    toggle = app.button_group[0]
    assert toggle.value == "Volume" and len(_specs(app)) == 1
    assert _chart_mark(app) == "area"  # stacked volume, as in the approved design
    toggle.set_value("% on time").run()
    assert not app.exception
    assert len(_specs(app)) == 1 and _chart_mark(app) == "line"


def test_monthly_chart_has_the_design_styling_and_keeps_its_data():
    app = AppTest.from_string(DEMO).run()
    spec = _specs(app)[0]
    assert spec["encoding"]["color"]["legend"] is None  # legend drawn below the chart, without a title
    assert spec["encoding"]["y"]["title"] is None and spec["encoding"]["x"]["title"] is None
    assert spec["config"]["axis"]["gridColor"] == "#E0E0E0"
    assert spec["encoding"]["y"]["field"] == "requests" and spec["encoding"]["y"]["stack"] is True
    html = _html(app)
    assert "Legacy system" in html and "New system" in html
    assert "The 2026 handover is the city's system migration" in html


def test_neighborhood_comparison_has_rows_for_top_and_bottom_three():
    html = _html(AppTest.from_string(DEMO).run())
    rows = html[html.index('<div class="b311-rows">'):]
    assert rows.index(">Highest<") < rows.index(">Lowest<")
    assert rows.count('class="b311-row"') == 6
    assert "Allston / Brighton" in rows and "90.0%" in rows


def test_neighborhood_bars_are_red_below_80_percent():
    from views import ui
    from views.explore import bar_rows
    rows = bar_rows([{"name": "A", "on_time": 0.909}, {"name": "B", "on_time": 0.769}, {"name": "C", "on_time": None}])
    assert rows[0] == ("A", 0.909, "90.9%", ui.BLUE)
    assert rows[1][2:] == ("76.9%", ui.RED)
    assert rows[2][2] == "—"


def test_both_tables_explain_the_red_text():
    app = AppTest.from_string(DEMO).run()
    assert sum("Red = below 80% on time." in block.value for block in app.get("html")) == 2


def test_neighborhood_comparison_is_hidden_for_one_neighborhood():
    app = AppTest.from_string(LIVE).run()
    next(box for box in app.selectbox if box.label == "Neighborhood").select("Dorchester")
    next(button for button in app.button if button.label == "Apply filters").click().run()
    assert not app.exception
    assert any("Showing Dorchester only" in caption.value for caption in app.caption)
    assert [m.value for m in app.markdown if m.value in ("**Highest**", "**Lowest**")] == []
    # The map still compares every neighborhood: its query never carries the neighborhood filter.
    assert all(f.neighborhood == "" for f in app.session_state["neighborhood_filters"])
    assert len(app.table) == 2  # category and department tables remain


def _deck(app):
    import json
    return json.loads(app.get("deck_gl_json_chart")[0].proto.json)


def test_explore_map_colors_every_neighborhood_with_a_legend():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    assert [h.value for h in app.subheader if "compare" in h.value] == ["How do neighborhoods compare?"]
    layers = _deck(app)["layers"]
    assert len(layers) == 1 and layers[0]["@@type"] == "GeoJsonLayer"
    assert len(layers[0]["data"]["features"]) == 17  # every neighborhood group with a City outline
    assert "Below 70%" in _html(app) and "90% or more" in _html(app)  # legend
    assert any("Hover a neighborhood" in c.value for c in app.caption)


def test_explore_map_measure_switch_changes_the_colors():
    app = AppTest.from_string(DEMO).run()
    toggle = next(group for group in app.button_group if "Requests" in group.options)
    fills = lambda: {f["properties"]["name"]: f["properties"]["fill"] for f in _deck(app)["layers"][0]["data"]["features"]}
    on_time = fills()
    toggle.set_value("requests").run()
    assert not app.exception
    assert fills() != on_time and "Darker = higher" in " ".join(c.value for c in app.caption)


def test_explore_map_outlines_the_chosen_neighborhood():
    app = AppTest.from_string(LIVE).run()
    next(box for box in app.selectbox if box.label == "Neighborhood").select("Dorchester")
    next(button for button in app.button if button.label == "Apply filters").click().run()
    layers = _deck(app)["layers"]
    assert len(layers) == 2 and [f["properties"]["name"] for f in layers[1]["data"]["features"]] == ["Dorchester"]
    assert any("Dorchester is outlined" in c.value for c in app.caption)


def test_boundaries_cover_every_seeded_group_except_chestnut_hill():
    import csv
    from pathlib import Path
    from views.maps import boundaries
    seed = Path(__file__).resolve().parents[2] / "dbt" / "seeds" / "neighborhood_map.csv"
    shapes = {f["properties"]["neighborhood_group"] for f in boundaries()["features"]}
    if seed.exists():  # the seed lives outside the app folder in the full repository
        groups = {row["neighborhood_group"] for row in csv.DictReader(seed.open())}
        assert groups - shapes == {"Chestnut Hill", "Boston (unspecified)"}
    assert len(shapes) == 17 and "Chestnut Hill" not in shapes


def test_on_time_colors_follow_the_80_percent_rule_and_need_enough_data():
    from views.maps import NO_DATA, ON_TIME_BINS, area_colors
    rows = [{"name": "A", "on_time": 0.79, "rated": 5000}, {"name": "B", "on_time": 0.80, "rated": 5000},
            {"name": "C", "on_time": 0.95, "rated": 999}]
    colors, legend = area_colors(rows, "on_time")
    assert colors["A"] == ON_TIME_BINS[2][1] and colors["B"] == ON_TIME_BINS[3][1]  # 75-80% red, 80-85% blue
    assert colors["C"] == NO_DATA[0] and legend[-1] == NO_DATA


def test_count_colors_use_equal_groups_and_label_the_ranges():
    from views.maps import SEQUENTIAL, area_colors
    rows = [{"name": str(i), "requests": i * 100} for i in range(1, 11)]
    colors, legend = area_colors(rows, "requests")
    assert colors["1"] == SEQUENTIAL[0] and colors["10"] == SEQUENTIAL[-1]
    assert len(legend) == 5 and legend[0][1].startswith("100 –") and legend[-1][1].endswith("1,000")


LEGEND = """
from views.maps import neighborhood_map
rows = [{"name": "Dorchester", "open_past_target": 500}, {"name": "Roxbury", "open_past_target": 300},
        {"name": "Chestnut Hill", "open_past_target": 0}]
neighborhood_map(rows, "open_past_target")
"""


def test_legend_counts_only_neighborhoods_drawn_on_the_map():
    app = AppTest.from_string(LEGEND).run()
    assert not app.exception
    assert "300 –" in _html(app) and ">0 –" not in _html(app)  # Chestnut Hill (no outline) is left out
    assert any("No boundary available: Chestnut Hill" in c.value for c in app.caption)


def test_tables_show_formatted_text_and_no_target_date():
    from views.explore import table_frame
    rows = [{"name": "Public Works Department (PWD)", "requests": 400893, "open_now": 20, "median_hours": 10.06,
             "on_time": 0.8431},
            {"name": "Bulk items", "requests": 1025, "open_now": None, "median_hours": None, "on_time": None}]
    table = table_frame(rows, "Department", ["requests", "open_now", "median_hours", "on_time"])
    assert list(table.columns) == ["Department", "Requests", "Open", "Median hrs", "On time"]
    assert table.iloc[0].tolist() == ["Public Works Department (PWD)", "400,893", "20", "10.1", "84.3%"]
    assert table.iloc[1].tolist() == ["Bulk items", "1,025", "—", "—", "No target date"]


PAGED = """
import streamlit as st
from services.analytics import Filters
from views import explore
rows = [{"name": f"Dept {i:02d}", "requests": 1000 - i, "open_now": i, "median_hours": 1.0, "on_time": 0.9}
        for i in range(26)]
explore._table(rows, "Department", ["requests", "open_now", "on_time"], "department",
               st.session_state.get("filters_for_test", Filters()))
"""


def _shown(app):
    return [row for row in app.table[0].value.iloc[:, 0]]


def test_tables_show_ten_rows_at_a_time_and_page_through_all_of_them():
    app = AppTest.from_string(PAGED).run()
    assert not app.exception
    assert _shown(app) == [f"Dept {i:02d}" for i in range(10)] and "1–10 of 26" in app.caption[0].value
    previous, following = (next(b for b in app.button if b.label == label) for label in ("‹ Previous", "Next ›"))
    assert previous.disabled and not following.disabled
    following.click().run()
    assert _shown(app) == [f"Dept {i:02d}" for i in range(10, 20)] and "11–20 of 26" in app.caption[0].value
    next(b for b in app.button if b.label == "Next ›").click().run()
    assert _shown(app) == [f"Dept {i:02d}" for i in range(20, 26)]  # last page: the remaining 6 rows
    assert next(b for b in app.button if b.label == "Next ›").disabled


def test_new_filters_start_again_at_the_first_page():
    from services.analytics import Filters
    app = AppTest.from_string(PAGED).run()
    next(b for b in app.button if b.label == "Next ›").click().run()
    assert "11–20 of 26" in app.caption[0].value
    app.session_state["filters_for_test"] = Filters(category="Trees")
    app.run()
    assert "1–10 of 26" in app.caption[0].value


def test_short_tables_have_no_page_controls():
    from views.explore import page_bounds
    app = AppTest.from_string(DEMO).run()
    assert not [b for b in app.button if b.label in ("‹ Previous", "Next ›")]  # demo tables have under 10 rows
    assert page_bounds(26, 5) == (2, 3, 20, 26) and page_bounds(0, 0) == (0, 1, 0, 0)


def test_table_cells_below_target_are_bold_red():
    from views import ui
    from views.explore import late_rows, styled_page, table_frame
    rows = [{"name": "Street Lights", "requests": 10, "median_hours": 1.0, "on_time": 0.569},
            {"name": "Code Enforcement", "requests": 10, "median_hours": 1.0, "on_time": 0.988},
            {"name": "Bulk items", "requests": 10, "median_hours": 1.0, "on_time": None}]
    assert late_rows(rows) == [True, False, False]
    table = table_frame(rows, "Category", ["requests", "median_hours", "on_time"])
    html = styled_page(table, late_rows(rows), 0, 3).to_html()
    assert html.count(ui.RED_TEXT) == 1 and "font-weight: 700" in html


def test_neighborhood_rates_sit_above_the_map_with_a_citywide_chip():
    app = AppTest.from_string(DEMO).run()
    assert not app.exception
    html = _html(app)
    assert 'Citywide <strong>80.0%</strong>' in html  # the demo citywide on-time rate, same filters as the KPIs
    headings = [h.value for h in app.subheader]
    assert headings.index("Neighborhoods: closed on time") < headings.index("How do neighborhoods compare?")
    assert html.count('<div class="b311-rows">') >= 2  # highest and lowest side by side
