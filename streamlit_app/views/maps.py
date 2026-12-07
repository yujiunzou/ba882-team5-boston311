"""Maps: the neighborhood comparison map on Explore and the hotspot map on Neighborhoods.

Both are drawn with pydeck, which ships with Streamlit, so there is no extra dependency. Figures come
from services/analytics.py: by_neighborhood() for Explore, map_cells() (squares grouped in BigQuery)
for Neighborhoods.
"""
import json
from html import escape
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st
from shapely.geometry import box, shape

# ---- Explore: neighborhood comparison map (choropleth) -------------------------------------------
# Outlines: City of Boston "Boston Neighborhood Boundaries" (Analyze Boston, public domain), merged into
# our 17 neighborhood groups with dbt/seeds/neighborhood_map.csv and simplified to about 10 m.
# Harbor Islands has no group; Chestnut Hill has no City outline and is listed under the map instead.
BOUNDARIES = Path(__file__).with_name("boston_neighborhoods.geojson")
MIN_RATED_AREA = 1000  # same rule as Home: fewer closed requests with a target date are not rated
METRICS = {"on_time": "% closed on time", "requests": "Requests", "open_past_target": "Open past target",
           "median_hours": "Median hours"}
NO_DATA = ([200, 205, 210, 200], "Not enough data")
# % closed on time: reds below the 80% target, blues at or above it (darker = further from 80%).
ON_TIME_BINS = [(0.70, [179, 38, 30, 220], "Below 70%"), (0.75, [251, 77, 66, 210], "70–75%"),
                (0.80, [253, 180, 174, 220], "75–80%"), (0.85, [169, 205, 236, 220], "80–85%"),
                (0.90, [24, 113, 189, 210], "85–90%"), (None, [11, 63, 110, 220], "90% or more")]
# Counts and hours: light to dark blue in up to five equal-count groups.
SEQUENTIAL = [[220, 234, 247, 230], [169, 205, 236, 230], [94, 159, 214, 230], [24, 113, 189, 230],
              [11, 63, 110, 230]]


@st.cache_data(show_spinner=False)
def boundaries():
    return json.loads(BOUNDARIES.read_text())


def _text(metric, value):
    if value is None or pd.isna(value):
        return "—"
    if metric == "on_time":
        return f"{value:.1%}"
    if metric == "median_hours":
        return f"{value:.1f} h"
    return f"{value:,.0f}"


def area_colors(rows, metric):
    """Fill color per neighborhood for one metric, and the legend entries (color, label) in order."""
    if metric == "on_time":
        colors = {}
        for row in rows:
            rate = row.get("on_time")
            if rate is None or pd.isna(rate) or (row.get("rated") or 0) < MIN_RATED_AREA:
                colors[row["name"]] = NO_DATA[0]
            else:
                colors[row["name"]] = next(color for limit, color, _ in ON_TIME_BINS if limit is None or rate < limit)
        return colors, [(color, label) for _, color, label in ON_TIME_BINS] + [NO_DATA]
    values = sorted(row[metric] for row in rows if row.get(metric) is not None and not pd.isna(row[metric]))
    if not values:
        return {row["name"]: NO_DATA[0] for row in rows}, [NO_DATA]
    edges = sorted({values[round(k * (len(values) - 1) / 5)] for k in range(1, 6)})  # upper edge of each group
    palette = SEQUENTIAL[-len(edges):] if len(edges) < 5 else SEQUENTIAL
    colors = {}
    for row in rows:
        value = row.get(metric)
        if value is None or pd.isna(value):
            colors[row["name"]] = NO_DATA[0]
        else:
            colors[row["name"]] = palette[next(i for i, edge in enumerate(edges) if value <= edge)]
    lows = [values[0], *edges[:-1]]
    legend = [(color, f"{_text(metric, low)} – {_text(metric, high)}") for color, low, high in zip(palette, lows, edges)]
    return colors, legend


def _legend(entries):
    swatches = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin:0 14px 6px 0;font-size:0.85rem">'
        f'<span style="width:14px;height:14px;border-radius:3px;background:rgba({r},{g},{b},{a / 255:.2f});'
        f'border:1px solid #C9D3DC"></span>{escape(label)}</span>'
        for (r, g, b, a), label in entries)
    st.html(f'<div style="display:flex;flex-wrap:wrap">{swatches}</div>')


def neighborhood_map(rows, metric="on_time", selected=""):
    """Neighborhoods filled by one metric, hover for every figure, outline for the selected neighborhood."""
    shapes = {feature["properties"]["neighborhood_group"] for feature in boundaries()["features"]}
    colors, legend = area_colors([row for row in rows if row["name"] in shapes], metric)  # legend: drawn areas only
    by_name = {row["name"]: row for row in rows}
    features, drawn = [], set()
    for feature in boundaries()["features"]:
        name = feature["properties"]["neighborhood_group"]
        row = by_name.get(name, {})
        drawn.add(name)
        features.append({"type": "Feature", "geometry": feature["geometry"], "properties": {
            "name": name, "fill": colors.get(name, NO_DATA[0]),
            **{key: _text(key, row.get(key)) for key in METRICS},
            "note": "" if metric != "on_time" or colors.get(name) != NO_DATA[0] else " (not rated)"}})
    layers = [pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": features}, pickable=True,
                        auto_highlight=True, highlight_color=[255, 255, 255, 90],
                        get_fill_color="properties.fill", get_line_color=[255, 255, 255],
                        line_width_min_pixels=1)]
    chosen = [f for f in features if f["properties"]["name"] == selected]
    if chosen:
        layers.append(pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": chosen}, filled=False,
                                get_line_color=[9, 31, 47], line_width_min_pixels=3))
    tooltip = {"html": "<b>{name}</b><br/>Closed on time: {on_time}{note}<br/>Requests: {requests}"
                       "<br/>Open past target: {open_past_target}<br/>Median hours: {median_hours}",
               "style": {"backgroundColor": "#091F2F", "color": "white", "fontSize": "13px"}}
    deck = pdk.Deck(layers=layers, map_provider="carto", map_style="light", tooltip=tooltip,
                    initial_view_state=pdk.ViewState(latitude=42.312, longitude=-71.088, zoom=10.05))
    st.pydeck_chart(deck, height=420)
    _legend(legend)
    notes = []
    if metric == "on_time":
        notes.append(f"Grey = fewer than {MIN_RATED_AREA:,} closed requests with a target date, too few to rate.")
    else:
        notes.append("Darker = higher. Each shade holds about the same number of neighborhoods.")
    missing = sorted(name for name in by_name if name not in drawn)
    if missing:
        notes.append(f"No boundary available: {', '.join(missing)} (figures in the tables above).")
    if selected:
        notes.append(f"{selected} is outlined.")
    st.caption(" ".join(notes) + " Hover a neighborhood for all four figures.")


# ---- Neighborhoods: where inside one neighborhood service is slow (hotspots) -------------------------
HOT_METRICS = {"late": "% closed late", "backlog": "Open past target"}
MIN_RATED_CELL = 20  # squares with fewer closed requests with a target date are too noisy to color
LATE_TARGET = 1 - 0.80  # the 80% on-time target means up to 20% closed late; the scale is centered there
# Smooth blue -> light -> red; the light middle keeps in-between values from looking purple.
RAMP = [(0.0, (24, 113, 189)), (0.5, (241, 238, 230)), (1.0, (217, 48, 37))]


def ramp_color(t, alpha=200):
    """Color for t between 0 (blue) and 1 (red), passing through a light middle."""
    t = min(max(t, 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(RAMP, RAMP[1:]):
        if t <= t1:
            k = (t - t0) / (t1 - t0)
            return [round(a + (b - a) * k) for a, b in zip(c0, c1)] + [alpha]
    return list(RAMP[-1][1]) + [alpha]


def _trim(square, boundary):
    """The parts of a square inside the neighborhood boundary, as lists of [lon, lat] rings."""
    if boundary is None:
        return [square]
    part = box(square[0][0], square[0][1], square[2][0], square[2][1]).intersection(boundary)
    return [[list(xy) for xy in poly.exterior.coords] for poly in getattr(part, "geoms", [part])
            if poly.geom_type == "Polygon" and not poly.is_empty]


def hotspot_cells(rows, metric, cell, boundary=None):
    """Squares to draw for one metric (hidden squares left out) and the legend's low/middle/high labels.

    With a boundary (a shapely geometry), squares are trimmed to it, so no square spills past the outline.
    """
    if metric == "late":
        shown = [r for r in rows if (r.get("rated") or 0) >= MIN_RATED_CELL]
        value = lambda r: (r.get("closed_late") or 0) / r["rated"]
        scale = lambda v: v / (2 * LATE_TARGET)  # 0% blue, 20% light, 40% or more red
        labels = ("0% late", f"{LATE_TARGET:.0%} (target)", f"{2 * LATE_TARGET:.0%}+ late")
    else:
        shown = [r for r in rows if (r.get("open_past_target") or 0) > 0]
        counts = sorted(r["open_past_target"] for r in shown)
        top = counts[int(0.95 * (len(counts) - 1))] if counts else 1  # 95th percentile, so one outlier can't wash out the rest
        value = lambda r: r["open_past_target"]
        scale = lambda v: (v - 1) / max(top - 1, 1)
        labels = ("1", f"{(top + 1) // 2:,}", f"{top:,}+")
    half_lat, half_lon = cell / 2, cell * 1.35 / 2
    squares = []
    for r in shown:
        v = value(r)
        late = (r.get("closed_late") or 0) / r["rated"] if r.get("rated") else None
        square = [[r["lon"] - half_lon, r["lat"] - half_lat], [r["lon"] + half_lon, r["lat"] - half_lat],
                  [r["lon"] + half_lon, r["lat"] + half_lat], [r["lon"] - half_lon, r["lat"] + half_lat]]
        figures = {"fill": ramp_color(scale(v)), "requests": f"{r['requests']:,}",
                   "late": f"{late:.0%} of {r['rated']:,}" if late is not None else "—",
                   "backlog": f"{r.get('open_past_target') or 0:,}"}
        squares.extend({"polygon": piece, **figures} for piece in _trim(square, boundary))
    return squares, labels


def _view(points):
    """Center and zoom that fit the given [lon, lat] points in a map about 520 x 400 pixels."""
    import math
    lons, lats = [p[0] for p in points], [p[1] for p in points]
    span_lon, span_lat = max(max(lons) - min(lons), 0.005), max(max(lats) - min(lats), 0.005)
    zoom = min(math.log2(520 * 360 / (512 * span_lon)), math.log2(400 * 360 / (512 * span_lat * 1.35)))
    return pdk.ViewState(latitude=(min(lats) + max(lats)) / 2, longitude=(min(lons) + max(lons)) / 2,
                         zoom=min(max(zoom - 0.15, 10), 15))


def _outline_points(geometry):
    rings = geometry["coordinates"] if geometry["type"] == "Polygon" else [r for poly in geometry["coordinates"] for r in poly]
    return [point for ring in rings for point in ring]


def hotspot_map(rows, name, metric="late", cell=0.002):
    """Equal squares inside one neighborhood, colored blue (on time) to red (late), with its outline."""
    outline = next((f for f in boundaries()["features"] if f["properties"]["neighborhood_group"] == name), None)
    squares, labels = hotspot_cells(rows, metric, cell, shape(outline["geometry"]).buffer(0) if outline else None)
    layers = [pdk.Layer("PolygonLayer", squares, get_polygon="polygon", get_fill_color="fill", pickable=True,
                        auto_highlight=True, highlight_color=[255, 255, 255, 90], get_line_color=[255, 255, 255, 160],
                        line_width_min_pixels=0.5)]
    if outline:
        layers.append(pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": [outline]}, filled=False,
                                get_line_color=[9, 31, 47], line_width_min_pixels=2))
    points = _outline_points(outline["geometry"]) if outline else [p for s in squares for p in s["polygon"]]
    if not points:
        st.info(f"No requests with a location match {name}.")
        return
    tooltip = {"html": "Requests: {requests}<br/>Closed late: {late}<br/>Open past target: {backlog}",
               "style": {"backgroundColor": "#091F2F", "color": "white", "fontSize": "13px"}}
    st.pydeck_chart(pdk.Deck(layers=layers, map_provider="carto", map_style="light", tooltip=tooltip,
                             initial_view_state=_view(points)), height=460)
    low, middle, high = labels
    st.html('<div style="max-width:420px">'
            '<div style="height:12px;border-radius:6px;background:linear-gradient(to right,'
            f'rgb{RAMP[0][1]},rgb{RAMP[1][1]},rgb{RAMP[2][1]})"></div>'
            '<div style="display:flex;justify-content:space-between;font-size:0.85rem;margin-top:4px">'
            f'<span>{escape(low)}</span><span>{escape(middle)}</span><span>{escape(high)}</span></div></div>')
    unlocated = int((rows[0].get("unlocated") or 0) if rows else 0)
    if metric == "late":
        rule = f"Share of closed requests (with a target date) that closed late. Squares with fewer than {MIN_RATED_CELL} are hidden."
    else:
        rule = "Requests still open past their target date. Squares with none are hidden."
    where = "" if outline else " No boundary available for this neighborhood, so no outline is drawn."
    trimmed = " Squares are trimmed at the neighborhood boundary." if outline else ""
    st.caption(f"Each square is about {round(cell * 111_000, -1):.0f} m across.{trimmed} {rule} "
               f"{unlocated:,} requests without a usable location are not shown.{where} Hover a square for its figures.")
