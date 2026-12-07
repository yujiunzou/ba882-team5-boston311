"""Request maps shared by Explore (citywide) and Neighborhoods (one neighborhood).

Both draw services/analytics.py map_cells(): requests grouped in BigQuery into small squares, so the
browser gets a few thousand dots at most. st.map ships with Streamlit, so there is no extra dependency.
"""
import pandas as pd
import streamlit as st

TARGET = 0.80  # the app-wide "below target" rule: red below 80% closed on time
MIN_RATED = 10  # squares with fewer closed requests with a target date are grey: too few to judge
BLUE, RED, GREY = "#1871BDB3", "#FB4D42CC", "#9AA5AE99"


def dot_color(on_time, rated):
    if on_time is None or pd.isna(on_time) or (rated or 0) < MIN_RATED:
        return GREY
    return RED if on_time < TARGET else BLUE


def request_map(rows, cell_meters):
    """Dots sized by request count and colored by on-time rate, with a short legend underneath."""
    frame = pd.DataFrame(rows, columns=["lat", "lon", "requests", "on_time", "rated", "unlocated"])
    if frame.empty:
        st.info("No requests with a location match this selection.")
        return
    largest = frame["requests"].max()
    frame["size"] = cell_meters * (0.15 + 0.4 * (frame["requests"] / largest) ** 0.5)
    frame["color"] = [dot_color(rate, rated) for rate, rated in zip(frame["on_time"], frame["rated"])]
    st.map(frame, latitude="lat", longitude="lon", size="size", color="color", height=380)
    unlocated = int(frame["unlocated"].iloc[0] or 0)
    st.caption(f"Each dot groups requests within about {cell_meters} m; bigger dots have more requests. "
               "Red = below 80% closed on time, blue = 80% or more, grey = too few closed requests to judge. "
               f"{unlocated:,} requests without a usable location are not shown.")
