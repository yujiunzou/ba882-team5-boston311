from html import escape

import streamlit as st

from services.prediction import BATCH_LIMIT, rank_predictions
from services.settings import ServiceError
from views import ui
from views.shared import narrative_parts, services

ALL_DEPARTMENTS = "All departments"
# Same instructions and evidence as before; only the layout of the reply changed (design: "Suggested review").
REVIEW_TASK = ("Suggest two practical triage checks for the departments in this scored subset. Consider the target "
               "deadlines and explain that queue capacity, crew availability and work duration need confirmation.")
REVIEW_DEMO = ("Start with the highest-ranked requests and verify their deadlines with the owning teams. "
               "Check crew availability and work duration before changing assignments.")
LEVEL_STYLE = {"High": ("#FDE2DF", "#9E1C14"), "Low": (ui.TINT, ui.INK)}


def target_text(value):
    """'Dec 7, 8:14 AM' for a target close time; the original text if it is not a date."""
    try:
        return f"{value:%b} {value.day}, {value:%I:%M %p}".replace(", 0", ", ")
    except (TypeError, ValueError):
        return str(value)


def score_cell(score, level):
    """Design risk-score cell: a thin bar (dark when High, light when Low) and the score from 0 to 1."""
    color = ui.NAVY if level == "High" else ui.LIGHT_BLUE
    return (f'<div style="display:flex;align-items:center;gap:8px"><div style="flex:1;min-width:60px;height:8px;'
            f'background:#EEF1F4;border-radius:4px"><div style="height:8px;width:{max(0, min(1, score)) * 100:.1f}%;'
            f'background:{color};border-radius:4px"></div></div><span>{score:.2f}</span></div>')


def level_pill(level):
    background, color = LEVEL_STYLE.get(level, (ui.TINT, ui.INK))
    return (f'<span style="background:{background};color:{color};border-radius:999px;padding:3px 10px;'
            f'font-weight:700">{escape(level)}</span>')


def ranking_table(ranked, by_key):
    """The design's ranking table (Rank, Request, Risk score, Level, Service, Neighborhood, Department, Target close)."""
    head = "".join(f"<th>{name}</th>" for name in
                   ("Rank", "Request", "Risk score", "Level", "Service", "Neighborhood", "Department", "Target close"))
    body = []
    for index, prediction in enumerate(ranked, start=1):
        row = by_key[prediction.key]
        cells = [str(index), f"<strong>{escape(prediction.key)}</strong>", score_cell(prediction.score, prediction.level),
                 level_pill(prediction.level), escape(str(row["service_type_std"])), escape(str(row["neighborhood_geo"])),
                 escape(str(row["department_name"])), escape(target_text(row["target_close_at"]))]
        body.append("<tr>" + "".join(f'<td{" style=\"width:220px\"" if i == 2 else ""}>{cell}</td>'
                                     for i, cell in enumerate(cells)) + "</tr>")
    return (f'<div class="b311-table-wrap" style="border:1px solid {ui.BORDER};border-radius:16px">'
            f'<table class="b311-table" style="min-width:820px"><thead><tr style="background:#F7F9FB">{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def render(settings, departments=None):
    data, predictor, llm = services(settings)
    with st.container(key="b311panel_rank"), st.form("planning", border=False):
        department_col, limit_col, top_col, button_col = st.columns([1.2, 1, 1, 1], vertical_alignment="bottom")
        with department_col:
            if departments:
                picked = st.selectbox("Department", [ALL_DEPARTMENTS, *departments])
                department = "" if picked == ALL_DEPARTMENTS else picked
            else:
                department = st.text_input("Department (exact name)", max_chars=120).strip()
        limit = limit_col.number_input("Requests to score", 1, BATCH_LIMIT, 10,
                                       help="Eligible open requests with the nearest target dates are scored.")
        top_k = top_col.number_input("Show top", 1, BATCH_LIMIT, 5)
        submit = button_col.form_submit_button("Rank requests", type="primary", width="stretch")
    if not submit:
        return
    if top_k > limit:
        st.error("Show top must be within the number of requests to score.")
        return
    with st.spinner("Loading candidates and scoring requests…"):
        try:
            candidates = data.candidates(limit, department)
            by_key = {row["service_request_key"]: row for row in candidates}
            if len(by_key) != len(candidates):
                raise ServiceError("Duplicate request keys in the development mart. Check the data before ranking.")
            ranked, failures = rank_predictions(predictor, by_key, top_k, settings.freshness_hours)
        except ServiceError as exc:
            st.error(str(exc))
            return
    if failures:
        st.warning(f"Excluded {len(failures)} of {len(candidates)} candidates.")
        with st.expander("Excluded requests"):
            st.dataframe([{"Request": key, "Reason": reason} for key, reason in failures.items()], hide_index=True)
    if not ranked:
        st.info("No fresh, eligible predictions are available for this selection.")
        return
    st.caption(f"Model {ranked[0].version} · {len(candidates) - len(failures)} scored of {len(candidates)} selected")
    rows = []
    for index, prediction in enumerate(ranked, start=1):
        row = by_key[prediction.key]
        rows.append({
            "Rank": index, "Request": prediction.key, "Score": prediction.score,
            "Department": row["department_name"], "Neighborhood": row["neighborhood_geo"],
            "Service type": row["service_type_std"], "Target close": str(row["target_close_at"]),
        })
    st.html(ranking_table(ranked, by_key))
    threshold = ranked[0].threshold
    rule = f" High = score at or above the model's registered threshold ({threshold:.2f})." if threshold is not None else ""
    ui.note(f"Target close times are Boston local time.{rule} Ranking covers only the requests scored, not the whole city.")
    source, text, warning = narrative_parts(
        settings, llm, REVIEW_TASK,
        {"ranked_requests": [{key: value for key, value in row.items() if key != "Request"} for row in rows],
         "selected": len(candidates), "excluded": len(failures)},
        REVIEW_DEMO,
    )
    origin = "Gemini, from the table above only" if source.startswith("Gemini") else source
    with st.container(key="b311grey_review"):
        st.html(f'<div><strong>Suggested review</strong> <span style="color:{ui.MUTED}">· {escape(origin)}</span></div>')
        if text:
            st.html(f'<div style="font-size:16px;line-height:1.55;white-space:pre-wrap">{escape(text)}</div>')
        elif warning:
            st.warning(warning)
