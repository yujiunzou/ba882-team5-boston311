import streamlit as st

from services.prediction import BATCH_LIMIT, rank_predictions
from services.settings import ServiceError
from views.shared import narrative, services


def render(settings):
    st.title("Priority and Resource Planning")
    st.write("Rank a bounded set of eligible open requests with the nearest target deadlines.")
    data, predictor, llm = services(settings)
    with st.form("planning"):
        first, second = st.columns(2)
        limit = first.number_input("Candidate limit", 1, BATCH_LIMIT, 10)
        top_k = second.number_input("Top K", 1, BATCH_LIMIT, 5)
        department = st.text_input("Department (optional exact name)", max_chars=120).strip()
        submit = st.form_submit_button("Rank candidates", type="primary")
    if not submit:
        return
    if top_k > limit:
        st.error("Top K must be within the candidate limit.")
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
            "Department": row["department_name"], "Neighborhood": row["neighborhood_group"],
            "Service type": row["service_type_std"], "Target close": str(row["target_close_at"]),
        })
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"Score": st.column_config.NumberColumn(format="percent")})
    st.caption("Live target deadlines are Boston local time. Ranking covers only the scored candidate set.")
    st.subheader("Resource review")
    narrative(
        settings, llm,
        "Suggest two practical triage checks for the departments in this scored subset. Consider the target "
        "deadlines and explain that queue capacity, crew availability and work duration need confirmation.",
        {"ranked_requests": [{key: value for key, value in row.items() if key != "Request"} for row in rows],
         "selected": len(candidates), "excluded": len(failures)},
        "Start with the highest-ranked requests and verify their deadlines with the owning teams. "
        "Check crew availability and work duration before changing assignments.",
    )
