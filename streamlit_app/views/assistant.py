import streamlit as st

from services.assistant import question_plan
from services.prediction import is_stale
from services.settings import ServiceError
from views.shared import narrative, services


def render(settings):
    st.title("AI Assistant")
    st.write("Ask about the current open or overdue backlog by department, neighborhood, or service type.")
    data, _, llm = services(settings)
    with st.form("assistant"):
        question = st.text_input("Question", max_chars=500,
                                 placeholder="Which departments have the most overdue open requests?")
        submit = st.form_submit_button("Ask assistant", type="primary")
    if not submit:
        return
    with st.spinner("Looking up backlog evidence…"):
        try:
            group, metric = question_plan(question, llm, settings.mode == "demo")
            rows = data.aggregate(group, metric)
        except ServiceError as exc:
            st.error(str(exc))
            return
    evidence = [{key: row[key] for key in ("group_name", "open_requests", "overdue_open_requests")}
                for row in rows if row["group_name"] is not None]
    if rows and rows[0]["excluded_for_freshness"]:
        st.warning(f"Excluded {rows[0]['excluded_for_freshness']} open records with stale or missing load times.")
    if not evidence:
        st.info("No fresh open requests were available for this query.")
        return
    loaded = rows[0]["source_loaded_at"]
    if is_stale(loaded, settings.freshness_hours):
        st.warning("The latest load timestamp is stale or missing.")
    st.caption(f"Top groups by {metric} backlog · Grouped by {group.replace('_', ' ')} · Latest load {loaded}")
    st.dataframe(evidence, hide_index=True, width="stretch")
    count = evidence[0]["overdue_open_requests" if metric == "overdue" else "open_requests"]
    narrative(
        settings, llm,
        "Answer the selected backlog breakdown using these counts. Mention ties and exclusions when present. "
        "The rows contain only the top groups and open requests with fresh load timestamps.",
        {"group": group, "metric": metric, "rows": evidence,
         "excluded_for_freshness": rows[0]["excluded_for_freshness"]},
        f"The leading group in this demo table is {evidence[0]['group_name']} with {count} {metric} requests."
        if count else "None of the displayed demo groups have overdue open requests.",
    )
