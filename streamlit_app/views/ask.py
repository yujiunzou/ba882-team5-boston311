"""Ask Boston 311 page: approved Round 3 Option B layout (context on the left, conversation on the right).

The assistant itself is Rita's: services.assistant.question_plan lets Gemini choose one approved read-only
query, services.data.aggregate runs it, and Gemini summarizes the same evidence with the same task as
views/assistant.py. This page only changes how the question, answer and evidence are laid out. Each answer
is stored in the session, so redrawing the page never calls Gemini or BigQuery again.
No neighborhood filter here by design. The Try one examples use their known plans (the same plans Gemini
chooses for them), so they skip one Gemini call and still show their data when Gemini is busy.
"""
from html import escape

import pandas as pd
import streamlit as st

from services.assistant import RETRY_LATER, question_plan
from services.data import GROUPS
from services.prediction import is_stale
from services.settings import ServiceError
from views import ui
from views.shared import services

# Rita's out-of-scope replies (services/assistant.py). Only these get the "try Explore" hint; any other
# error, such as Gemini being busy, is shown as a warning so a supported question is never called out of scope.
SCOPE_MESSAGES = {
    "Ask about the current open or overdue backlog by department, neighborhood or service type.",
    "The question did not map to a supported read-only backlog query.",
    "Enter a question of 1 to 500 characters.",
}

TRY_ONE = [
    "Which neighborhoods have the most overdue open requests?",
    "Which departments have the most open requests?",
    "Which service types are most overdue right now?",
]
# Known plans for the Try one examples: exactly what Gemini's planner returns for them (verified with
# gemini-3.5-flash-lite and gemini-3.8-flash), so these clicks need no planning call. Typed questions,
# even identical ones, are still planned by Gemini.
KNOWN_PLANS = {
    TRY_ONE[0]: ("neighborhood", "overdue"),
    TRY_ONE[1]: ("department", "open"),
    TRY_ONE[2]: ("service_type", "overdue"),
}
NEIGHBORHOOD_BASIS = "Neighborhoods are assigned by request location using the City of Boston's neighborhood boundaries."
HISTORY = "ask_history"
GROUP_LABEL = {"department": "Department", "neighborhood": "Neighborhood", "service_type": "Service type"}
TASK = ("Answer the selected backlog breakdown using these counts. Mention ties and exclusions when present. "
        "The rows contain only the top groups and open requests with fresh load timestamps.")


def _answer(settings, llm, question, example=False):
    """Run Rita's flow once and keep the result, so redrawing the page never calls Gemini again."""
    try:
        if example:
            group, metric = KNOWN_PLANS[question]
        else:
            group, metric = question_plan(question, llm, settings.mode == "demo")
        data, _, _ = services(settings)
        rows = data.aggregate(group, metric)
    except ServiceError as exc:
        return {"question": question, "error": str(exc)}
    evidence = [{key: row[key] for key in ("group_name", "open_requests", "overdue_open_requests")}
                for row in rows if row["group_name"] is not None]
    entry = {"question": question, "group": group, "metric": metric, "evidence": evidence, "example": example,
             "excluded": rows[0]["excluded_for_freshness"] if rows else 0,
             "unassigned": (rows[0].get("unassigned_open_requests") or 0) if rows and group == "neighborhood" else 0,
             "loaded": rows[0]["source_loaded_at"] if rows else None}
    if not evidence:
        entry["text"] = None
    elif settings.provider == "off":
        entry["text"], entry["source"] = None, "AI generation is disabled."
    elif settings.mode == "demo":
        top = evidence[0]
        count = top["overdue_open_requests" if metric == "overdue" else "open_requests"]
        entry["text"], entry["source"] = (f"The leading group in this demo table is {top['group_name']} with "
                                          f"{count} {metric} requests."), "Answer · sample response (demo mode)"
    else:
        facts = {"group": group, "metric": metric, "rows": evidence, "excluded_for_freshness": entry["excluded"]}
        if group == "neighborhood":
            facts.update(neighborhood_basis=NEIGHBORHOOD_BASIS,
                         open_requests_without_a_usable_location=entry["unassigned"])
        try:
            entry["text"] = llm.generate(TASK, facts)
            used = getattr(llm, "last_model", None)
            backup = isinstance(used, str) and used != settings.llm_model
            entry["source"] = ("Answer · written by Gemini (backup model, the main model was busy) from the data below"
                               if backup else "Answer · written by Gemini from the data below")
        except ServiceError as exc:
            entry["text"], entry["warning"] = None, str(exc)
    return entry


def evidence_table(frame, label, measure):
    """The design's light table: group, Open, Overdue (numbers right-aligned, the measured column in bold)."""
    head = (f'<tr><th>{escape(label)}</th><th class="num">Open</th><th class="num">Overdue</th></tr>')
    rows = []
    for record in frame.to_dict("records"):
        cells = [f"<td>{escape(str(record[label]))}</td>"]
        for column in ("Open", "Overdue"):
            value = f"{int(record[column]):,}"
            cells.append(f'<td class="num">{f"<strong>{value}</strong>" if column == measure else value}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="b311-table-wrap"><table class="b311-table"><thead>{head}</thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _bars(frame, label, measure):
    """Blue bar list beside the table, as in the design: name, bar sized to the largest value, count."""
    top = max(int(frame[measure].max()), 1)
    st.html(f'<div class="b311-label" style="color:{ui.INK};text-transform:none;letter-spacing:0;font-size:14px">'
            f'{"Overdue open requests" if measure == "Overdue" else "Open requests"}</div>')
    ui.bar_rows([(record[label], int(record[measure]) / top, f"{int(record[measure]):,}", ui.BLUE)
                 for record in frame.to_dict("records")])


def _loaded_text(loaded):
    try:
        return f"{loaded:%b %d, %Y}"
    except (TypeError, ValueError):
        return str(loaded)


def _show(entry, settings, index=0):
    st.html(f'<div class="b311-ask">{escape(entry["question"])}</div>')
    avatar, reply = st.columns([1, 14], gap="small")
    with avatar:
        st.html('<div class="b311-avatar">311</div>')
    with reply:
        if "error" in entry:
            if entry["error"] in SCOPE_MESSAGES:
                st.markdown(entry["error"])
                st.caption("For past months and trends, try Explore.")
            else:
                st.warning(f"{entry['error']} Try again in a minute." if entry["error"] in RETRY_LATER
                           else entry["error"])
            return
        if not entry["evidence"]:
            st.info("No fresh open requests were available for this query.")
            return
        if entry.get("text"):
            with st.container(key=f"b311answer_{index}"):
                st.caption(entry["source"])
                st.markdown(entry["text"])
        elif entry.get("warning"):
            st.warning(entry["warning"])
        label = GROUP_LABEL[entry["group"]]
        measure = "Overdue" if entry["metric"] == "overdue" else "Open"
        with ui.card(f"evidence_{index}", top=True):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                st.html('<div class="b311-evidence-title">The data behind this answer</div>')
                st.space("stretch")
                st.caption(f"BigQuery · fct_service_requests · loaded {_loaded_text(entry['loaded'])}")
            if entry["excluded"]:
                st.warning(f"Excluded {entry['excluded']} open records with stale or missing load times.")
            if entry.get("unassigned"):
                st.caption(f"{entry['unassigned']:,} open requests have no usable location, so they are not "
                           "assigned to a neighborhood and are not counted above.")
            if is_stale(entry["loaded"], settings.freshness_hours):
                st.warning("The latest load timestamp is stale or missing.")
            frame = pd.DataFrame(entry["evidence"]).rename(columns={
                "group_name": label, "open_requests": "Open", "overdue_open_requests": "Overdue"})
            table, bars = st.columns([1.25, 1], gap="medium")
            with table:
                st.html(evidence_table(frame, label, measure))
            with bars:
                _bars(frame, label, measure)
        with st.expander("How this was answered"):
            how = ("This is a Try one example, so the app used its known plan" if entry.get("example")
                   else "Gemini read the question and chose")
            st.markdown(f"{how}: group by **{label.lower()}**, measure **{entry['metric']}**.")
            if entry["group"] == "neighborhood":
                st.markdown(NEIGHBORHOOD_BASIS + " Only the 17 neighborhoods with a City boundary are listed.")
            st.markdown("The app ran a fixed, read-only query (SELECT only, 1 GB limit). Gemini never writes SQL.")
            st.markdown("Gemini summarized only the rows shown above.")
            st.code(f"SELECT {GROUPS[entry['group']]}, COUNT(*) AS open_requests,\n"
                    "       COUNTIF(target_close_at < now) AS overdue_open_requests\n"
                    "FROM fct_service_requests\nWHERE is_status_current AND NOT is_closed\n"
                    f"GROUP BY {GROUPS[entry['group']]}\nORDER BY "
                    f"{'overdue_open_requests' if entry['metric'] == 'overdue' else 'open_requests'} DESC LIMIT 10",
                    language="sql")


CSS = """<style>
.st-key-b311_try button { width: 100%; justify-content: flex-start; text-align: left; min-height: 44px;
  border: 1px solid #9CC3E6 !important; background: #FFFFFF; border-radius: 12px; color: #0C2639; }
.st-key-b311_try button p { text-align: left; }
.st-key-b311_can { background: #F2F7FC; border-radius: 16px; padding: 16px; }
.st-key-b311_side h1 { font-size: 2rem !important; }
.st-key-b311_side .b311-purpose { font-size: 1rem; }
.b311-label { font: 700 12px Montserrat, Arial, sans-serif; letter-spacing: 0.08em; text-transform: uppercase;
  color: #58585B; margin-top: 8px; }
.b311-avatar { width: 34px; height: 34px; border-radius: 999px; background: #091F2F; color: #FFFFFF;
  display: flex; align-items: center; justify-content: center; font: 800 11px Montserrat, Arial, sans-serif; }
[class*="st-key-b311answer_"] { background: #F7F9FB; border-radius: 4px 16px 16px 16px; padding: 14px 16px; gap: 6px; }
[class*="st-key-b311answer_"] [data-testid="stCaptionContainer"] p { font: 700 12px Montserrat, Arial, sans-serif;
  letter-spacing: 0.08em; text-transform: uppercase; color: #58585B; }
[class*="st-key-b311answer_"] [data-testid="stMarkdownContainer"] p { font-size: 17px; line-height: 1.55; }
[class*="st-key-b311cardtop_evidence"] { padding: 18px; gap: 14px; }
.b311-evidence-title { font: 700 16px Montserrat, Arial, sans-serif; color: #0C2639; }
.st-key-b311_chat [data-testid="stExpander"] details { background: #F7F9FB; border: 0; border-radius: 10px; }
.st-key-b311_chat .b311-bar { min-width: 3px; }
.b311-ask { margin-left: auto; max-width: 80%; width: fit-content; background: #1871BD; color: #FFFFFF;
  border-radius: 16px 16px 4px 16px; padding: 12px 16px; font-size: 17px; }
</style>"""


def render(settings):
    ui.apply_styles()
    st.html(CSS)
    _, _, llm = services(settings)
    history = st.session_state.setdefault(HISTORY, [])

    side, chat = st.columns([1, 2.4], gap="large")
    with side, st.container(key="b311_side"):
        ui.page_intro(
            "Ask Boston 311 · AI",
            "Ask a question",
            "Ask about today's open and overdue requests in plain language. The AI picks a safe, read-only "
            "query, runs it on our data, and explains the result.",
        )
        if settings.mode == "demo":
            st.caption("Sample data: answers here use example records, not live 311 data.")
        st.html('<div class="b311-label">Try one</div>')
        with st.container(key="b311_try"):
            for index, question in enumerate(TRY_ONE):
                if st.button(question, key=f"try_{index}"):
                    history.append(_answer(settings, llm, question, example=True))
        with st.container(key="b311_can"):
            st.markdown("**What it can answer**  \nCurrent open or overdue counts by department, neighborhood "
                        "or service type.")
            st.markdown("**Not yet**")
            st.caption("Past trends, resolution times, single requests, forecasts, \"why\" questions.")
    with chat, st.container(key="b311_chat"):
        question = None
        conversation = st.container()
        question = st.chat_input("Ask a question", max_chars=500)
        if question:
            with st.spinner("Looking up backlog evidence…"):
                history.append(_answer(settings, llm, question))
        with conversation:
            if not history:
                st.info("Ask a question below, or pick one from Try one.")
            for index, entry in enumerate(history):
                _show(entry, settings, index)
