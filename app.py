"""Air Refund AI. Run with: streamlit run app.py"""
import os

import streamlit as st
from dotenv import load_dotenv

from air_refund.graph import answer_question, build_graph, extract_facts
from air_refund.guardrails import BlockedInput
from air_refund.llm import GroqLLM
from air_refund.models import FlightFacts
from air_refund.rag import build_index

load_dotenv()
st.set_page_config(page_title="Air Refund AI", page_icon=":material/flight:", layout="centered")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #f6f8fb; }
[data-testid="stMainBlockContainer"] { max-width: 860px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stHeader"] { background: rgba(246, 248, 251, 0.92); }
h1 { color: #102a43; letter-spacing: -0.02em; }
h2, h3 { color: #243b53; }
[data-testid="stCaptionContainer"] { color: #627d98; }
[data-testid="stTab"] { font-size: 1rem; font-weight: 700; }
div[data-testid="stButton"] button { border-radius: 10px; min-height: 44px; }
[data-testid="stTextArea"] textarea { background: white; border-radius: 12px; }
section[data-testid="stChatMessage"] { border: 1px solid #e4e7eb; border-radius: 14px; background: white; padding: 0.25rem; }
.hero-card {
    background: linear-gradient(135deg, #eff6ff 0%, #ffffff 100%);
    border: 1px solid #d9e7f5;
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1.25rem;
}
.step-label {
    display: inline-block;
    background: #e8f1fb;
    color: #1f4e79;
    border-radius: 999px;
    padding: 0.25rem 0.65rem;
    font-size: 0.78rem;
    font-weight: 800;
    margin-bottom: 0.35rem;
}
</style>
""", unsafe_allow_html=True)

EXAMPLE = ("Delta changed my Atlanta to Seattle flight. I was supposed to land on January 15, 2027 at 1:00 PM, "
           "but now I land at 5:30 PM. They offered me the new time and I said no. "
           "They did not offer a credit, and I did not fly. I paid by credit card on delta.com.")
YES_NO = {True: "Yes", False: "No"}
CHOICES = {
    "event": {"airline_cancelled": "The airline cancelled it", "airline_changed": "The airline changed it",
              "only_renumbered": "Only the flight number changed", "passenger_cancelled": "I cancelled it",
              "no_disruption": "Nothing changed"},
    "trip_type": {"domestic": "Within the U.S.", "international": "To or from the U.S.", "outside_us": "Entirely outside the U.S."},
    "airport_changed": YES_NO, "more_connections": YES_NO, "downgraded": YES_NO, "accessibility_affected": YES_NO,
    "new_flight": {"not_offered": "Not offered", "declined": "Declined", "accepted": "Accepted", "undecided": "Not answered yet"},
    "credit": {"not_offered": "Not offered", "declined": "Declined", "accepted": "Accepted", "undecided": "Not answered yet"},
    "traveled": {"no": "No", "yes": "Yes", "partly": "Part of the trip"},
    "payment": {"credit_card": "Credit card", "other": "Debit card, cash or other"},
    "seller": {"delta": "Delta", "third_party": "Travel site or agency"},
    "within_24h_of_booking": YES_NO, "refundable_ticket": YES_NO,
}
TIMES = ("original_departure", "new_departure", "original_arrival", "new_arrival")
RESULTS = {
    "POTENTIALLY_ELIGIBLE": (st.success, "You may be owed a refund"),
    "NOT_ELIGIBLE_UNDER_CHECKED_RULES": (st.info, "No refund found under the rules checked"),
    "NEED_MORE_INFORMATION": (st.warning, "A few details are missing"),
    "HUMAN_REVIEW_REQUIRED": (st.warning, "A person should review this case"),
}


@st.cache_resource(show_spinner="Loading the policies (the first run downloads a small model)")
def get_index():
    return build_index()


def get_key() -> str:
    try:
        return os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", "")
    except Exception:  # no secrets.toml file
        return ""


def choice(field: str, label: str, **kwargs):
    options = CHOICES[field]
    st.selectbox(label, list(options), format_func=options.get, index=None, key=field, placeholder="Not sure", **kwargs)


def sources(ids: list[str]) -> str:
    chunks = [index.by_id[i] for i in dict.fromkeys(ids)]
    return " · ".join(f"[{c.authority}: {c.title}]({c.url})" for c in chunks)


def shift_text(minutes: int) -> str:
    if minutes == 0:
        return "No change"
    hours, rest = divmod(abs(minutes), 60)
    return f"{hours} h {rest} min {'later' if minutes > 0 else 'earlier'}"


def fill_form():
    """Runs before the page redraws, so it can set the widgets' values."""
    st.session_state.pop("result", None)
    st.session_state.pop("notice", None)
    if not st.session_state.story.strip():
        st.session_state.notice = ("warning", "Describe your flight first, or fill in the form yourself.")
        return
    try:
        facts, masked = extract_facts(llm, st.session_state.story)
    except BlockedInput as error:
        st.session_state.notice = ("warning", str(error))
        return
    except Exception as error:
        st.session_state.notice = ("error", f"Groq could not read that ({type(error).__name__}). Check your key or try again, or fill in the form yourself.")
        return
    for field, value in facts.model_dump().items():
        st.session_state[field] = value
    text = "Form filled in. Please check it, and add anything still blank."
    if masked:
        text += " Personal details were hidden from the AI."
    st.session_state.notice = ("success", text)


def use_example():
    st.session_state.story = EXAMPLE
    fill_form()


key = get_key()
llm = GroqLLM(key) if key else None
index = get_index()

st.title("Air Refund AI")
st.markdown(
    '<div class="hero-card"><b>Check Delta flight refunds in 2 steps</b><br>'
    'Describe what happened, review the flight details, then get an answer with DOT and Delta sources.</div>',
    unsafe_allow_html=True,
)
if not llm:
    st.info("Rules-only mode: you can use the form below. AI descriptions and conversational answers are off until a Groq key is added.")

check_tab, ask_tab = st.tabs(["Check my flight", "Ask about the rules"])

with check_tab:
    if llm:
        with st.container(border=True):
            st.markdown('<span class="step-label">STEP 1 · OPTIONAL</span>', unsafe_allow_html=True)
            st.subheader("Describe what happened")
            st.caption("You can type in plain language and the form will be filled for you. You will review every answer before checking.")
            st.text_area(
                "Your flight story",
                key="story",
                height=120,
                max_chars=2000,
                placeholder="Example: Delta cancelled my flight from Tampa to New York and offered me a flight the next day...",
                on_change=fill_form,
            )
            st.button("Load a sample", on_click=use_example, width="stretch")
            if "notice" in st.session_state:
                kind, text = st.session_state.notice
                getattr(st, kind)(text)

    with st.container(border=True):
        st.markdown('<span class="step-label">STEP 2 · REQUIRED</span>', unsafe_allow_html=True)
        st.subheader("Review your flight details")
        st.caption("Start with what happened and where it happened. Additional questions will appear only when relevant.")
        a, b = st.columns(2)
        with a:
            choice("event", "What happened to the flight?")
        with b:
            choice("trip_type", "Where was the trip?")
        event = st.session_state.event
        shown = {"event", "trip_type"}

        if event == "passenger_cancelled":
            a, b, c = st.columns(3)
            with a:
                choice("within_24h_of_booking", "Within 24 hours of booking?")
            with b:
                choice("refundable_ticket", "Refundable ticket?")
            with c:
                choice("seller", "Where did you buy it?")
            shown |= {"within_24h_of_booking", "refundable_ticket", "seller"}
        elif event in ("airline_cancelled", "airline_changed", "only_renumbered"):
            if event != "airline_cancelled":
                st.caption("Use the local time at each airport.")
                a, b = st.columns(2)
                a.datetime_input("Original departure", value=None, key="original_departure")
                b.datetime_input("New departure", value=None, key="new_departure")
                a.datetime_input("Original arrival", value=None, key="original_arrival")
                b.datetime_input("New arrival", value=None, key="new_arrival")
                a, b = st.columns(2)
                with a:
                    choice("airport_changed", "Different airport?")
                    choice("downgraded", "Moved to a lower cabin?")
                with b:
                    choice("more_connections", "More connections?")
                    choice("accessibility_affected", "Lost an accessibility feature you need?")
                shown |= {*TIMES, "airport_changed", "downgraded", "more_connections", "accessibility_affected"}
            a, b = st.columns(2)
            with a:
                choice("new_flight", "New flight or new times")
                choice("traveled", "Did you travel?")
                choice("seller", "Where did you buy it?")
            with b:
                choice("credit", "Travel credit or voucher")
                choice("payment", "How did you pay?")
            shown |= {"new_flight", "traveled", "seller", "credit", "payment"}

        # Only what is on screen counts, so an answer hidden by a later choice cannot affect the result.
        facts = FlightFacts(**{f: st.session_state.get(f) for f in shown})

        st.markdown("---")
        check_clicked = st.button("Check my refund", type="primary", width="stretch")
        if check_clicked:
            with st.spinner("Checking the rules…"):
                st.session_state.result = build_graph(llm, index).invoke(
                    {"facts": facts, "message": st.session_state.get("story", "") if llm else ""})
                st.session_state.result_facts = facts

    result = st.session_state.get("result")
    if result and st.session_state.result_facts != facts:
        st.caption("You changed the details. Check again to update the result.")
    elif result and result.get("blocked"):
        st.warning(result["blocked"])
    elif result:
        verdict, explanation = result["assessment"], result["explanation"]
        box, title = RESULTS[verdict.status]
        st.divider()
        box(f"**{title}**\n\n{explanation.summary}")
        shifts = [("Departure", verdict.departure_shift_minutes), ("Arrival", verdict.arrival_shift_minutes)]
        shifts = [(n, m) for n, m in shifts if m is not None]
        if shifts:
            for column, (name, minutes) in zip(st.columns(2), shifts):
                column.metric(name, shift_text(minutes))
        if verdict.missing:
            st.markdown("**Please add**\n" + "\n".join(f"- {m}" for m in verdict.missing))
        else:
            st.markdown("**Why**")
            for point in explanation.points:
                st.markdown(f"- {point.text}")
        if verdict.next_steps:
            st.markdown("**What to do next**\n" + "\n".join(f"- {s}" for s in verdict.next_steps))
        source_ids = list(dict.fromkeys(
            source_id
            for point in explanation.points
            for source_id in point.source_ids
        ))
        if not source_ids:
            source_ids = verdict.source_ids()
        if source_ids:
            st.markdown("**Sources**")
            dot_sources = [index.by_id[i] for i in source_ids if i in index.by_id and index.by_id[i].authority == "DOT"]
            delta_sources = [index.by_id[i] for i in source_ids if i in index.by_id and index.by_id[i].authority == "Delta"]
            for authority, authority_sources in (("DOT", dot_sources), ("Delta", delta_sources)):
                if authority_sources:
                    st.markdown(f"*{authority}*")
                    for chunk in authority_sources:
                        st.markdown(f"- [{chunk.title}]({chunk.url})")
        with st.expander("How this was decided"):
            for step in result["trace"]:
                st.markdown(f"- {step}")
            st.caption(f"Rules {verdict.rule_version} · Search: {index.mode} · Explanation: "
                       + ("AI, checked against the sources" if result["explained_by"] == "llm" else "standard text"))
        st.caption("This is a preliminary check, not legal advice or a guarantee.")

        st.divider()
        st.subheader("Ask a follow-up")
        if "flight_chat_history" not in st.session_state:
            st.session_state.flight_chat_history = []

        for message in st.session_state.flight_chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("sources"):
                    st.markdown("**Sources**")
                    for authority in ("DOT", "Delta"):
                        authority_sources = [c for c in message["sources"] if c["authority"] == authority]
                        if authority_sources:
                            st.markdown(f"*{authority}*")
                            for c in authority_sources:
                                st.markdown(f"- [{c['title']}]({c['url']})")

        follow_up = st.chat_input(
            "Ask about this result",
            key="flight_follow_up",
        )
        if follow_up:
            st.session_state.flight_chat_history.append({"role": "user", "content": follow_up})
            if not llm:
                used = index.search(follow_up, k=3)
                answer_text = "Here are the closest DOT and Delta policy sections. Add a Groq key for a conversational answer."
                source_records = [
                    {"authority": c.authority, "title": c.title, "text": c.text, "source": c.source, "url": c.url}
                    for c in used
                ]
            else:
                try:
                    with st.spinner("Checking the rules…"):
                        question_context = (
                            f"The passenger's result is {verdict.status}. "
                            f"{explanation.summary} "
                            f"Follow-up question: {follow_up}"
                        )
                        answer, used = answer_question(
                            llm,
                            index,
                            question_context,
                            st.session_state.flight_chat_history[:-1],
                        )
                    answer_text = answer.answer
                    source_records = [
                        {"authority": c.authority, "title": c.title, "text": c.text, "source": c.source, "url": c.url}
                        for c in used
                    ]
                except BlockedInput as error:
                    answer_text = str(error)
                    source_records = []
                except Exception as error:
                    answer_text = f"Groq did not respond ({type(error).__name__}). Please try again."
                    source_records = []

            st.session_state.flight_chat_history.append({
                "role": "assistant",
                "content": answer_text,
                "sources": source_records,
            })
            st.rerun()

with ask_tab:
    with st.container(border=True):
        st.subheader("Ask about DOT and Delta rules")
        st.caption("Ask one question or use this for follow-up questions after a flight check.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                st.markdown("**Sources**")
                for authority in ("DOT", "Delta"):
                    authority_sources = [c for c in message["sources"] if c["authority"] == authority]
                    if authority_sources:
                        st.markdown(f"*{authority}*")
                        for c in authority_sources:
                            with st.expander(c["title"]):
                                st.markdown(c["text"])
                                st.markdown(f"[Official source: {c['source']}]({c['url']})")

    question = st.chat_input("Ask a follow-up, for example: What if I declined the voucher?")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        if not llm:
            used = index.search(question, k=3)
            answer_text = "Here are the closest DOT and Delta policy sections. Add a Groq key to get a direct, conversational answer."
            source_records = [
                {"authority": c.authority, "title": c.title, "text": c.text, "source": c.source, "url": c.url}
                for c in used
            ]
        else:
            try:
                with st.spinner("Reading the policies…"):
                    answer, used = answer_question(llm, index, question, st.session_state.chat_history[:-1])
                answer_text = answer.answer
                source_records = [
                    {"authority": c.authority, "title": c.title, "text": c.text, "source": c.source, "url": c.url}
                    for c in used
                ]
            except BlockedInput as error:
                answer_text = str(error)
                source_records = []
            except Exception as error:
                answer_text = f"Groq did not respond ({type(error).__name__}). Please try again."
                source_records = []

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer_text,
            "sources": source_records,
        })
        with st.chat_message("assistant"):
            st.markdown(answer_text)
            if source_records:
                st.markdown("**Sources**")
                for authority in ("DOT", "Delta"):
                    authority_sources = [c for c in source_records if c["authority"] == authority]
                    if authority_sources:
                        st.markdown(f"*{authority}*")
                        for c in authority_sources:
                            with st.expander(c["title"]):
                                st.markdown(c["text"])
                                st.markdown(f"[Official source: {c['source']}]({c['url']})")
    oldest = min(c.verified for c in index.chunks)
    st.caption(f"Answers use {len(index.chunks)} policy summaries from DOT and Delta, checked on or after {oldest}.")
