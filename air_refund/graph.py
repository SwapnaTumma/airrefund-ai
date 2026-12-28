"""The LangGraph workflow.

guard_input -> agent <-> tools -> assess -> explain -> verify -> done
                                              ^          |
                                              +-- retry -+   (once, then a safe template)
"""
import json
from datetime import date, datetime
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from . import prompts
from .guardrails import BlockedInput, check_output, clean_input
from .models import Assessment, Explanation, ExtractedFacts, FlightFacts, Point, PolicyAnswer
from .rag import Chunk, PolicyIndex
from .rules import check_refund

MAX_AGENT_TURNS = 5
TOOLS = [
    {"type": "function", "function": {
        "name": "search_policy",
        "description": "Search official DOT and Delta refund policy sections.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "check_refund_eligibility",
        "description": "Run the refund rules on the facts the passenger confirmed. Takes no arguments.",
        "parameters": {"type": "object", "properties": {}}}},
]


class State(TypedDict, total=False):
    message: str
    facts: FlightFacts
    blocked: str
    history: list[dict]
    turns: int
    evidence_ids: list[str]
    assessment: Assessment
    explanation: Explanation
    problems: list[str]
    attempts: int
    explained_by: str
    trace: list[str]


def format_evidence(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.id}] {c.title} ({c.authority})\n{c.text}" for c in chunks)


def template_explanation(a: Assessment) -> Explanation:
    """The explanation used when there is no LLM, or its answer failed the checks."""
    summary = {
        "POTENTIALLY_ELIGIBLE": "Based on what you entered, you may be owed a refund.",
        "NOT_ELIGIBLE_UNDER_CHECKED_RULES": "Based on what you entered, the rules checked here do not call for a refund.",
        "NEED_MORE_INFORMATION": "A few more details are needed before the rules can be applied.",
        "HUMAN_REVIEW_REQUIRED": "This case needs a person to review it.",
    }[a.status]
    return Explanation(status=a.status, summary=summary,
                       points=[Point(text=r.text, source_ids=r.source_ids) for r in a.reasons])


def extract_facts(llm, message: str) -> tuple[FlightFacts, list[str]]:
    """Free text -> facts, for the passenger to confirm. Also returns the kinds of data masked."""
    text, masked = clean_input(message)
    raw = llm.structured([
        {"role": "system", "content": prompts.EXTRACT.format(today=date.today().isoformat())},
        {"role": "user", "content": text},
    ], ExtractedFacts).model_dump()
    for field in ("original_departure", "new_departure", "original_arrival", "new_arrival"):
        try:
            raw[field] = datetime.strptime(raw[field][:16], "%Y-%m-%dT%H:%M") if raw[field] else None
        except ValueError:
            raw[field] = None
    return FlightFacts(**raw), masked


def answer_question(llm, index: PolicyIndex, question: str, history: Optional[list[dict]] = None) -> tuple[PolicyAnswer, list[Chunk]]:
    """Plain RAG, for general policy questions."""
    text, _ = clean_input(question)
    retrieval_text = text
    if history:
        prior_questions = [
            turn["content"][:500]
            for turn in history[-6:]
            if turn.get("role") == "user" and isinstance(turn.get("content"), str)
        ]
        retrieval_text = " ".join(prior_questions[-2:] + [text])
    chunks = index.search(retrieval_text, k=5)
    evidence = format_evidence(chunks)
    messages = [{"role": "system", "content": prompts.ANSWER}]
    if history:
        for turn in history[-6:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                if role == "user":
                    try:
                        content, _ = clean_input(content)
                    except BlockedInput:
                        continue
                messages.append({"role": role, "content": content[:1000]})
    messages.append({"role": "user", "content": f"EVIDENCE\n{evidence}\n\nQUESTION\n{text}"})
    result = llm.structured(messages, PolicyAnswer)
    allowed = {c.id for c in chunks}
    if not result.answerable:
        return PolicyAnswer(answerable=False, answer="The policies loaded here do not answer that.", source_ids=[]), []
    if check_output(result.answer, result.source_ids, allowed, evidence + text):
        return PolicyAnswer(answerable=False, answer="I could not write an answer that matched the policies. These sections look closest.", source_ids=[]), chunks[:3]
    return result, [index.by_id[i] for i in dict.fromkeys(result.source_ids)]


def build_graph(llm: Optional[object], index: PolicyIndex):
    """llm=None gives a rules-only version that needs no API key."""

    def guard_input(state: State):
        try:
            text, masked = clean_input(state.get("message", ""))
        except BlockedInput as error:
            return {"blocked": str(error), "trace": ["Input guardrail: blocked"]}
        note = f"Input guardrail: passed, masked {', '.join(masked)}" if masked else "Input guardrail: passed"
        facts = state["facts"].model_dump_json(exclude_none=True)
        return {"message": text, "trace": [note], "turns": 0, "attempts": 0, "evidence_ids": [], "history": [
            {"role": "system", "content": prompts.AGENT},
            {"role": "user", "content": f"Confirmed facts: {facts}\nPassenger's words: {text or '(none)'}"},
        ]}

    def agent(state: State):
        try:
            reply = llm.with_tools(state["history"], TOOLS)
        except Exception as error:  # rate limit, timeout, malformed tool call
            return {"history": state["history"] + [{"role": "assistant", "content": ""}],
                    "trace": state["trace"] + [f"Agent: stopped ({type(error).__name__})"]}
        return {"history": state["history"] + [reply], "turns": state["turns"] + 1}

    def tools(state: State):
        history, trace, ids = list(state["history"]), list(state["trace"]), list(state["evidence_ids"])
        update = {}
        for call in history[-1]["tool_calls"]:
            name = call["function"]["name"]
            if name == "search_policy":
                try:
                    query = str(json.loads(call["function"]["arguments"])["query"])[:300]
                    chunks = index.search(query)
                    ids += [c.id for c in chunks]
                    trace.append(f"Agent searched: “{query}” → {', '.join(c.id for c in chunks) or 'nothing found'}")
                    content = format_evidence(chunks) or "No matching policy."
                except (ValueError, KeyError, TypeError):
                    content = "Error: send a JSON object with a 'query' string."
            elif name == "check_refund_eligibility":
                # Uses the confirmed facts from state. Arguments from the LLM are ignored.
                update["assessment"] = check_refund(state["facts"])
                trace.append(f"Agent called the refund rules → {update['assessment'].status}")
                content = update["assessment"].model_dump_json()
            else:
                content = "Error: that tool does not exist."
            history.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        return {**update, "history": history, "trace": trace, "evidence_ids": list(dict.fromkeys(ids))}

    def assess(state: State):
        """Make sure the rules ran, and that their own sources are part of the evidence."""
        result, trace = state.get("assessment"), state["trace"]
        if result is None:
            result = check_refund(state["facts"])
            trace = trace + [f"Workflow ran the refund rules → {result.status}"]
        ids = list(dict.fromkeys(result.source_ids() + state["evidence_ids"]))
        return {"assessment": result, "evidence_ids": ids, "trace": trace}

    def explain(state: State):
        a = state["assessment"]
        if llm is None:
            return {"explanation": template_explanation(a), "explained_by": "template"}
        prompt = (f"DECISION\n{a.model_dump_json()}\n\nFACTS\n{state['facts'].model_dump_json(exclude_none=True)}"
                  f"\n\nEVIDENCE\n{format_evidence([index.by_id[i] for i in state['evidence_ids']])}"
                  f"\n\nPASSENGER'S WORDS\n{state['message'] or '(none)'}")
        if state.get("problems"):
            prompt += "\n\nFIX THESE PROBLEMS FROM YOUR LAST ANSWER\n" + "\n".join(state["problems"])
        try:
            return {"explanation": llm.structured([
                {"role": "system", "content": prompts.EXPLAIN}, {"role": "user", "content": prompt}], Explanation),
                "explained_by": "llm", "attempts": state["attempts"] + 1}
        except Exception as error:
            return {"explanation": template_explanation(a), "explained_by": "template",
                    "trace": state["trace"] + [f"Explanation: LLM failed ({type(error).__name__}), used the template"]}

    def verify(state: State):
        if state["explained_by"] == "template":
            return {"problems": []}
        e, a = state["explanation"], state["assessment"]
        text = " ".join([e.summary] + [p.text for p in e.points])
        evidence = " ".join([format_evidence([index.by_id[i] for i in state["evidence_ids"]]), a.model_dump_json(),
                             state["facts"].model_dump_json(exclude_none=True), state["message"]]
                            + [f"{abs(m) // 60} {abs(m) % 60}" for m in (a.departure_shift_minutes, a.arrival_shift_minutes) if m is not None])
        problems = check_output(text, [s for p in e.points for s in p.source_ids], set(state["evidence_ids"]), evidence)
        if e.status != a.status:
            problems.append(f"Status must be {a.status}")
        if any(not p.source_ids for p in e.points):
            problems.append("Every point needs a source.")
        if not problems:
            return {"problems": [], "trace": state["trace"] + ["Output guardrail: passed"]}
        trace = state["trace"] + [f"Output guardrail: rejected ({'; '.join(problems)})"]
        if state["attempts"] >= 2:
            return {"problems": [], "explanation": template_explanation(a), "explained_by": "template",
                    "trace": trace + ["Used the safe template instead"]}
        return {"problems": problems, "trace": trace}

    def after_agent(state: State):
        return "tools" if state["history"][-1].get("tool_calls") else "assess"

    def after_tools(state: State):
        return "assess" if state["turns"] >= MAX_AGENT_TURNS else "agent"

    g = StateGraph(State)
    for name, node in [("guard_input", guard_input), ("agent", agent), ("tools", tools),
                       ("assess", assess), ("explain", explain), ("verify", verify)]:
        g.add_node(name, node)
    g.add_edge(START, "guard_input")
    g.add_conditional_edges("guard_input", lambda s: END if s.get("blocked") else ("agent" if llm else "assess"), ["agent", "assess", END])
    g.add_conditional_edges("agent", after_agent, ["tools", "assess"])
    g.add_conditional_edges("tools", after_tools, ["agent", "assess"])
    g.add_edge("assess", "explain")
    g.add_edge("explain", "verify")
    g.add_conditional_edges("verify", lambda s: "explain" if s["problems"] else END, ["explain", END])
    return g.compile()
