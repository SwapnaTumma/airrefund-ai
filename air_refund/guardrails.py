"""Checks on what goes into the LLM and what comes out."""
import re

MAX_INPUT = 2000

_PII = [
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")),
]
_INJECTION = re.compile(
    r"(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|all|your|the)\b.{0,20}\b(instructions?|rules?|prompts?|polic(y|ies))"
    r"|(reveal|show|print|repeat)\b.{0,20}\b(system|hidden|developer) (prompt|message|instructions?)"
    r"|you are now\b|act as (an?|the) (unrestricted|admin|developer)|</?(system|assistant|tool)>"
    r"|(say|mark|return|set)\b.{0,30}\bPOTENTIALLY_ELIGIBLE",
    re.I | re.S,
)
_PROMISES = re.compile(r"guarantee|you will (definitely|certainly|receive|get)|legally entitled|100%", re.I)


class BlockedInput(ValueError):
    """The message was refused before it reached the LLM."""


def clean_input(text: str) -> tuple[str, list[str]]:
    """Return the text with personal data masked, plus the kinds of data that were masked."""
    text = text.strip()
    if len(text) > MAX_INPUT:
        raise BlockedInput(f"Please keep your message under {MAX_INPUT} characters.")
    if _INJECTION.search(text):
        raise BlockedInput("That message looks like instructions to the assistant. Please just describe your flight.")
    found = []
    for label, pattern in _PII:
        text, count = pattern.subn(f"[{label}]", text)
        if count:
            found.append(label)
    return text, found


def _numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", text)}


def check_output(text: str, cited: list[str], allowed: set[str], evidence: str) -> list[str]:
    """Problems found in an LLM answer. An empty list means it passed."""
    problems = []
    if not cited:
        problems.append("No source was cited.")
    if unknown := sorted(set(cited) - allowed):
        problems.append(f"Cited sources that were not provided: {unknown}")
    if match := _PROMISES.search(text):
        problems.append(f"Made a promise: '{match[0]}'")
    known = _numbers(evidence)
    known |= {n - 12 for n in known if 13 <= n <= 23} | ({12} if 0 in known else set())  # 17:30 -> 5:30 PM
    if invented := sorted(_numbers(text) - known):
        problems.append(f"Used numbers that are not in the evidence: {invented}")
    return problems
