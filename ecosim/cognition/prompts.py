"""The shopper step: prompt building and output parsing (micro-phase 2.3). Contract: docs/shopper.md.

    step_schema(obs, *, can_go_back) -> dict                       state (first) + action, no extra properties
    parse_step(json_or_dict) -> (MentalState, Action)               raises StepOutputError
    build_messages(obs, persona, history, prev_state, *, variant)   OpenAI-style messages
    render_persona(persona | None) -> str
    HistoryItem                                                     one past step, built by 2.5 / 5.4

Message layout (variant "full"; the cacheable prefix is messages[0] and messages[1]):

    [0] system : SYSTEM_TEXT (identical for every call of a variant)
    [1] user   : "Current page:" + obs.text exactly as the reader produced it   (identical for every persona)
    [2] user   : persona block, "So far", "Previous state", instruction

The page has its own message, so "identical up to the persona block" is simply ``messages[:2]`` being equal.
The "no_persona" variant drops the persona block from [2] and the one persona rule from the system text, nothing
else. Standard library only (the executor is not imported: callers pass ``HistoryItem``s).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ecosim.cognition.mental_state import MentalState, StepOutputError, state_schema
from ecosim.config.action_config import Action, action_schema

__all__ = [
    "HistoryItem", "SYSTEM_TEXT", "SYSTEM_TEXT_NO_PERSONA", "INSTRUCTION", "NO_PERSONA_LINE", "MAX_HISTORY",
    "step_schema", "parse_step", "build_messages", "render_persona", "render_history", "StepOutputError",
]

MAX_HISTORY = 6
NO_PERSONA_LINE = "Persona: not available."
INSTRUCTION = "Reply with the JSON object now: your updated state first, then your next action."

_PERSONA_RULE = (
    "- A short description of the person is given. Let it shape what they notice, what worries them and how long "
    "they keep going."
)

_SYSTEM_LINES = [
    "You simulate one person shopping in an online store. Each turn you are shown the page as text, what the person "
    "has done so far, and what they were thinking last. You decide what this particular person would realistically "
    "do next, and what they now think.",
    "",
    "Rules:",
    "- Act as this person, not as an ideal shopper. Choose what they would realistically do next, not what would be "
    "optimal. People skim, hesitate, compare, get bored and leave.",
    _PERSONA_RULE,
    "- Leaving is a normal outcome. Use the leave action when this person would stop: they are not interested, it "
    "costs too much, they cannot find what they need, or they are done.",
    "- Use only what is shown in the page text. Do not assume prices, features, stock, shipping or policies that "
    "are not shown.",
    "- You can only act on elements that are listed on the page. A section marked [below] or [above] is not on "
    "screen yet: use scroll_to to bring it into view.",
    "- Never enter personal or payment details.",
    "- The state comes first. The stage is where the person is: explore, evaluate, compare, decide or confirm. "
    "Beliefs are short judgements about things on the page, each with the evidence for it. Doubts are what they are "
    "unsure about. The intention says what they are about to do and why. Then give the action.",
    "- Return only the JSON object, with no other text.",
]

SYSTEM_TEXT = "\n".join(_SYSTEM_LINES)
SYSTEM_TEXT_NO_PERSONA = "\n".join(l for l in _SYSTEM_LINES if l is not _PERSONA_RULE)

_VARIANTS = ("full", "no_persona")


# --------------------------------------------------------------------------- schema and parsing


def step_schema(obs, *, can_go_back: bool) -> dict:
    """One call's output: ``state`` (written first), then a legal ``action``. No extra properties."""
    return {
        "type": "object",
        "properties": {
            "state": state_schema(),
            "action": action_schema(obs, can_go_back=can_go_back),
        },
        "required": ["state", "action"],
        "additionalProperties": False,
    }


def parse_step(payload) -> tuple[MentalState, Action]:
    """Validate the model's output (JSON text or an already-parsed dict). Structure only: legality against the
    page is the schema's job (and ``validate``'s, in the executor)."""
    if isinstance(payload, (bytes, bytearray)):
        payload = bytes(payload).decode("utf-8", errors="replace")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError as e:
            raise StepOutputError(f"output is not valid JSON: {e}") from e
    if not isinstance(payload, dict):
        raise StepOutputError("output must be a JSON object with 'state' and 'action'")
    extra = sorted(set(payload) - {"state", "action"})
    if extra:
        raise StepOutputError(f"unexpected top-level field(s) {extra}")
    for k in ("state", "action"):
        if k not in payload:
            raise StepOutputError(f"missing '{k}'")
    try:
        state = MentalState.from_dict(payload["state"])
    except (ValueError, TypeError) as e:
        raise StepOutputError(f"invalid state: {e}") from e
    try:
        action = Action.from_dict(payload["action"])
    except (ValueError, TypeError) as e:
        raise StepOutputError(f"invalid action: {e}") from e
    return state, action


# --------------------------------------------------------------------------- persona


def _level(x: float) -> str:
    return "low" if x < 0.34 else ("moderate" if x < 0.67 else "high")


_INCOME = {"<25k": "under $25k", "150k+": "$150k or more"}
_FREQ = {
    "weekly_or_more": "shops online weekly or more often",
    "few_times_month": "shops online a few times a month",
    "less_often": "shops online less than a few times a month",
}


def _join(parts: list[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def _one_line(s: str) -> str:
    return " ".join(str(s).split())


def render_persona(persona) -> str:
    """3 to 5 plain sentences from the persona's fields; fields that are None are left out. Deterministic."""
    if persona is None:
        return NO_PERSONA_LINE
    sentences: list[str] = []
    clauses: list[str] = []
    if persona.age_band is not None:
        clauses.append(f"is in the {persona.age_band} age group")
    if persona.region is not None:
        clauses.append(f"lives in the {persona.region} of the US")
    if persona.income_band is not None:
        inc = _INCOME.get(persona.income_band, "$" + persona.income_band)
        clauses.append(f"has a household income of {inc} a year")
    if persona.shopping_frequency is not None:
        clauses.append(_FREQ.get(persona.shopping_frequency, persona.shopping_frequency.replace("_", " ")))
    if clauses:
        sentences.append(f"This shopper {_join(clauses)}.")
    sentences.append(f"Their price sensitivity is {_level(persona.price_sensitivity)}.")
    sentences.append(f"Their patience is {_level(persona.patience)}.")
    high, low = [], []
    for trait, v in persona.big_five.items():
        (high if v >= 0.65 else low if v <= 0.35 else []).append(trait)
    traits = []
    if high:
        traits.append(f"high in {_join(high)}")
    if low:
        traits.append(f"low in {_join(low)}")
    if traits:
        sentences.append(f"Compared with most people, they are {_join(traits)}.")
    goal = f'Their goal, in their own words, is "{_one_line(persona.goal)}"'
    if persona.budget is not None:
        goal += f", and their budget is ${round(persona.budget):,}"
    sentences.append(goal + ".")
    return "Persona: " + " ".join(sentences)


# --------------------------------------------------------------------------- history


@dataclass(frozen=True)
class HistoryItem:
    """One past step. ``target_role`` / ``target_name`` / ``navigated`` mirror the executor's ``StepInfo``;
    ``new_title`` is the title of the page it landed on, when it navigated."""
    action: Action
    target_role: str | None = None
    target_name: str | None = None
    navigated: bool = False
    new_title: str | None = None


def _history_line(n: int, h: HistoryItem) -> str:
    a = h.action
    parts = [f"{n}.", a.type]
    if h.target_role is not None:
        parts.append(_one_line(h.target_role))
    if h.target_name is not None:
        parts.append(f'"{_one_line(h.target_name)}"')
    line = " ".join(parts)
    if a.value is not None:
        line += f" = {json.dumps(a.value, ensure_ascii=False)}"
    elif a.text is not None:
        line += f" = {json.dumps(a.text, ensure_ascii=False)}"
    if h.navigated and h.new_title:
        line += f" -> {_one_line(h.new_title)}"
    return line


def render_history(history) -> str:
    """The last ``MAX_HISTORY`` steps, oldest first, numbered by position in the whole history."""
    items = list(history or [])
    if not items:
        return "So far: (nothing yet)"
    skipped = max(0, len(items) - MAX_HISTORY)
    lines = ["So far:"]
    if skipped:
        lines.append(f"(… {skipped} earlier steps)")
    for i in range(skipped, len(items)):
        lines.append(_history_line(i + 1, items[i]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- messages


def build_messages(obs, persona, history, prev_state, *, variant: str = "full") -> list[dict]:
    if variant not in _VARIANTS:
        raise ValueError(f"variant must be one of {list(_VARIANTS)}, got {variant!r}")
    full = variant == "full"
    # No state on the very first step ("just arrived"); in OPeRA replay there is history but never a carried
    # state, and "just arrived" would be false mid-session, so it reads "(none)".
    none_label = "(none: just arrived)" if not history else "(none)"
    prev = (f"Previous state: {none_label}" if prev_state is None else
            "Previous state: " + json.dumps(prev_state.to_dict(), separators=(",", ":"), ensure_ascii=False))
    blocks = []
    if full:
        blocks.append(render_persona(persona))
    blocks += [render_history(history), prev, INSTRUCTION]
    return [
        {"role": "system", "content": SYSTEM_TEXT if full else SYSTEM_TEXT_NO_PERSONA},
        {"role": "user", "content": "Current page:\n" + obs.text},
        {"role": "user", "content": "\n\n".join(blocks)},
    ]
