"""The shopper step: prompt building and output parsing (micro-phase 2.3). Contract: docs/shopper.md.

    step_schema(obs, *, can_go_back) -> dict                       state (first) + action, no extra properties
    parse_step(json_or_dict) -> (MentalState, Action)               raises StepOutputError
    build_messages(obs, persona, history, prev_state, *, variant, prompt_variant)   OpenAI-style messages
    system_text(variant, prompt_variant) -> str                     the system message of one combination
    render_persona(persona | None) -> str
    HistoryItem                                                     one past step, built by 2.5 / 5.4

Message layout (variant "full"; the cacheable prefix is messages[0] and messages[1]):

    [0] system : SYSTEM_TEXT (identical for every call of a variant)
    [1] user   : "Current page:" + obs.text exactly as the reader produced it   (identical for every persona)
    [2] user   : persona block, "So far", the seen block (only with ``seen=``, layout mode), "Previous state",
                 instruction

The page has its own message, so "identical up to the persona block" is simply ``messages[:2]`` being equal.
The "no_persona" variant drops the persona block from [2] and the one persona rule from the system text, nothing
else. Standard library only (the executor is not imported: callers pass ``HistoryItem``s).

PROMPT VARIANTS (``prompt_variant``; docs/prompt-dev.md). Candidates for the OPeRA replay prompt, tried on the tuning
users before the Test 1 freeze. The default, ``"control"``, is the prompt above, byte for byte: nothing changes for the
live session or for any caller that does not pass the parameter. Each other name changes only what is listed here.

    static_page    system text only: four lines that describe a live viewport or a carried state (neither exists when
                   the page is shown whole and each step is predicted alone) are replaced by lines that are true there
    action_guide   system text only: one added line that says what each action type means (the JSON schema
                   constrains the reply but is never shown to the model)
    scroll_runs    "So far" only: a run of two or more scrolls in a row is one line with a count and the distance
    replay         all three together

A variant reads the same arguments as the control (the page, the persona, the past steps), so it can use nothing about
the step being predicted or anything after it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ecosim.cognition.mental_state import MentalState, StepOutputError, state_schema
from ecosim.config.action_config import Action, action_schema

__all__ = [
    "HistoryItem", "SeenTracker", "SYSTEM_TEXT", "SYSTEM_TEXT_NO_PERSONA", "INSTRUCTION", "NO_PERSONA_LINE", "MAX_HISTORY",
    "step_schema", "parse_step", "build_messages", "render_persona", "render_history", "StepOutputError",
    "PROMPT_VARIANTS", "system_text",
]

MAX_HISTORY = 6
NO_PERSONA_LINE = "Persona: not available."
INSTRUCTION = "Reply with the JSON object now: your updated state first, then your next action."

_PERSONA_RULE = (
    "- A short description of the person is given. Let it shape what they notice, what worries them and how long "
    "they keep going."
)

_INTRO = (
    "You simulate one person shopping in an online store. Each turn you are shown the page as text, what the person "
    "has done so far, and what they were thinking last. You decide what this particular person would realistically "
    "do next, and what they now think."
)
_LAYOUT_RULE = (
    "- You can only act on elements that are listed on the page. Each section starts with a line like "
    "\"--- [s-1a2b3c4d] Title [below]\". A section marked [below] or [above] is not on screen yet: use scroll_to "
    "with the id in square brackets on that line to bring it into view."
)
_SEEN_RULE = (
    "- What is on screen (sections marked [in view]) has already been read: record what was found as beliefs and "
    "plan what comes after. Don't scroll back to a section you have already looked at unless you need to use "
    "something in it, and don't repeat an action that changed nothing. Once you've seen what this person would want "
    "to see, make the decision they would make: choose options and add to cart, look at something else, or leave."
)
_UPDATE_RULE = (
    "- Update the state every turn: record what you just learned as beliefs with their evidence, drop doubts that "
    "are now answered, and write a new intention: what they do next, having read what is on screen. "
    "Don't repeat an intention you've already carried out."
)

_SYSTEM_LINES = [
    _INTRO,
    "",
    "Rules:",
    "- Act as this person, not as an ideal shopper. Choose what they would realistically do next, not what would be "
    "optimal. People skim, hesitate, compare, get bored and leave.",
    _PERSONA_RULE,
    "- Leaving is a normal outcome. Use the leave action when this person would stop: they are not interested, it "
    "costs too much, they cannot find what they need, or they are done.",
    "- Use only what is shown in the page text. Do not assume prices, features, stock, shipping or policies that "
    "are not shown.",
    _LAYOUT_RULE,
    _SEEN_RULE,
    "- Never enter personal or payment details.",
    "- The state comes first. The stage is where the person is: explore, evaluate, compare, decide or confirm. "
    "Beliefs are short judgements about things on the page, each with the evidence for it. Doubts are what they are "
    "unsure about. The intention says what they are about to do and why. Then give the action.",
    _UPDATE_RULE,
    "- Return only the JSON object, with no other text.",
]

SYSTEM_TEXT = "\n".join(_SYSTEM_LINES)
SYSTEM_TEXT_NO_PERSONA = "\n".join(l for l in _SYSTEM_LINES if l is not _PERSONA_RULE)

_VARIANTS = ("full", "no_persona")

# ---- prompt variants (docs/prompt-dev.md). "control" is the text above, unchanged.

PROMPT_VARIANTS = ("control", "static_page", "action_guide", "scroll_runs", "replay")

# static_page: the same four rules, rewritten for a page shown whole with no carried state (OPeRA replay).
_STATIC_LINES = {
    _INTRO: (
        "You simulate one person shopping in an online store. Each turn you are shown the page as text and what the "
        "person has done so far. You decide what this particular person would realistically do next, and what they "
        "now think."
    ),
    _LAYOUT_RULE: (
        "- You can only act on elements that are listed on the page. The page is listed from the top down, not only "
        "the part on the person's screen, and you are not told which part they are looking at. Each section starts with a line like "
        "\"--- [s-1a2b3c4d] Title\". Use scroll_to with the id in square brackets on that line when the person would "
        "scroll on to that part of the page."
    ),
    _SEEN_RULE: (
        "- You are not told which sections the person has already looked at. Judge from what they have done so far "
        "whether they would keep scrolling, or have seen enough to make the decision they would make: choose options "
        "and add to cart, look at something else, or leave."
    ),
    _UPDATE_RULE: (
        "- No earlier state is given. Write the state from what the person has done so far and what the page shows: "
        "beliefs with their evidence, what they are still unsure about, and an intention for the next action."
    ),
}

# action_guide: one line, placed after the rule about listed elements. It names every action type the schema allows.
_ACTION_GUIDE = (
    "- The action has one type. click: press a listed link, button, checkbox or radio (target is its id). "
    "select_option: choose a value in a listed select (target and value). set_quantity: change a listed number box "
    "(target and value). search: type words into a listed text box and submit them (target and text). scroll_to: "
    "move to another section of the page (target is the section id). back: return to the previous page, when there "
    "is one. read: stay where they are and keep reading. leave: stop shopping in this store."
)


def system_text(variant: str = "full", prompt_variant: str = "control") -> str:
    """The system message for one (variant, prompt_variant). ``("full", "control")`` is ``SYSTEM_TEXT``."""
    if variant not in _VARIANTS:
        raise ValueError(f"variant must be one of {list(_VARIANTS)}, got {variant!r}")
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"prompt_variant must be one of {list(PROMPT_VARIANTS)}, got {prompt_variant!r}")
    static = prompt_variant in ("static_page", "replay")
    guide = prompt_variant in ("action_guide", "replay")
    out = []
    for line in _SYSTEM_LINES:
        if line is _PERSONA_RULE and variant != "full":
            continue
        out.append(_STATIC_LINES.get(line, line) if static else line)
        if guide and line is _LAYOUT_RULE:
            out.append(_ACTION_GUIDE)
    return "\n".join(out)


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
    ``new_title`` is the title of the page it landed on, when it navigated. ``scroll_px`` is how far a scroll moved,
    in pixels, positive for down (OPeRA replay records it; the live session does not): only the ``scroll_runs``
    rendering reads it."""
    action: Action
    target_role: str | None = None
    target_name: str | None = None
    navigated: bool = False
    new_title: str | None = None
    scroll_px: int | None = None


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


def _run_line(first: int, run: list) -> str:
    """One line for ``run``, two or more scrolls in a row that start at step ``first``. The distance is given only
    when every scroll in the run recorded one."""
    line = f"{first}-{first + len(run) - 1}. scrolled {len(run)} times in a row"
    px = [getattr(h, "scroll_px", None) for h in run]
    if all(isinstance(p, int) and not isinstance(p, bool) for p in px):
        down, up = sum(p for p in px if p > 0), -sum(p for p in px if p < 0)
        parts = ([f"{down:,}px down"] if down else []) + ([f"{up:,}px up"] if up else [])
        if parts:
            line += ": " + ", ".join(parts)
    return line


def render_history(history, *, collapse_scrolls: bool = False) -> str:
    """The last ``MAX_HISTORY`` lines, oldest first, numbered by position in the whole history. One line is one step.
    With ``collapse_scrolls`` (the ``scroll_runs`` prompt variant) two or more ``scroll_to`` steps in a row are one
    line, so the same number of lines reaches further back."""
    items = list(history or [])
    if not items:
        return "So far: (nothing yet)"
    groups: list[tuple[int, list]] = []  # (number of the first step, the steps on this line)
    for i, h in enumerate(items):
        if collapse_scrolls and h.action.type == "scroll_to" and groups and groups[-1][1][-1].action.type == "scroll_to":
            groups[-1][1].append(h)
        else:
            groups.append((i + 1, [h]))
    shown = groups[-MAX_HISTORY:]
    skipped = shown[0][0] - 1
    lines = ["So far:"]
    if skipped:
        lines.append(f"(… {skipped} earlier steps)")
    for first, run in shown:
        lines.append(_history_line(first, run[0]) if len(run) == 1 else _run_line(first, run))
    return "\n".join(lines)


# --------------------------------------------------------------------------- what has been looked at


STALLED_AFTER = 3   # view-only actions in a row before the seen block says so


def _view_only_run(history) -> int:
    """How many of the most recent actions, in a row, only changed the view: ``scroll_to`` or ``read``."""
    n = 0
    for h in reversed(list(history or [])):
        if h.action.type not in ("scroll_to", "read") or h.navigated:
            break
        n += 1
    return n


class SeenTracker:
    """What the shopper has had in view, per page, and which pages they have visited. Pure bookkeeping.

    ``observe(obs)`` is called with every fresh observation, before the prompt is built; it is idempotent. Only
    layout-mode observations count (static mode has no viewport, so nothing is known about what was seen). A
    section partly in view counts as seen (``in_view``, reader section 5). Only sections with a heading are tracked.
    Pages are keyed by ``obs.url``; their titles are kept in order of first visit.
    """

    def __init__(self) -> None:
        self._seen: dict[str, set[str]] = {}
        self._titles: dict[str, str] = {}

    def observe(self, obs) -> None:
        if getattr(obs, "mode", None) != "layout":
            return
        self._titles.setdefault(obs.url, obs.title)
        seen = self._seen.setdefault(obs.url, set())
        seen.update(s.id for s in obs.sections if s.heading and s.in_view)

    def seen_ids(self, url: str) -> frozenset:
        return frozenset(self._seen.get(url, ()))

    def render(self, obs, history=None) -> str:
        """The block for ``obs``'s page ('' when there is nothing to say, e.g. static mode). With ``history``, a
        line is added when the last ``STALLED_AFTER`` or more actions were all ``scroll_to`` or ``read``."""
        if getattr(obs, "mode", None) != "layout":
            return ""
        seen = self._seen.get(obs.url, set())
        looked, not_yet = [], []
        for s in obs.sections:
            if not s.heading:
                continue
            h = _one_line(s.heading)
            bucket = looked if s.id in seen else not_yet
            if h not in looked and h not in not_yet:
                bucket.append(h)
        lines = []
        if looked:
            lines.append("On this page you have already looked at: " + "; ".join(looked) + ".")
        if not_yet:
            lines.append("Not yet looked at: " + "; ".join(not_yet) + ".")
        elif looked:
            lines.append("You have looked at every section of this page.")
        stalled = _view_only_run(history)
        if stalled >= STALLED_AFTER:
            lines.append(f"Your last {stalled} actions only moved around this page or re-read it; nothing else has "
                         "happened.")
        pages = [_one_line(t) for u, t in self._titles.items() if u != obs.url] + ["this page"]
        lines.append("Pages visited: " + "; ".join(pages) + ".")
        return "\n".join(lines)


# --------------------------------------------------------------------------- messages


def build_messages(obs, persona, history, prev_state, *, variant: str = "full", seen=None,
                   prompt_variant: str = "control") -> list[dict]:
    """``prompt_variant`` picks one of ``PROMPT_VARIANTS`` (module doc). The default changes nothing."""
    system = system_text(variant, prompt_variant)  # validates both names
    full = variant == "full"
    # No state on the very first step ("just arrived"); in OPeRA replay there is history but never a carried
    # state, and "just arrived" would be false mid-session, so it reads "(none)".
    none_label = "(none: just arrived)" if not history else "(none)"
    prev = (f"Previous state: {none_label}" if prev_state is None else
            "Previous state: " + json.dumps(prev_state.to_dict(), separators=(",", ":"), ensure_ascii=False))
    blocks = []
    if full:
        blocks.append(render_persona(persona))
    blocks.append(render_history(history, collapse_scrolls=prompt_variant in ("scroll_runs", "replay")))
    if seen is not None:
        block = seen.render(obs, history)
        if block:
            blocks.append(block)
    blocks += [prev, INSTRUCTION]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "Current page:\n" + obs.text},
        {"role": "user", "content": "\n\n".join(blocks)},
    ]
