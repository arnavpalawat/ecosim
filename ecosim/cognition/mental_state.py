"""The shopper's mental state (micro-phase 2.3). Contract: docs/shopper.md section 1. Standard library only.

    MentalState(stage, beliefs, doubts, intention)    frozen; to_dict() / from_dict() round-trip exactly
    Belief(object, attribute, judgement, evidence, confidence)
    MentalState.initial()                              explore, no beliefs, no doubts, empty intention
    state_schema() -> dict                             the JSON Schema of one state (also used by prompts.step_schema)
    StepOutputError                                    raised by prompts.parse_step on unusable model output

Limits are enforced on construction (``ValueError``) and therefore also in ``from_dict``. The same numbers feed
``state_schema``, so schema-constrained decoding and the dataclasses cannot disagree. The schema uses only the
keywords docs/actions.md allows (oneOf, type, enum, const, properties, required, additionalProperties, integer
minimum/maximum, string minLength/maxLength) plus array items/minItems/maxItems.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MentalState", "Belief", "StepOutputError", "state_schema", "STAGES", "CONFIDENCES", "MAX_BELIEFS",
    "MAX_DOUBTS", "MAX_OBJECT", "MAX_ATTRIBUTE", "MAX_JUDGEMENT", "MAX_EVIDENCE", "MAX_DOUBT", "MAX_INTENTION",
]

STAGES = ("explore", "evaluate", "compare", "decide", "confirm")
CONFIDENCES = ("low", "medium", "high")
MAX_BELIEFS, MAX_DOUBTS = 4, 3
MAX_OBJECT, MAX_ATTRIBUTE, MAX_JUDGEMENT, MAX_EVIDENCE = 60, 40, 80, 100
MAX_DOUBT, MAX_INTENTION = 100, 140


class StepOutputError(ValueError):
    """The model's output for one step is not valid JSON, or not a valid (state, action) pair."""


def _text(owner: str, name: str, v: Any, limit: int) -> str:
    if not isinstance(v, str):
        raise ValueError(f"{owner}.{name} must be a string")
    if len(v) > limit:
        raise ValueError(f"{owner}.{name} is {len(v)} characters; the limit is {limit}")
    return v


def _exact_keys(owner: str, d: Any, keys: tuple[str, ...]) -> None:
    if not isinstance(d, dict):
        raise ValueError(f"{owner} must be an object")
    extra = sorted(set(d) - set(keys))
    if extra:
        raise ValueError(f"{owner}: unexpected field(s) {extra}")
    missing = [k for k in keys if k not in d]
    if missing:
        raise ValueError(f"{owner}: missing field(s) {missing}")


_BELIEF_KEYS = ("object", "attribute", "judgement", "evidence", "confidence")
_STATE_KEYS = ("stage", "beliefs", "doubts", "intention")


@dataclass(frozen=True)
class Belief:
    object: str
    attribute: str
    judgement: str
    evidence: str
    confidence: str

    def __post_init__(self) -> None:
        _text("belief", "object", self.object, MAX_OBJECT)
        _text("belief", "attribute", self.attribute, MAX_ATTRIBUTE)
        _text("belief", "judgement", self.judgement, MAX_JUDGEMENT)
        _text("belief", "evidence", self.evidence, MAX_EVIDENCE)
        if self.confidence not in CONFIDENCES:
            raise ValueError(f"belief.confidence must be one of {list(CONFIDENCES)}, got {self.confidence!r}")

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in _BELIEF_KEYS}

    @staticmethod
    def from_dict(d: dict) -> "Belief":
        _exact_keys("belief", d, _BELIEF_KEYS)
        return Belief(**{k: d[k] for k in _BELIEF_KEYS})


@dataclass(frozen=True)
class MentalState:
    stage: str
    beliefs: tuple = field(default=())
    doubts: tuple = field(default=())
    intention: str = ""

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"stage must be one of {list(STAGES)}, got {self.stage!r}")
        for name in ("beliefs", "doubts"):
            if not isinstance(getattr(self, name), (list, tuple)):
                raise ValueError(f"{name} must be a list")
        beliefs, doubts = tuple(self.beliefs), tuple(self.doubts)
        if len(beliefs) > MAX_BELIEFS:
            raise ValueError(f"at most {MAX_BELIEFS} beliefs, got {len(beliefs)}")
        if len(doubts) > MAX_DOUBTS:
            raise ValueError(f"at most {MAX_DOUBTS} doubts, got {len(doubts)}")
        for b in beliefs:
            if not isinstance(b, Belief):
                raise ValueError("beliefs must be Belief objects")
        for x in doubts:
            _text("state", "doubt", x, MAX_DOUBT)
        _text("state", "intention", self.intention, MAX_INTENTION)
        object.__setattr__(self, "beliefs", beliefs)
        object.__setattr__(self, "doubts", doubts)

    @staticmethod
    def initial() -> "MentalState":
        return MentalState(stage="explore", beliefs=(), doubts=(), intention="")

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "beliefs": [b.to_dict() for b in self.beliefs],
            "doubts": list(self.doubts),
            "intention": self.intention,
        }

    @staticmethod
    def from_dict(d: dict) -> "MentalState":
        """Strict inverse of ``to_dict``: unknown or missing keys, wrong types and limit violations raise ValueError."""
        _exact_keys("state", d, _STATE_KEYS)
        if not isinstance(d["beliefs"], list):
            raise ValueError("state.beliefs must be a list")
        if not isinstance(d["doubts"], list):
            raise ValueError("state.doubts must be a list")
        return MentalState(
            stage=d["stage"],
            beliefs=tuple(Belief.from_dict(b) for b in d["beliefs"]),
            doubts=tuple(d["doubts"]),
            intention=d["intention"],
        )


def _str_schema(limit: int) -> dict:
    return {"type": "string", "maxLength": limit}


def state_schema() -> dict:
    """JSON Schema of one ``MentalState`` (property order is the order the model writes them in)."""
    belief = {
        "type": "object",
        "properties": {
            "object": _str_schema(MAX_OBJECT),
            "attribute": _str_schema(MAX_ATTRIBUTE),
            "judgement": _str_schema(MAX_JUDGEMENT),
            "evidence": _str_schema(MAX_EVIDENCE),
            "confidence": {"type": "string", "enum": list(CONFIDENCES)},
        },
        "required": list(_BELIEF_KEYS),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "stage": {"type": "string", "enum": list(STAGES)},
            "beliefs": {"type": "array", "items": belief, "minItems": 0, "maxItems": MAX_BELIEFS},
            "doubts": {"type": "array", "items": _str_schema(MAX_DOUBT), "minItems": 0, "maxItems": MAX_DOUBTS},
            "intention": _str_schema(MAX_INTENTION),
        },
        "required": list(_STATE_KEYS),
        "additionalProperties": False,
    }
