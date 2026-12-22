"""Test 1 baselines B0-B3 (micro-phase 5.5). Pre-registration section 3 (baselines) and A4 (six classes).

All four are fit on the **tuning users only** and predict a metric type for each sample step, with no model call. They
return the same result-row shape as a model replay (``blank_row``), so ``opera_replay.score_replay`` treats them like
any other predictor. B4 (the picked model with the persona removed) is a replay run with ``variant="no_persona"``, not
code here.

    B0  uniform random over the six classes, seeded per step (the same step always gets the same draw)
    B1  always the most common type among the tuning users' steps
    B2  the type of the previous true action in the session (B1's type on a session's first step)
    B3  first-order Markov over types: P(next | previous) with add-one smoothing; ties go to B1's type

A "previous" type is the previous mapped step's true type in the same session (teacher forcing, as for the models).
The first step of a session has previous ``START``. Standard library only; nothing here reads OPeRA.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

CLASSES = ("scroll_to", "click_other", "search", "click_purchase", "leave", "back")  # A4: the six scored classes
START = "<start>"
NAMES = ("B0", "B1", "B2", "B3")


def blank_row(entry: dict) -> dict:
    """The result row every predictor produces (docs/test1.md). ``entry`` is one sample step (``build_sample``).
    No page content: ids, types and numbers only."""
    return {
        "key": entry["key"], "session_id": entry["session_id"], "index": entry["index"], "user_id": entry["user_id"],
        "tags": list(entry["tags"]), "true": entry["true"], "pred": None, "pred_target": None,
        "matchable": None, "matched": None, "invalid": False, "error": None,
        "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "latency_s": 0.0, "usd": 0.0,
        "truncated": None, "prompt_commit": None,
        "attempts": 0, "transport_retried": False, "transport_failed": False, "served_model": None,
        "prompt_variant": None,
    }


@dataclass(frozen=True)
class BaselineFit:
    """What the baselines learned from the tuning users: transition counts over the six classes."""
    counts: dict  # previous type (or START) -> {next type: count}
    n_steps: int

    @property
    def totals(self) -> dict[str, int]:
        t: Counter = Counter()
        for nxt in self.counts.values():
            t.update(nxt)
        return {c: t.get(c, 0) for c in CLASSES}

    @property
    def b1(self) -> str:
        """The most common type (ties: first in CLASSES order, which is also the A4 order of frequency)."""
        t = self.totals
        return max(CLASSES, key=lambda c: (t[c], -CLASSES.index(c)))

    def to_dict(self) -> dict:
        return {"counts": {p: dict(n) for p, n in self.counts.items()}, "n_steps": self.n_steps, "b1": self.b1}

    @classmethod
    def from_dict(cls, d: dict) -> "BaselineFit":
        return cls({p: dict(n) for p, n in d["counts"].items()}, int(d["n_steps"]))


def fit(sequences: Iterable[Sequence[str]]) -> BaselineFit:
    """``sequences``: one list of true types per tuning-user session, in order. Types outside the six classes are
    ignored (they never occur: A4)."""
    counts: dict[str, Counter] = {}
    n = 0
    for seq in sequences:
        prev = START
        for t in seq:
            if t not in CLASSES:
                continue
            counts.setdefault(prev, Counter())[t] += 1
            prev = t
            n += 1
    return BaselineFit({p: dict(c) for p, c in counts.items()}, n)


def predict_b0(key: str, seed: int) -> str:
    return random.Random(f"{seed}|{key}").choice(CLASSES)


def predict_b1(f: BaselineFit) -> str:
    return f.b1


def predict_b2(f: BaselineFit, prev: str | None) -> str:
    return prev if prev in CLASSES else f.b1


def predict_b3(f: BaselineFit, prev: str | None) -> str:
    """argmax over the six classes of (count(prev -> c) + 1); a tie goes to B1's type if it is among the tied, else to
    the most common type among them overall, else the first in CLASSES order."""
    row = f.counts.get(prev if prev in CLASSES else START, {})
    score = {c: row.get(c, 0) + 1 for c in CLASSES}
    top = max(score.values())
    tied = [c for c in CLASSES if score[c] == top]
    if f.b1 in tied:
        return f.b1
    tot = f.totals
    return max(tied, key=lambda c: (tot[c], -CLASSES.index(c)))


def baseline_rows(entries: Sequence[dict], f: BaselineFit, *, seed: int = 20261222) -> dict[str, list[dict]]:
    """Result rows for B0-B3 over the sample ``entries`` (each carries ``prev``, the previous true type)."""
    out: dict[str, list[dict]] = {n: [] for n in NAMES}
    for e in entries:
        prev = e.get("prev")
        preds = {"B0": predict_b0(e["key"], seed), "B1": predict_b1(f), "B2": predict_b2(f, prev),
                 "B3": predict_b3(f, prev)}
        for n in NAMES:
            r = blank_row(e)
            r["pred"] = preds[n]
            out[n].append(r)
    return out
