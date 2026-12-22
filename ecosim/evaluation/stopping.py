"""Stopping rules (micro-phase 3.4). Both take ``next_batch(n) -> list[(a, b)]``, a callable that produces the next
``n`` pairs of 0/1 outcomes (it may return fewer if the source is exhausted), so they run without a browser.

``run_pilot_then_fixed``  the PRE-REGISTERED flow for one edit (docs/PREREGISTRATION.md section 4, A3).
    Run the first 100 pairs, compute the direction-blind discordance, set the pair count from it (minimum 100, cap
    250 for a defect and 300 for a neutral edit), run to that count, stop. The count is fixed before any look at the
    effect's direction: the pilot pairs are reduced to "concordant or discordant" before the sample-size function sees
    them, so the sign of the effect cannot reach the count even by accident. No early stopping, no peeking.

``screen_sequential``     the SCREENING rule (plan 3.4): looks at 100, 200 and 400 pairs, each tested at
    ``alpha / len(looks)`` (Bonferroni), stopping at the first significant look. It is for cheap triage of many edits
    ONLY. It must not be used for the pre-registered Test 2: those tests do not stop early, and a pair count chosen by
    this rule is not the one the pre-registration fixes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from ecosim.evaluation import scorer, stats

Pair = tuple[int, int]
NextBatch = Callable[[int], "list[Pair]"]

PILOT_PAIRS = 100
KINDS = {"defect": "defect", "neutral": "invariance", "invariance": "invariance"}


@dataclass
class PilotRun:
    kind: str
    pairs: list                      # every pair drawn, pilot first
    pilot_pairs: int
    sample_size: "scorer.SampleSize"
    target: int                      # the pre-registered pair count for this edit
    short: bool                      # the source ran dry before ``target`` (pairs < target)
    note: Optional[str] = None       # set when the cap bound (the edit is underpowered) or the source ran dry

    @property
    def n(self) -> int:
        return len(self.pairs)


def blind(pairs: Sequence[Pair]) -> list[Pair]:
    """Keep only whether each pair is discordant. Discordant pairs all become (0, 1); concordant ones are kept."""
    return [(0, 1) if a != b else (a, b) for a, b in pairs]


def _take(next_batch: NextBatch, n: int) -> list[Pair]:
    got = [tuple(p) for p in next_batch(n)]
    if len(got) > n:
        raise ValueError(f"next_batch({n}) returned {len(got)} pairs")
    return got


def run_pilot_then_fixed(next_batch: NextBatch, *, kind: str = "defect", pilot: int = PILOT_PAIRS,
                         bounds: Optional[tuple] = None) -> PilotRun:
    """The pre-registered sample-size flow for one edit. ``kind``: ``"defect"`` (cap 250) or ``"neutral"`` (cap 300).
    ``bounds``: ``(minimum, cap)`` for a development run with reduced sizes (``scorer.pilot_sample_size``)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}")
    skind = KINDS[kind]
    drawn = _take(next_batch, pilot)
    ss = scorer.pilot_sample_size(blind(drawn), skind, bounds)
    target = max(ss.n, pilot)
    short = len(drawn) < pilot
    if not short and target > len(drawn):
        more = _take(next_batch, target - len(drawn))
        drawn += more
        short = len(drawn) < target
    notes = []
    if ss.underpowered:
        notes.append(f"cap {ss.cap} bound (formula wanted {ss.inflated_n}): the edit is reported as underpowered")
    if short:
        notes.append(f"source ran dry at {len(drawn)} pairs, target was {target}")
    return PilotRun(kind=kind, pairs=drawn, pilot_pairs=min(pilot, len(drawn)), sample_size=ss, target=target,
                    short=short, note="; ".join(notes) or None)


@dataclass
class ScreenResult:
    stopped: bool                    # a look was significant
    look: Optional[int]              # the look it stopped at
    pairs: list
    p_value: float
    effect: float
    per_look_alpha: float
    looks_run: list = field(default_factory=list)   # [(look, p)]
    note: str = "screening only: not valid for the pre-registered tests"

    @property
    def n(self) -> int:
        return len(self.pairs)


def screen_sequential(next_batch: NextBatch, *, looks: Sequence[int] = (100, 200, 400), alpha: float = 0.05,
                      alternative: str = "two-sided") -> ScreenResult:
    """Screening rule: at each look test the pairs so far at ``alpha / len(looks)`` and stop at the first hit.

    Same rule as ``stats.sequential_mcnemar`` but it draws pairs only as far as it needs to, so an early stop saves
    the later sessions. Overall false-positive rate under the null <= alpha (Bonferroni). NOT for Test 2.
    """
    looks = sorted(looks)
    per = alpha / len(looks)
    drawn: list[Pair] = []
    ran = []
    p, eff = float("nan"), float("nan")
    for look in looks:
        drawn += _take(next_batch, look - len(drawn))
        if len(drawn) < look:
            break                                   # the source ran dry: the look cannot be made
        p = stats.mcnemar_exact(drawn, alternative)
        eff = stats.paired_rate_difference(drawn)
        ran.append((look, p))
        if p < per:
            return ScreenResult(True, look, drawn, p, eff, per, ran)
    return ScreenResult(False, None, drawn, p, eff, per, ran)
