"""Scorer (micro-phase 3.3): session logs in, the pre-registered Test 2 numbers and verdicts out.

Pure Python on log records (dicts, ``docs/logs.md``). No browser, no model. Statistics come from
``ecosim.evaluation.stats``; nothing is re-implemented here. Every definition, and every choice that goes beyond the
text of ``docs/PREREGISTRATION.md``, is in ``docs/scoring.md``.

The scorer reports; the human decides.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from statistics import NormalDist, median
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

from ecosim.evaluation import stats

MOCK_LABEL = "mock store, simulated shoppers, no human data"
CI_LABEL = ("95% nominal interval (paired bootstrap, percentile); coverage not checked by simulation for this "
            "interval (A3 found about 91% for 44-user BCa intervals)")
WILSON_LABEL = "95% Wilson interval, nominal"

ERROR_CUTOFF = 0.05             # A4: MORE than this share of sessions ending in error on either side = unusable
STEP_CAP_WARN = 0.20            # §4d: warn if MORE than this share of sessions hit step_cap
MDE = 0.10                      # §4b
MARGIN = 0.05                   # §4c, A3
SAMPLE_INFLATION = 1.10         # A3
DEFECT_BOUNDS = (100, 250)      # §4b
INVARIANCE_BOUNDS = (100, 300)  # §4c
ENDS = ("leave", "step_cap", "checkout", "error")
ENDS_ALL = ENDS + ("other",)    # any ending outside the known four is counted as "other", never dropped
PILOT_PAIRS = 100               # §4: every edit comparison runs at least this many pairs
NULL_PAIRS = 300                # §4a requested pairs
DETERMINISM_PAIRS = 50
MIN_SHARE_4A = 0.90             # A6: 4a needs at least 90% of its requested pairs (270 of 300, 45 of 50) or is incomplete
LOW_EXPOSURE = 0.10             # A6: a neutral edit with a smaller exposed share is labelled "low exposure"
PRICE_EDIT = "hide-price"       # §4b criterion 3: this defect must be one of the passes
STORE_SLUG = "tamsin-hollow"
PRICE_PATTERN = r"price|\$|\bcost|shipping|discount|\bsale\b|compare|\bdeal|\bfree\b"

Selector = Union[str, dict, Callable[[dict], bool], None]
Pair = tuple[int, int]


class DuplicateSessions(ValueError):
    """Two selected sessions on one side share a pairing key. Never resolved by file order."""


class ExtraRecords(ValueError):
    """Sessions are on disk for personas the stage never attempted (A6): an error, never silently included."""


class MixedProvenance(ValueError):
    """The sessions of one comparison were not all run with the same model and prompt commit."""


def edit_roles(store_slug: str = STORE_SLUG, manifest_path: Optional[Path] = None) -> dict:
    """The pre-registered edit names by role, read from the store's frozen ``edits/manifest.json`` (4.1):
    ``{"mechanical": str, "defects": tuple, "invariance": tuple}``."""
    path = Path(manifest_path) if manifest_path else (
        Path(__file__).resolve().parents[2] / "stores" / store_slug / "edits" / "manifest.json")
    edits = json.loads(path.read_text())["edits"]
    by = {}
    for e in edits:
        by.setdefault(e["role"], []).append(e["name"])
    mech, d, inv = by.get("4b-mechanical", []), by.get("4b-behavioural", []), by.get("4c-neutral", [])
    if len(mech) != 1 or len(d) != 3 or len(inv) != 3 or PRICE_EDIT not in d:
        raise ValueError(f"{path}: expected 1 mechanical, 3 behavioural (incl. {PRICE_EDIT}) and 3 neutral edits, "
                         f"got {by}")
    return {"mechanical": mech[0], "defects": tuple(d), "invariance": tuple(inv)}


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------

def _num(x: float) -> Optional[float]:
    """NaN / inf become None so results are JSON-safe and never print as 'nan'."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return x


def _ci(pairs: list[Pair], level: float, n_boot: int, seed: int) -> Optional[tuple[float, float]]:
    lo, hi = stats.paired_bootstrap_ci(pairs, level, n_boot, seed)
    return None if not (math.isfinite(lo) and math.isfinite(hi)) else (lo, hi)


def wilson(k: int, n: int, z: float = 1.959964) -> Optional[tuple[float, float]]:
    """Wilson score interval for a proportion; None when n = 0."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _rate(k: int, n: int) -> Optional[float]:
    return k / n if n else None


def _pct_s(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _out(rec: dict) -> dict:
    return rec.get("outcome") or {}


def _errored(rec: dict) -> bool:
    return _out(rec).get("end") == "error"


def outcome_value(rec: dict, outcome: str) -> int:
    """Binary outcome of one session. See docs/scoring.md section 1."""
    o = _out(rec)
    if outcome in ("first_step", "add_to_cart"):
        return 1 if o.get(outcome) else 0
    if outcome == "reached_checkout":
        return 1 if o.get("reached_checkout") else 0
    if outcome in ENDS:
        return 1 if o.get("end") == outcome else 0
    raise ValueError(f"unknown outcome {outcome!r}")


def _label(rec: dict) -> str:
    v, e = rec.get("page_version"), rec.get("edit")
    return v if e is None else f"{v}:{e}"


def min_pairs_4a(requested: int) -> int:
    """A6: the fewest scored pairs a 4a check needs (90% of what it asked for, rounded up)."""
    return math.ceil(MIN_SHARE_4A * requested - 1e-9)


def _pid(rec: dict) -> str:
    return (rec.get("persona") or {}).get("persona_id")


def _matcher(spec: Selector, edit: Optional[str] = None, side: str = "b") -> Callable[[dict], bool]:
    """str -> page_version; dict -> every field equal (None means must be None); callable -> itself.

    ``edit`` narrows B to that edit; A (side 'a') may carry no edit or the same edit."""
    if spec is None:
        base: Callable[[dict], bool] = lambda r: True
    elif callable(spec):
        base = spec
    elif isinstance(spec, str):
        base = lambda r, s=spec: r.get("page_version") == s
    else:
        base = lambda r, d=dict(spec): all(r.get(k) == v for k, v in d.items())
    if edit is None:
        return base
    if side == "b":
        return lambda r: base(r) and r.get("edit") == edit
    return lambda r: base(r) and r.get("edit") in (None, edit)


def _key(rec: dict, match: str):
    p = rec.get("persona") or {}
    pid = p.get("persona_id") or f"seed-{rec.get('seed')}"
    return (pid, rec.get("seed")) if match == "persona_seed" else (pid,)


def _path(rec: dict) -> list:
    return [(s.get("action") or {}).get("type") if s.get("action") else None for s in rec.get("steps", [])], \
           [(s.get("action") or {}).get("target") if s.get("action") else None for s in rec.get("steps", [])]


# ---------------------------------------------------------------------------------------------------------------
# funnel
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class Funnel:
    label: str
    sessions: int
    first_step_rate: Optional[float]
    first_step_ci: Optional[tuple]
    add_to_cart_rate: Optional[float]
    reached_checkout_rate: Optional[float]
    leave_rate: Optional[float]
    endings: dict
    median_steps_to_first_step: Optional[float]
    leave_by_section: dict
    mean_steps: Optional[float]
    error_share: Optional[float]

    def to_dict(self) -> dict:
        return asdict(self)


def _endings(c: Counter) -> dict:
    d = {e: c.get(e, 0) for e in ENDS}
    d["other"] = sum(v for k, v in c.items() if k not in ENDS)
    return d


def funnel(records: Iterable[dict], baseline_crowd: Optional[str] = None) -> dict[str, Funnel]:
    """Per page version (label 'A', 'B', or 'B:<edit>'): the descriptive funnel over ALL sessions, errors included.
    With ``baseline_crowd`` given, only that crowd is 'A' / 'B:<edit>'; every other crowd (the determinism and null
    re-runs) gets its own row, ``<crowd_id> (A)``, so the baseline is never pooled with its own re-runs."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        lab = _label(r)
        if baseline_crowd is not None and r.get("crowd_id") != baseline_crowd:
            lab = f"{r.get('crowd_id')} ({lab})"
        groups.setdefault(lab, []).append(r)
    result = {}
    for label in sorted(groups):
        rs = groups[label]
        n = len(rs)
        fs = sum(outcome_value(r, "first_step") for r in rs)
        ends = Counter(_out(r).get("end") for r in rs)
        sec = Counter((_out(r).get("section") or "(none)") for r in rs if _out(r).get("end") == "leave")
        first_at = [_out(r)["first_step_at"] + 1 for r in rs
                    if _out(r).get("first_step") and _out(r).get("first_step_at") is not None]
        result[label] = Funnel(
            label=label, sessions=n, first_step_rate=_rate(fs, n), first_step_ci=wilson(fs, n),
            add_to_cart_rate=_rate(sum(outcome_value(r, "add_to_cart") for r in rs), n),
            reached_checkout_rate=_rate(sum(outcome_value(r, "reached_checkout") for r in rs), n),
            leave_rate=_rate(ends.get("leave", 0), n),
            endings=_endings(ends),
            median_steps_to_first_step=float(median(first_at)) if first_at else None,
            leave_by_section=dict(sorted(sec.items(), key=lambda kv: (-kv[1], kv[0]))),
            mean_steps=sum(len(r.get("steps", [])) for r in rs) / n if n else None,
            error_share=_rate(ends.get("error", 0), n))
    return result


# ---------------------------------------------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class PairSet:
    """Paired sessions plus everything that was NOT paired, so nothing is dropped silently."""
    outcome: str
    pairs: list
    keys: list
    a_records: list
    b_records: list
    n_a: int                  # sessions selected on side A
    n_b: int
    unpaired_a: list          # keys present only on A
    unpaired_b: list
    excluded_error: list      # keys of pairs dropped because a side ended in error
    errors_a: int             # error sessions among selected A / B (before pairing)
    errors_b: int
    duplicates: int           # extra sessions sharing a key (first kept)
    error_rule: str
    n_matched: int = 0        # keys present on both sides, before any error exclusion
    matched_errors_a: int = 0     # error sessions among those matched keys, per side (A4's 5% cutoff)
    matched_errors_b: int = 0
    models: tuple = ()        # distinct ``model`` / ``prompt_commit`` values over every selected session (one each)
    prompt_commits: tuple = ()
    attempted: Optional[int] = None       # personas the stage attempted (given by the runner), else None
    attempted_errors_a: int = 0           # A sessions among the attempted that ended in error (incl. never forked)
    never_forked_errors_a: int = 0        # of those, the ones with no B session at all (the baseline errored)

    @property
    def n(self) -> int:
        return len(self.pairs)

    @property
    def error_share_a(self) -> Optional[float]:
        """Share of A sessions that errored. With the attempted set known (A6) this covers EVERY attempted persona,
        including those whose baseline errored and so were never forked (they have no B session to pair with)."""
        if self.attempted is not None:
            return _rate(self.attempted_errors_a, self.n_a)
        return _rate(self.matched_errors_a, self.n_matched)

    @property
    def error_share_b(self) -> Optional[float]:
        return _rate(self.matched_errors_b, self.n_matched)

    @property
    def unusable(self) -> bool:
        """A4: the comparison is unusable if MORE than 5% of the compared sessions on either side ended in error.
        Measured over the sessions whose key is on both sides (the ones a pair could be made from)."""
        return any(x is not None and x > ERROR_CUTOFF for x in (self.error_share_a, self.error_share_b))

    @property
    def unusable_text(self) -> str:
        return (f"unusable: {_pct_s(self.error_share_a)} of A sessions and {_pct_s(self.error_share_b)} of B sessions "
                f"ended in error (A4 limit: {ERROR_CUTOFF * 100:.0f}% on either side); not interpreted, re-run "
                "after the cause is fixed")

    def counts(self) -> dict:
        return {"pairs": self.n, "a_sessions": self.n_a, "b_sessions": self.n_b,
                "unpaired_a": len(self.unpaired_a), "unpaired_b": len(self.unpaired_b),
                "excluded_error_pairs": len(self.excluded_error), "errors_a": self.errors_a,
                "errors_b": self.errors_b, "duplicate_sessions": self.duplicates, "error_rule": "pairs with an errored side are dropped",
                "models": list(self.models), "prompt_commits": list(self.prompt_commits),
                "matched": self.n_matched, "matched_errors_a": self.matched_errors_a,
                "matched_errors_b": self.matched_errors_b, "unusable": self.unusable,
                "attempted": self.attempted, "attempted_errors_a": self.attempted_errors_a,
                "baseline_errors_never_forked": self.never_forked_errors_a}


def pairs(records: Iterable[dict], a: Selector = "A", b: Selector = "B", outcome: str = "first_step", *,
          edit: Optional[str] = None, match: str = "persona_seed", exposed_only: bool = False,
          attempted: Optional[Iterable[str]] = None) -> PairSet:
    """Pair sessions of selection ``a`` with selection ``b``.

    ``match='persona_seed'`` pairs on (persona_id, seed) (shared seeds); ``'persona'`` pairs on persona_id only (A/A
    re-runs with fresh seeds). A pair is dropped (and counted) if either session ended in ``error``. Raises
    ``DuplicateSessions`` if two selected sessions on one side share a key, ``ValueError`` if a session is on both
    sides, and ``MixedProvenance`` if the selected sessions used more than one model or prompt commit.
    ``exposed_only`` keeps pairs whose B session has ``first_exposure_step`` set: a SECONDARY breakdown only.
    ``attempted``: the persona ids the stage attempted (A6). Side A is cut to them, and a B session for any other
    persona raises ``ExtraRecords``; the A4 error share then covers every attempted persona.
    """
    if match not in ("persona_seed", "persona"):
        raise ValueError("match must be 'persona_seed' or 'persona'")
    recs = list(records)
    fa, fb = _matcher(a, edit, "a"), _matcher(b, edit, "b")
    sel_a = [r for r in recs if fa(r)]
    sel_b = [r for r in recs if fb(r)]
    att = None if attempted is None else set(attempted)
    if att is not None:
        extra = sorted({_pid(r) for r in sel_b if _pid(r) not in att})
        if extra:
            raise ExtraRecords(f"{len(extra)} sessions on side B are for personas the stage did not attempt "
                               f"(e.g. {extra[0]}); delete them or re-run: extra records are never scored")
        sel_a = [r for r in sel_a if _pid(r) in att]
    shared = {r.get("session_id") for r in sel_a} & {r.get("session_id") for r in sel_b}
    shared.discard(None)
    if shared:
        raise ValueError(f"{len(shared)} sessions are on both sides of the comparison (a session cannot be paired "
                         f"with itself); e.g. {sorted(shared)[0]}. Scope the selections by crowd_id.")
    dup_keys: list = []

    def index(rs: list[dict], side: str) -> dict:
        d: dict = {}
        for r in rs:
            k = _key(r, match)
            if k in d:
                dup_keys.append((side, k, r.get("session_id")))
            else:
                d[k] = r
        return d

    ia, ib = index(sel_a, "A"), index(sel_b, "B")
    if dup_keys:
        raise DuplicateSessions(f"{len(dup_keys)} duplicate pairing keys (a retry or a pooled crowd?); first: "
                                f"{dup_keys[0]}. Resolve them in the data; the scorer never picks one by file order.")
    models = tuple(sorted({str(r.get("model")) for r in sel_a + sel_b}))
    pcs = tuple(sorted({str(r.get("prompt_commit")) for r in sel_a + sel_b}))
    if len(models) > 1 or len(pcs) > 1:
        raise MixedProvenance(f"sessions of one comparison differ in model {list(models)} or prompt commit "
                              f"{list(pcs)}")
    keys = [k for k in ia if k in ib]
    out_pairs, out_keys, ra, rb, excl = [], [], [], [], []
    for k in keys:
        x, y = ia[k], ib[k]
        if _errored(x) or _errored(y):
            excl.append(k)
            continue
        if exposed_only and y.get("first_exposure_step") is None:
            continue
        out_pairs.append((outcome_value(x, outcome), outcome_value(y, outcome)))
        out_keys.append(k)
        ra.append(x)
        rb.append(y)
    return PairSet(outcome=outcome, pairs=out_pairs, keys=out_keys, a_records=ra, b_records=rb,
                   n_a=len(sel_a), n_b=len(sel_b), unpaired_a=[k for k in ia if k not in ib],
                   unpaired_b=[k for k in ib if k not in ia], excluded_error=excl,
                   errors_a=sum(_errored(r) for r in sel_a), errors_b=sum(_errored(r) for r in sel_b),
                   duplicates=0, error_rule="exclude", n_matched=len(keys),
                   matched_errors_a=sum(_errored(ia[k]) for k in keys),
                   matched_errors_b=sum(_errored(ib[k]) for k in keys), models=models, prompt_commits=pcs,
                   attempted=None if att is None else len(att), attempted_errors_a=sum(_errored(r) for r in sel_a),
                   never_forked_errors_a=sum(1 for k in ia if k not in ib and _errored(ia[k])))


# ---------------------------------------------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class Effect:
    outcome: str
    n: int
    rate_a: Optional[float]
    rate_b: Optional[float]
    diff: Optional[float]            # B - A
    ci: Optional[tuple]
    ci_label: str
    n01: int                         # B only
    n10: int                         # A only
    discordance: Optional[float]
    p_two_sided: float
    p_b_lower: float                 # one-sided: B's rate is lower
    p_b_higher: float

    def to_dict(self) -> dict:
        return asdict(self)


def effect(pairs_: list[Pair], outcome: str = "first_step", level: float = 0.95, n_boot: int = 10000,
           seed: int = 0) -> Effect:
    n = len(pairs_)
    _, n01, n10, _ = stats.pair_counts(pairs_)
    return Effect(
        outcome=outcome, n=n,
        rate_a=_rate(sum(a for a, _ in pairs_), n), rate_b=_rate(sum(b for _, b in pairs_), n),
        diff=_num(stats.paired_rate_difference(pairs_)) if n else None, ci=_ci(pairs_, level, n_boot, seed),
        ci_label=CI_LABEL, n01=n01, n10=n10, discordance=stats.discordance(pairs_) if n else None,
        p_two_sided=stats.mcnemar_exact(pairs_, "two-sided"), p_b_lower=stats.mcnemar_exact(pairs_, "less"),
        p_b_higher=stats.mcnemar_exact(pairs_, "greater"))


SECONDARY = ("add_to_cart", "leave", "reached_checkout", "step_cap")


@dataclass
class Comparison:
    a: str
    b: str
    edit: Optional[str]
    match: str
    primary: Effect
    secondary: dict
    steps_to_first_step: dict
    pairing: dict
    exposure: dict
    exposed_only: Optional[Effect]   # SECONDARY breakdown: pairs whose B session was exposed
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _steps_to_first(ps: PairSet) -> dict:
    """Median steps to the first step per side, and the paired mean difference among pairs where both reached it."""
    ds, ma, mb = [], [], []
    for x, y in zip(ps.a_records, ps.b_records):
        ox, oy = _out(x), _out(y)
        if ox.get("first_step") and oy.get("first_step") and ox.get("first_step_at") is not None \
                and oy.get("first_step_at") is not None:
            ma.append(ox["first_step_at"] + 1)
            mb.append(oy["first_step_at"] + 1)
            ds.append(oy["first_step_at"] - ox["first_step_at"])
    return {"n_both_reached": len(ds), "median_a": float(median(ma)) if ma else None,
            "median_b": float(median(mb)) if mb else None,
            "mean_paired_diff": sum(ds) / len(ds) if ds else None}


def compare(records: Iterable[dict], a: Selector, b: Selector, *, edit: str, match: str = "persona_seed",
            n_boot: int = 10000, seed: int = 0, attempted: Optional[Iterable[str]] = None) -> Comparison:
    """B - A on the primary outcome (all pairs), with secondary outcomes and the exposure breakdown. ``edit`` is
    required: B is narrowed to that one edit, so a comparison never pools several edits' sessions."""
    if not edit:
        raise ValueError("compare needs an explicit edit name")
    recs = list(records)
    outcome = "first_step"
    att = None if attempted is None else list(attempted)
    ps = pairs(recs, a, b, outcome, edit=edit, match=match, attempted=att)
    sec = {o: effect(pairs(recs, a, b, o, edit=edit, match=match, attempted=att).pairs, o, 0.95, n_boot, seed)
           for o in SECONDARY}
    nb = len(ps.b_records)
    exposed = sum(1 for r in ps.b_records if r.get("first_exposure_step") is not None)
    exp_ps = pairs(recs, a, b, outcome, edit=edit, match=match, exposed_only=True, attempted=att)
    notes = []
    if ps.errors_a or ps.errors_b:
        notes.append(f"{ps.errors_a + ps.errors_b} error sessions ({ps.errors_a} on A, {ps.errors_b} on B); "
                     f"{len(ps.excluded_error)} pairs dropped")
    if ps.unpaired_a or ps.unpaired_b:
        notes.append(f"unpaired personas: {len(ps.unpaired_a)} only on A, {len(ps.unpaired_b)} only on B (not scored)")
    return Comparison(
        a=str(a), b=str(b), edit=edit, match=match, primary=effect(ps.pairs, outcome, 0.95, n_boot, seed),
        secondary=sec, steps_to_first_step=_steps_to_first(ps), pairing=ps.counts(),
        exposure={"b_sessions_paired": nb, "b_exposed": exposed, "b_never_exposed": nb - exposed,
                  "share_exposed": _rate(exposed, nb)},
        exposed_only=effect(exp_ps.pairs, outcome, 0.95, n_boot, seed) if exp_ps.n else None, notes=notes)


# ---------------------------------------------------------------------------------------------------------------
# §4a
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class NullSymmetryResult:
    n: int
    n01: int
    n10: int
    p_value: Optional[float]
    threshold: float
    passed: bool
    verdict: str
    effect: Effect
    pairing: dict
    requested: int = NULL_PAIRS
    required: int = 0                # A6: pairs needed before it can pass (90% of requested)
    incomplete: bool = False         # fewer scored pairs than required: not a pass, not a fail

    def to_dict(self) -> dict:
        return asdict(self)


def aa_null_symmetry(records: Iterable[dict], a: Selector, b: Selector, *, match: str = "persona",
                     n_boot: int = 10000, seed: int = 0, requested: int = NULL_PAIRS,
                     attempted: Optional[Iterable[str]] = None) -> NullSymmetryResult:
    """§4a: two-sided exact binomial on the A-only / B-only split of the unedited re-run. Pass iff p >= 0.05.

    Pairs on persona alone (``match='persona'``) because the pre-registered re-run uses fresh seeds. ``a`` and ``b``
    have no defaults: scope both by ``crowd_id`` (the re-run must not be pooled with the baseline)."""
    ps = pairs(records, a, b, "first_step", match=match, attempted=attempted)
    p = stats.null_symmetry_test(ps.pairs)
    e = effect(ps.pairs, "first_step", 0.95, n_boot, seed)
    need = min_pairs_4a(requested)
    incomplete = ps.n < need
    ok = ps.n > 0 and not incomplete and p >= 0.05 and not ps.unusable
    verdict = ps.unusable_text if ps.unusable else (
        f"incomplete ({ps.n} scored pairs of {requested} requested; A6 needs at least {need}): not a pass"
        if incomplete else (
        ("pass (pipeline check: zero discordant pairs on the first-step outcome; this passes the test but says "
         "nothing about the shopper's own noise)" if e.n01 + e.n10 == 0 else "pass") if ok
        else "fail (the unedited crowd differs from itself: Phase 4 stops)"))
    return NullSymmetryResult(n=ps.n, n01=e.n01, n10=e.n10, p_value=p if ps.n else None, threshold=0.05,
                              passed=ok, verdict=verdict, effect=e, pairing=ps.counts(), requested=requested,
                              required=need, incomplete=incomplete and not ps.unusable)


@dataclass
class DeterminismResult:
    n: int
    outcome_differs: int
    outcome_rate: Optional[float]
    sequence_differs: int
    sequence_rate: Optional[float]
    verdict: str
    pairing: dict
    requested: int = DETERMINISM_PAIRS
    required: int = 0                # A6: 90% of requested
    incomplete: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def determinism_rate(records: Iterable[dict], a: Selector, b: Selector, *, match: str = "persona_seed",
                     requested: int = DETERMINISM_PAIRS, attempted: Optional[Iterable[str]] = None
                     ) -> DeterminismResult:
    """§4a determinism: same page, same seed. Share of pairs whose first_step outcome differs, and share whose whole
    action sequence (type and target at every step) differs. Reported both; no pass/fail in the pre-registration."""
    ps = pairs(records, a, b, "first_step", match=match, attempted=attempted)
    od = sum(1 for x, y in ps.pairs if x != y)
    sd = sum(1 for x, y in zip(ps.a_records, ps.b_records) if _path(x) != _path(y))
    n = ps.n
    need = min_pairs_4a(requested)
    incomplete = n < need
    verdict = ps.unusable_text if ps.unusable else (
        f"incomplete ({n} scored pairs of {requested} requested; A6 needs at least {need}): not a pass"
        if incomplete else "no pairs" if n == 0 else (
            "deterministic: 0 pairs differ" if sd == 0 else
            f"nondeterministic: {sd} of {n} action sequences differ; part of every comparison's noise"))
    return DeterminismResult(n=n, outcome_differs=od, outcome_rate=_rate(od, n), sequence_differs=sd,
                             sequence_rate=_rate(sd, n), verdict=verdict, pairing=ps.counts(), requested=requested,
                             required=need, incomplete=incomplete and not ps.unusable)


# ---------------------------------------------------------------------------------------------------------------
# sample size (blinded pilot)
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class SampleSize:
    kind: str
    pilot_pairs: int
    discordance: Optional[float]
    formula_n: int
    inflated_n: int
    minimum: int
    cap: int
    n: int
    clamped: Optional[str]           # 'minimum', 'cap' or None
    underpowered: bool               # the cap binds: the edit is reported as underpowered

    def to_dict(self) -> dict:
        return asdict(self)


def pilot_sample_size(pilot_pairs: list[Pair], kind: str = "defect",
                      bounds: Optional[tuple] = None) -> SampleSize:
    """Blinded re-estimate. Uses ONLY ``stats.discordance`` (direction-blind), never the sign of the effect.
    ``bounds``: ``(minimum, cap)`` in place of the pre-registered ones. Only a development run with reduced sizes
    passes it (the Test 2 runner refuses reduced sizes otherwise); the result records the bounds used."""
    if kind not in ("defect", "invariance"):
        raise ValueError("kind must be 'defect' or 'invariance'")
    d = stats.discordance(pilot_pairs) if len(pilot_pairs) else 0.0
    if kind == "defect":
        lo, hi = bounds or DEFECT_BOUNDS
        raw = stats.n_for_mcnemar_power(d, MDE, alpha=0.05 / 3, power=0.80, one_sided=True)
    else:
        lo, hi = bounds or INVARIANCE_BOUNDS
        raw = stats.n_for_tost_power(d, MARGIN, 0.05, 0.80)
    inflated = math.ceil(raw * SAMPLE_INFLATION - 1e-9)
    n = min(max(inflated, lo), hi)
    return SampleSize(kind=kind, pilot_pairs=len(pilot_pairs), discordance=d, formula_n=raw, inflated_n=inflated,
                      minimum=lo, cap=hi, n=n, clamped="minimum" if inflated < lo else "cap" if inflated > hi else None,
                      underpowered=inflated > hi)


# ---------------------------------------------------------------------------------------------------------------
# shared by 4b and 4c
# ---------------------------------------------------------------------------------------------------------------

FAMILY_ALPHA = 0.05


def _required(ss: Optional["SampleSize"]) -> int:
    """Pairs an edit must have before it is interpreted: the pilot's target, or the pilot size if none was run."""
    return ss.n if ss is not None else PILOT_PAIRS


def _holm_levels(names: list, pvals: list, alpha: float = FAMILY_ALPHA) -> dict:
    """The Holm level each hypothesis was tested at. A hypothesis is only tested while every smaller p was rejected:
    the first non-rejection is tested (at its level) and every later one is not tested (None)."""
    m = len(names)
    out, tested = {}, True
    for rank, i in enumerate(sorted(range(m), key=lambda k: pvals[k])):
        if tested:
            out[names[i]] = alpha / (m - rank)
            if pvals[i] > alpha / (m - rank):
                tested = False
        else:
            out[names[i]] = None
    return out


# ---------------------------------------------------------------------------------------------------------------
# §4b defects
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class DefectResult:
    edit: Optional[str]
    n: int
    effect: Effect
    p_value: float                   # one-sided exact McNemar, B lower
    threshold: Optional[float]       # level it was tested at (None: not tested, an earlier Holm step failed)
    passed: bool
    verdict: str
    direction_ok: bool
    expected: str
    pairing: dict
    required_n: int = PILOT_PAIRS
    incomplete: bool = False         # fewer pairs than required: never interpreted, never a pass
    underpowered: bool = False       # the pair cap bound the sample size
    sample_size: Optional[dict] = None
    outcome: str = "first_step"      # the outcome this test was scored on (A6: the mechanical check uses add_to_cart)
    outcome_why: str = ""            # why that outcome, printed in the report

    def to_dict(self) -> dict:
        return asdict(self)


OUTCOME_WORDS = {"first_step": "first-step", "add_to_cart": "add-to-cart"}
MECHANICAL_OUTCOME = "add_to_cart"
MECHANICAL_PAIRS = 100           # A6: fixed
MECHANICAL_WHY = ("A6: scored on the add-to-cart rate because `remove-add-to-cart` removes only that button; the "
                  "first-step outcome also counts option selects and checkout controls, which remain, so it cannot "
                  "move by construction. One-sided, expected down, alpha 0.05, a fixed 100 pairs, outside the Holm "
                  "family.")


def _defect(ps: PairSet, edit: Optional[str], threshold: Optional[float], passed: bool, e: Effect, p: float,
            ss: Optional["SampleSize"] = None, outcome: str = "first_step", outcome_why: str = "",
            required: Optional[int] = None) -> DefectResult:
    word = OUTCOME_WORDS[outcome]
    req, under = (_required(ss) if required is None else required), bool(ss and ss.underpowered)
    incomplete = ps.n_matched < req           # pairs RUN (errored ones included), not pairs scored
    direction = e.diff is not None and e.diff < 0
    if ps.unusable:
        v, passed = ps.unusable_text, False
    elif incomplete:
        v, passed = f"incomplete ({ps.n_matched} of {req} required pairs run): not interpreted", False
    elif passed:
        v = f"pass: {word} rate fell significantly"
    elif e.diff is not None and e.diff > 0 and e.p_b_higher <= 0.05:
        v = "fail: rate moved the WRONG way (higher on the edited page)"
    else:
        v = "fail: no significant fall"
    if outcome_why:
        v += f" [outcome: {outcome}; {outcome_why}]"
    if under and not ps.unusable and not incomplete and not passed:
        v += (f"; underpowered: the pair cap ({ss.cap}) bound the sample size (the formula wanted {ss.inflated_n}), "
              "so a real fall may have been missed")
    return DefectResult(edit=edit, n=ps.n, effect=e, p_value=p, threshold=threshold, passed=passed, verdict=v,
                        direction_ok=direction, expected=f"{word} rate down (B lower)", pairing=ps.counts(),
                        required_n=req, incomplete=incomplete, underpowered=under,
                        sample_size=ss.to_dict() if ss else None, outcome=outcome, outcome_why=outcome_why)


def defect_test(records: Iterable[dict], edit: str, a: Selector = "A", b: Selector = "B", *,
                sample_size: Optional["SampleSize"] = None, match: str = "persona_seed", n_boot: int = 10000,
                seed: int = 0, attempted: Optional[Iterable[str]] = None) -> DefectResult:
    """§4b: one-sided exact McNemar at 0.05, expected direction B lower, on ONE named edit. Used for the mechanical
    check (tested alone); the behavioural defects are one Holm family (``defect_family``)."""
    if not edit:
        raise ValueError("defect_test needs an explicit edit name")
    ps = pairs(records, a, b, "first_step", edit=edit, match=match, attempted=attempted)
    e = effect(ps.pairs, "first_step", 0.95, n_boot, seed)
    return _defect(ps, edit, 0.05, ps.n > 0 and e.p_b_lower <= 0.05, e, e.p_b_lower, sample_size)


def mechanical_check(records: Iterable[dict], edit: str, a: Selector = "A", b: Selector = "B", *,
                     match: str = "persona_seed", n_boot: int = 10000, seed: int = 0,
                     sample_size: Optional["SampleSize"] = None,
                     attempted: Optional[Iterable[str]] = None, required: int = MECHANICAL_PAIRS) -> DefectResult:
    """§4b mechanical check (plumbing only; must pass; reported separately; a fixed 100 pairs), amendment A6: scored on
    the ADD-TO-CART rate, one-sided (B lower), alpha 0.05, outside the Holm family. ``remove-add-to-cart`` removes
    only the Add to cart button, so the first-step outcome (which also counts option selects and checkout controls)
    cannot fall by construction. ``sample_size`` is accepted for call compatibility and ignored: the count is fixed.
    ``required``: the pairs that must have run, 100 as registered; only a development run with a reduced
    ``mechanical_pairs`` passes another number (the Test 2 runner refuses reduced sizes otherwise)."""
    if not edit:
        raise ValueError("mechanical_check needs an explicit edit name")
    ps = pairs(records, a, b, MECHANICAL_OUTCOME, edit=edit, match=match, attempted=attempted)
    e = effect(ps.pairs, MECHANICAL_OUTCOME, 0.95, n_boot, seed)
    return _defect(ps, edit, 0.05, ps.n > 0 and e.p_b_lower <= 0.05, e, e.p_b_lower, None,
                   MECHANICAL_OUTCOME, MECHANICAL_WHY, required=required)


@dataclass
class DefectFamily:
    alpha: float
    results: dict
    holm_rejected: dict

    def passed(self, edit: str) -> bool:
        return self.results[edit].passed

    def to_dict(self) -> dict:
        return asdict(self)


def defect_family(records: Iterable[dict], edits: list[str], a: Selector = "A", b: Selector = "B", *,
                  sample_sizes: Optional[dict] = None, match: str = "persona_seed", n_boot: int = 10000,
                  seed: int = 0, attempted: Optional[dict] = None) -> DefectFamily:
    """§4b: Holm across the behavioural defects at 0.05. ``passed`` is Holm's step-down decision; ``threshold`` is the
    level the edit was tested at, or None if an earlier step failed so it was never tested. An unusable or
    incomplete edit enters Holm with p = 1 and cannot pass."""
    recs = list(records)
    ssz = sample_sizes or {}
    att = attempted or {}
    sets = {ed: pairs(recs, a, b, "first_step", edit=ed, match=match, attempted=att.get(ed)) for ed in edits}
    effs = {ed: effect(sets[ed].pairs, "first_step", 0.95, n_boot, seed) for ed in edits}
    ok = {ed: sets[ed].n_matched >= _required(ssz.get(ed)) and not sets[ed].unusable for ed in edits}
    ps_ = [(effs[ed].p_b_lower if ok[ed] else 1.0) for ed in edits]
    flags = stats.holm(ps_, FAMILY_ALPHA)
    thr = _holm_levels(list(edits), ps_)
    res = {ed: _defect(sets[ed], ed, thr[ed], bool(f) and ok[ed], effs[ed], p, ssz.get(ed))
           for ed, f, p in zip(edits, flags, ps_)}
    return DefectFamily(alpha=FAMILY_ALPHA, results=res, holm_rejected={ed: bool(f) and ok[ed]
                                                                        for ed, f in zip(edits, flags)})


# ---------------------------------------------------------------------------------------------------------------
# §4c invariance
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class InvarianceResult:
    edit: Optional[str]
    n: int
    classification: str              # pass | fail | inconclusive | unusable (A4, more than 5% errors) | incomplete
    verdict: str
    effect: Effect
    p_two_sided: float
    fail_threshold: Optional[float]  # Holm level the fail test ran at (None: not tested)
    tost: dict
    margin: float
    pipeline_check: bool             # zero discordant pairs on the first-step outcome
    exposed_share: Optional[float]
    underpowered: bool               # the pair cap bound the sample size
    required_n: int
    pairing: dict
    incomplete: bool = False
    holm_adjusted: bool = True
    sample_size: Optional[dict] = None
    low_exposure: bool = False       # exposed share below 10%: most B sessions are unchanged baseline copies

    def to_dict(self) -> dict:
        return asdict(self)


def _invariance(ps: PairSet, edit: Optional[str], cls: str, fail_thr: Optional[float], e: Effect,
                ss: Optional["SampleSize"] = None, holm_adjusted: bool = True) -> InvarianceResult:
    t = stats.tost_paired(ps.pairs, MARGIN, 0.05)
    req, under = _required(ss), bool(ss and ss.underpowered)
    incomplete = ps.n_matched < req           # pairs RUN (errored ones included), not pairs scored
    pipeline = ps.n > 0 and e.n01 + e.n10 == 0
    exposed = sum(1 for r in ps.b_records if r.get("first_exposure_step") is not None)
    if ps.unusable:
        cls, v = "unusable", ps.unusable_text
    elif incomplete:
        cls, v = "incomplete", f"incomplete ({ps.n_matched} of {req} required pairs run): not interpreted"
        if pipeline:
            v += " (zero discordant pairs so far)"
    elif pipeline:
        cls = "pass"                                  # A4: zero discordance counts as a pass, labelled
        v = (f"pass (pipeline check: zero discordant pairs on the first-step outcome in all {ps.n} pairs; counts as "
             "a pass under A4; says nothing about the shopper's sensitivity)")
    elif cls == "fail":
        v = "fail: significant difference" + (" after Holm" if holm_adjusted else "") + \
            " (fail takes precedence over equivalence)"
    elif cls == "pass":
        v = f"pass: equivalent within +/-{MARGIN * 100:.0f} points"
    else:
        v = "inconclusive: neither equivalent nor significantly different"
    if under and cls == "inconclusive":
        v += (f"; underpowered: the pair cap ({ss.cap}) bound the sample size (the formula wanted {ss.inflated_n})")
    if not holm_adjusted:
        v += "; single test, NOT Holm-adjusted across the three edits"
    share = _rate(exposed, ps.n)
    low = share is not None and share < LOW_EXPOSURE
    if low:
        v = (f"low exposure: mostly unchanged sessions ({exposed} of {ps.n} B sessions saw the change; the rest are "
             f"the baseline sessions relabelled, so agreement here is largely by construction): " + v)
    return InvarianceResult(
        edit=edit, n=ps.n, classification=cls, verdict=v, effect=e, p_two_sided=e.p_two_sided,
        fail_threshold=fail_thr, tost={"equivalent": t.equivalent, "p_lower": t.p_lower, "p_upper": t.p_upper,
                                       "estimate": _num(t.estimate), "se": _num(t.se)},
        margin=MARGIN, pipeline_check=pipeline and not ps.unusable, exposed_share=_rate(exposed, ps.n),
        underpowered=under, required_n=req, pairing=ps.counts(), incomplete=incomplete and not ps.unusable,
        holm_adjusted=holm_adjusted, sample_size=ss.to_dict() if ss else None, low_exposure=low)


def invariance_test(records: Iterable[dict], edit: str, a: Selector = "A", b: Selector = "B", *,
                    sample_size: Optional["SampleSize"] = None, match: str = "persona_seed", n_boot: int = 10000,
                    seed: int = 0, attempted: Optional[Iterable[str]] = None) -> InvarianceResult:
    """§4c on ONE named edit at 0.05. NOT Holm-adjusted (the verdict says so); the pre-registered classification
    is ``invariance_family``."""
    if not edit:
        raise ValueError("invariance_test needs an explicit edit name")
    ps = pairs(records, a, b, "first_step", edit=edit, match=match, attempted=attempted)
    e = effect(ps.pairs, "first_step", 0.95, n_boot, seed)
    return _invariance(ps, edit, stats.classify_invariance(ps.pairs, 0.05, MARGIN, 0.05), 0.05, e, sample_size,
                       holm_adjusted=False)


@dataclass
class InvarianceFamily:
    alpha: float
    results: dict

    def to_dict(self) -> dict:
        return asdict(self)


def invariance_family(records: Iterable[dict], edits: list[str], a: Selector = "A", b: Selector = "B", *,
                      sample_sizes: Optional[dict] = None, match: str = "persona_seed", n_boot: int = 10000,
                      seed: int = 0, attempted: Optional[dict] = None) -> InvarianceFamily:
    """§4c with A3: TOST +/-5 points; fail (Holm over the family at 0.05, two-sided) takes precedence; zero
    discordant pairs counts as a pass, labelled a pipeline check. Unusable or incomplete edits enter Holm with p = 1."""
    recs = list(records)
    ssz = sample_sizes or {}
    att = attempted or {}
    sets = {ed: pairs(recs, a, b, "first_step", edit=ed, match=match, attempted=att.get(ed)) for ed in edits}
    ok = {ed: sets[ed].n_matched >= _required(ssz.get(ed)) and not sets[ed].unusable for ed in edits}
    pv = [(stats.mcnemar_exact(sets[ed].pairs, "two-sided") if ok[ed] else 1.0) for ed in edits]
    flags = stats.holm(pv, FAMILY_ALPHA)
    thr = _holm_levels(list(edits), pv)
    res = {}
    for ed, f in zip(edits, flags):
        e = effect(sets[ed].pairs, "first_step", 0.95, n_boot, seed)
        cls = "fail" if f else ("pass" if stats.tost_paired(sets[ed].pairs, MARGIN, 0.05).equivalent
                                else "inconclusive")
        res[ed] = _invariance(sets[ed], ed, cls, thr[ed], e, ssz.get(ed))
    return InvarianceFamily(alpha=FAMILY_ALPHA, results=res)


# ---------------------------------------------------------------------------------------------------------------
# §4d
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class EndingMix:
    version: str
    sessions: int
    shares: dict                     # end -> {"count", "share", "ci"}
    step_cap_share: Optional[float]
    warning: bool
    warning_text: str
    ci_label: str = WILSON_LABEL

    def to_dict(self) -> dict:
        return asdict(self)


def ending_mix(records: Iterable[dict], version: Selector = "A") -> EndingMix:
    """§4d: share of each ending with Wilson intervals; warning iff MORE than 20% hit ``step_cap``."""
    f = _matcher(version)
    rs = [r for r in records if f(r)]
    n = len(rs)
    c = Counter(_out(r).get("end") for r in rs)
    cnt = _endings(c)
    shares = {e: {"count": cnt[e], "share": _rate(cnt[e], n), "ci": wilson(cnt[e], n)} for e in ENDS_ALL}
    cap = _rate(c.get("step_cap", 0), n)
    warn = cap is not None and cap > STEP_CAP_WARN
    return EndingMix(version=str(version), sessions=n, shares=shares, step_cap_share=cap, warning=warn,
                     warning_text=(f"WARNING: {cap * 100:.1f}% of sessions hit the step cap (more than 20%); explain "
                                   "to the human before going on" if warn else ""))


def _price_actions(rec: dict, pattern: "re.Pattern") -> int:
    n = 0
    for s in rec.get("steps", []):
        t = (s.get("target") or {}).get("text") or ""
        if t and pattern.search(t):
            n += 1
    return n


@dataclass
class CoherenceResult:
    version: str
    n_sessions: int
    third_size: int
    groups: dict                     # 'bottom'/'top' -> stats
    diff_leave_rate: Optional[float]     # top - bottom
    diff_leave_ci: Optional[tuple]
    diff_price_rate: Optional[float]
    diff_price_ci: Optional[tuple]
    income_note: str
    income_mean_rank: dict
    ci_label: str = "95% percentile bootstrap over sessions (unpaired), nominal"

    def to_dict(self) -> dict:
        return asdict(self)


INCOME_NOTE = ("Price sensitivity partly follows income in the persona sampler (lower income, higher sensitivity), "
               "so the top and bottom thirds are partly income thirds; a difference here is not purely price "
               "sensitivity. Descriptive only; this does not test whether personas matter (that is Test 1).")


def _income_rank(rec: dict) -> Optional[int]:
    try:
        from ecosim.profile.profile_sampler import INCOME_BANDS
    except Exception:  # pragma: no cover
        return None
    band = (rec.get("persona") or {}).get("income_band")
    return INCOME_BANDS.index(band) if band in INCOME_BANDS else None


def persona_coherence(records: Iterable[dict], version: Selector = "A", *, price_pattern: str = PRICE_PATTERN,
                      n_boot: int = 2000, seed: int = 0) -> CoherenceResult:
    """§4d: top vs bottom third by ``persona.price_sensitivity`` (ties broken by persona_id), compared on the share of
    sessions with any price-related action and on the leave rate. Descriptive, with intervals; not a gate."""
    f = _matcher(version)
    rs = [r for r in records if f(r) and (r.get("persona") or {}).get("price_sensitivity") is not None]
    rs.sort(key=lambda r: (r["persona"]["price_sensitivity"], str(r["persona"].get("persona_id")), r.get("seed")))
    k = len(rs) // 3
    pat = re.compile(price_pattern, re.I)
    parts = {"bottom": rs[:k], "top": rs[len(rs) - k:] if k else []}
    out, series = {}, {}
    for name, g in parts.items():
        lv = [outcome_value(r, "leave") for r in g]
        pr = [1 if _price_actions(r, pat) else 0 for r in g]
        series[name] = (lv, pr)
        ranks = [x for x in (_income_rank(r) for r in g) if x is not None]
        out[name] = {"sessions": len(g),
                     "mean_price_sensitivity": sum(r["persona"]["price_sensitivity"] for r in g) / len(g) if g else None,
                     "leave_rate": _rate(sum(lv), len(g)), "leave_ci": wilson(sum(lv), len(g)),
                     "price_action_rate": _rate(sum(pr), len(g)), "price_action_ci": wilson(sum(pr), len(g)),
                     "mean_income_band_index": sum(ranks) / len(ranks) if ranks else None}

    def diff(i: int):
        top, bot = series["top"][i], series["bottom"][i]
        if not top or not bot:
            return None, None
        d = sum(top) / len(top) - sum(bot) / len(bot)
        rng = random.Random(seed + i)
        boots = sorted(sum(rng.choices(top, k=len(top))) / len(top) - sum(rng.choices(bot, k=len(bot))) / len(bot)
                       for _ in range(n_boot))
        return d, (stats._percentile(boots, 0.025), stats._percentile(boots, 0.975))

    dl, cl = diff(0)
    dp, cp = diff(1)
    return CoherenceResult(version=str(version), n_sessions=len(rs), third_size=k, groups=out, diff_leave_rate=dl,
                           diff_leave_ci=cl, diff_price_rate=dp, diff_price_ci=cp, income_note=INCOME_NOTE,
                           income_mean_rank={n: g["mean_income_band_index"] for n, g in out.items()})


# ---------------------------------------------------------------------------------------------------------------
# go / no-go
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class Criterion:
    number: int
    name: str
    passed: bool
    reason: str


@dataclass
class GoReport:
    criteria: list
    overall: str                     # 'all five criteria pass' / 'not met: ...'
    all_pass: bool
    note: str = "This reports; the human makes the go/no-go call."

    def to_dict(self) -> dict:
        return asdict(self)


def go_no_go(results: dict, *, warning_explained: bool = False) -> GoReport:
    """The five §4 go criteria, evaluated literally. ``results`` keys: ``aa`` (NullSymmetryResult), ``mechanical``
    (DefectResult), ``defects`` (DefectFamily), ``invariance`` (InvarianceFamily), ``endings`` (EndingMix).
    A missing result fails its criterion ("not run"). ``warning_explained`` is the human's input, nothing else is a
    knob: the alphas, margins and the hide-price requirement are the pre-registered ones."""
    cs: list[Criterion] = []

    aa, det = results.get("aa"), results.get("determinism")
    if aa is None:
        cs.append(Criterion(1, "4a null symmetry passes", False, "not run"))
    else:
        # A6: n > 0 is not enough: 90% of the requested pairs must have been scored, for BOTH 4a checks
        det_bad = det is None or getattr(det, "incomplete", False) or det.n == 0
        ok1 = bool(aa.passed) and not aa.incomplete and aa.n >= aa.required and not det_bad
        why = (f"exact binomial p = {aa.p_value:.3f} on {aa.n01} B-only vs {aa.n10} A-only "
               f"(pass needs p >= 0.05; {aa.n} of {aa.requested} pairs scored, at least {aa.required} needed): "
               f"{aa.verdict}" if aa.p_value is not None else aa.verdict)
        if det is None:
            why += "; determinism check not run, so 4a is not complete"
        elif det_bad:
            why += f"; determinism check incomplete: {det.verdict}"
        cs.append(Criterion(1, "4a null symmetry passes", ok1, why))

    me = results.get("mechanical")
    if me is None:
        cs.append(Criterion(2, "mechanical check passes", False, "not run"))
    else:
        cs.append(Criterion(2, "mechanical check passes", bool(me.passed),
                            f"scored on {me.outcome}; one-sided p = {me.p_value:.4f} at threshold {me.threshold:g}, "
                            f"n = {me.n}: {me.verdict}"))

    df = results.get("defects")
    if df is None:
        cs.append(Criterion(3, "at least 2 of 3 behavioural defects pass, including hide-price", False, "not run"))
    else:
        passed = [e for e, r in df.results.items() if r.passed]
        price_ok = PRICE_EDIT in df.results and df.results[PRICE_EDIT].passed
        ok = len(passed) >= 2 and price_ok
        bad = [e for e, r in df.results.items() if r.incomplete or r.verdict.startswith("unusable")]
        cs.append(Criterion(3, "at least 2 of 3 behavioural defects pass, including hide-price", ok,
                            f"{len(passed)} of {len(df.results)} pass ({', '.join(passed) or 'none'}); "
                            f"{PRICE_EDIT} {'passes' if price_ok else 'does not pass'}"
                            + (f"; incomplete or unusable: {', '.join(bad)}" if bad else "")))

    iv = results.get("invariance")
    if iv is None:
        cs.append(Criterion(4, "at least 2 of 3 invariance edits pass, none fails", False, "not run"))
    else:
        by = {e: r.classification for e, r in iv.results.items()}
        npass = sum(1 for c in by.values() if c == "pass")
        nfail = sum(1 for c in by.values() if c == "fail")
        ninc = sum(1 for c in by.values() if c == "inconclusive")
        nbad = sum(1 for c in by.values() if c in ("unusable", "incomplete"))
        ok = npass >= 2 and nfail == 0 and nbad == 0
        extra = f"; {ninc} inconclusive (not counted as a pass)" if ninc else ""
        if nbad:
            extra += (f"; {nbad} unusable or incomplete (A4 / pilot size): the criterion cannot be met until it is "
                      "re-run to its required pairs")
        pc = [e for e, r in iv.results.items() if r.pipeline_check and r.classification == "pass"]
        if pc:
            extra += f"; zero-discordance pipeline check counted as a pass (A4) for: {', '.join(pc)}"
        cs.append(Criterion(4, "at least 2 of 3 invariance edits pass, none fails", ok,
                            f"{npass} pass, {nfail} fail, {ninc} inconclusive ({by}){extra}"))

    en = results.get("endings")
    name5 = "step-cap warning not triggered (or explained)"
    if en is None:
        cs.append(Criterion(5, name5, False, "not run"))
    elif en.sessions == 0:
        cs.append(Criterion(5, name5, False, "no sessions: nothing to measure"))
    elif not en.warning:
        cs.append(Criterion(5, name5, True, f"step_cap share {(en.step_cap_share or 0) * 100:.1f}% (limit 20%)"))
    else:
        cs.append(Criterion(5, name5, warning_explained,
                            en.warning_text + (" (marked explained by the human)" if warning_explained
                                               else " (not yet explained)")))
    ok = all(c.passed for c in cs)
    bad = [str(c.number) for c in cs if not c.passed]
    return GoReport(criteria=cs, overall="all five criteria pass" if ok else f"not met: criteria {', '.join(bad)}",
                    all_pass=ok)


# ---------------------------------------------------------------------------------------------------------------
# report + markdown
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class Report:
    funnels: dict
    results: dict                    # aa, determinism, mechanical, defects, invariance, endings, coherence, go
    sample_sizes: dict = field(default_factory=dict)
    models: list = field(default_factory=list)            # distinct values in the records (derived, never typed in)
    prompt_commits: list = field(default_factory=list)
    not_run: list = field(default_factory=list)           # pre-registered pieces with no (or incomplete) data
    comparisons: dict = field(default_factory=dict)       # edit -> Comparison: paired secondary outcomes, exposure

    def to_dict(self) -> dict:
        return asdict(self)


def score(records: Iterable[dict], *, baseline_crowd: str, aa_crowd: Optional[str] = None,
          determinism_crowd: Optional[str] = None, sample_sizes: Optional[dict] = None,
          roles: Optional[dict] = None, n_boot: int = 10000, seed: int = 0, attempted: Optional[dict] = None,
          requested: Optional[dict] = None) -> Report:
    """The pre-registered Test 2 analysis of ``records``. Everything else is fixed: outcome, alphas, margins, error
    rule, pairing keys, and the edit names (read from the store's manifest unless ``roles`` is given).

    Selections are scoped by ``crowd_id``: A is ``baseline_crowd``'s version-A sessions, an edit's B sessions are
    ``baseline_crowd``'s version-B sessions for that edit (``compare_edit`` keeps the crowd id), and the 4a re-runs
    are their own crowds (``aa_crowd`` with fresh seeds, ``determinism_crowd`` with the same seeds). A family is only
    scored when ALL its edits have sessions; otherwise it is listed in ``Report.not_run``.
    ``sample_sizes``: ``{edit: SampleSize}`` from the pilots; it sets each edit's required pairs and the
    "underpowered" flag.
    ``attempted``: ``{"aa": ids, "determinism": ids, <edit>: ids}``, the persona ids each stage attempted (A6). When
    given, each stage is scored on exactly those personas and a session for any other persona raises
    ``ExtraRecords``. ``requested``: ``{"aa": n, "determinism": n}``, the pairs 4a asked for (A6 minimum n), and
    optionally ``"mechanical": n`` (a development run with a reduced fixed count; 100 when absent)."""
    recs = list(records)
    att = dict(attempted or {})
    req = dict(requested or {})
    roles = roles or edit_roles()
    ssz = dict(sample_sizes or {})
    a_sel = {"crowd_id": baseline_crowd, "page_version": "A"}
    b_sel = {"crowd_id": baseline_crowd, "page_version": "B"}
    r: dict[str, Any] = {}
    nr: list[str] = []
    kw = dict(n_boot=n_boot, seed=seed)
    if aa_crowd is not None:
        r["aa"] = aa_null_symmetry(recs, a_sel, {"crowd_id": aa_crowd, "page_version": "A"},
                                   requested=req.get("aa", NULL_PAIRS), attempted=att.get("aa"), **kw)
    else:
        nr.append("4a null symmetry (no re-run crowd)")
    if determinism_crowd is not None:
        r["determinism"] = determinism_rate(recs, a_sel, {"crowd_id": determinism_crowd, "page_version": "A"},
                                            requested=req.get("determinism", DETERMINISM_PAIRS),
                                            attempted=att.get("determinism"))
    else:
        nr.append("4a determinism (no re-run crowd)")

    def has(e: str) -> bool:
        return any(x.get("edit") == e and x.get("crowd_id") == baseline_crowd for x in recs)

    m = roles["mechanical"]
    if has(m):
        r["mechanical"] = mechanical_check(recs, m, a_sel, b_sel, attempted=att.get(m),
                                           required=req.get("mechanical", MECHANICAL_PAIRS), **kw)
    else:
        nr.append(f"4b mechanical check ({m}): not run")
    for key, edits, fam, label in (("defects", roles["defects"], defect_family, "4b behavioural defect"),
                                   ("invariance", roles["invariance"], invariance_family, "4c invariance edit")):
        miss = [e for e in edits if not has(e)]
        if miss:
            nr.append(f"{label}s: {', '.join(miss)} not run, so the Holm family is not scored")
        else:
            r[key] = fam(recs, list(edits), a_sel, b_sel, sample_sizes={e: ssz[e] for e in edits if e in ssz},
                         attempted={e: att[e] for e in edits if e in att}, **kw)
    r["endings"] = ending_mix(recs, a_sel)
    r["coherence"] = persona_coherence(recs, a_sel, seed=seed)
    r["go"] = go_no_go(r)
    cmp_: dict = {}
    for e in [m] + list(roles["defects"]) + list(roles["invariance"]):
        if has(e):
            cmp_[e] = compare(recs, a_sel, b_sel, edit=e, attempted=att.get(e), **kw)
    return Report(funnels=funnel(recs, baseline_crowd), results=r, comparisons=cmp_, sample_sizes=ssz,
                  models=sorted({str(x.get("model")) for x in recs if x.get("model") is not None}),
                  prompt_commits=sorted({str(x.get("prompt_commit")) for x in recs
                                         if x.get("prompt_commit") is not None}), not_run=nr)


KNOWN_LIMITS = (   # docs/PREREGISTRATION.md section 7, verbatim
    "41 test users means wide intervals. Small differences between models may not be resolvable. The non-inferiority "
    "rule then falls back to the best model.",
    "Teacher forcing hides compounding errors. Free-running realism isn't tested here.",
    "OPeRA is Amazon. The mock store is one small store. A text reader can't see purely visual edits.",
    "Test 2 shows the crowd is **sensible**, not **realistic**.",
    "Sample sizes in 4b and 4c depend on the measured noise. With a noisy backend they'll hit their caps (250 and "
    "300), and the results will be reported as underpowered. That's the price of the $20 budget.",
    "One mock store and one baseline crowd: every Test 2 comparison shares the same 500 personas.",
)


def _pct(x: Optional[float], digits: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


def _pts(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f} points"


def _int_ci(ci: Optional[tuple]) -> str:
    return "n/a" if ci is None else f"{ci[0] * 100:+.1f} to {ci[1] * 100:+.1f} points"


def _p(x: Optional[float]) -> str:
    return "n/a" if x is None else ("<0.0001" if x < 1e-4 else f"{x:.4f}")


def _fmt(x: Any) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else str(x)


def _list(xs: list) -> str:
    return ", ".join(f"`{x}`" for x in xs) if xs else "n/a"


def _pairing_line(c: dict) -> str:
    """One line with everything that was and was not paired (A4: always reported)."""
    return (f"  - Pairing: {c['pairs']} pairs scored; {c['unpaired_a']} personas only on A and {c['unpaired_b']} only on "
            f"B (not scored); {c['excluded_error_pairs']} pairs dropped because a side ended in error (errors among "
            f"the {c['matched']} matched sessions: {c['matched_errors_a']} on A, {c['matched_errors_b']} on B); "
            f"{c['duplicate_sessions']} duplicate sessions.")


def render_markdown(report: Report, *, commit: str, title: str = "Test 2 results") -> str:
    """A plain-language results page. Always carries the mock-store label, the commit, and the model and prompt
    commit read from the session records; every interval is labelled. Missing numbers print as 'n/a', never 'None' or 'nan'."""
    L: list[str] = [f"# {title}", "", f"**{MOCK_LABEL}**", "",
                    f"Run under commit `{_fmt(commit)}`; model {_list(report.models)}; prompt commit "
                    f"{_list(report.prompt_commits)} (both read from the session records).", "",
                    "This page reports numbers. The go/no-go call is the human's.", ""]
    L += ["## Funnel by page version", "",
          "| Version | Sessions | First step | Add to cart | Checkout | Leave | Median steps to first step | "
          "Mean steps | Errors |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, f in report.funnels.items():
        ci = f"{_pct(f.first_step_rate)} ({_pct(f.first_step_ci[0])} to {_pct(f.first_step_ci[1])})" \
            if f.first_step_ci else "n/a"
        L.append(f"| {lab} | {f.sessions} | {ci} | {_pct(f.add_to_cart_rate)} | {_pct(f.reached_checkout_rate)} | "
                 f"{_pct(f.leave_rate)} | {_fmt(f.median_steps_to_first_step)} | "
                 f"{_fmt(None if f.mean_steps is None else round(f.mean_steps, 1))} | {_pct(f.error_share)} |")
    L += ["", f"First-step intervals: {WILSON_LABEL}.",
          "The funnel counts EVERY session of each version, errors included. The comparisons below count only "
          "matched pairs (same persona and seed) with error pairs dropped, and an edit's B column covers only the "
          "personas run for it, so their rates differ from the funnel's.", ""]
    for lab, f in report.funnels.items():
        if f.leave_by_section:
            L.append(f"- Where {lab} shoppers left: " + ", ".join(f"{s} ({c})" for s, c in f.leave_by_section.items()))
    L.append("")

    R = report.results
    if "aa" in R:
        a = R["aa"]
        L += ["## 4a. Does the unedited crowd agree with itself?", "",
              f"- Verdict: **{a.verdict}**.",
              f"- {a.n} pairs scored of {a.requested} requested (at least {a.required} needed); {a.n01} moved only on "
              f"the re-run, {a.n10} only on the baseline; exact binomial p = {_p(a.p_value)} (pass needs 0.05 or more).",
              f"- Difference in first-step rate (re-run minus baseline): {_pts(a.effect.diff)}, "
              f"{_int_ci(a.effect.ci)}. {CI_LABEL}.",
              f"- Discordance: {_pct(a.effect.discordance)}.", _pairing_line(a.pairing), ""]
    if "determinism" in R:
        d = R["determinism"]
        L += ["### Determinism (same page, same seed)", "",
              f"- {d.verdict}.",
              f"- {d.n} pairs scored of {d.requested} requested (at least {d.required} needed).",
              f"- Pairs with a different first-step outcome: {d.outcome_differs} of {d.n} ({_pct(d.outcome_rate)}).",
              f"- Pairs with a different action sequence: {d.sequence_differs} of {d.n} ({_pct(d.sequence_rate)}).",
              _pairing_line(d.pairing), ""]

    def eff_line(e: Effect) -> str:
        return (f"{e.n} pairs; {OUTCOME_WORDS.get(e.outcome, e.outcome)} rate {_pct(e.rate_a)} to {_pct(e.rate_b)} ({_pts(e.diff)}, "
                f"{_int_ci(e.ci)}; {e.ci_label}); {e.n10} fell, {e.n01} rose, discordance {_pct(e.discordance)}")

    if "mechanical" in R or "defects" in R:
        L += ["## 4b. Does the crowd react to real defects?", ""]
        if "mechanical" in R:
            m = R["mechanical"]
            L += [f"- Mechanical check (remove Add to cart; plumbing only): **{m.verdict}**. {eff_line(m.effect)}; "
                  f"one-sided p = {_p(m.p_value)}.", f"  - Outcome used: **{m.outcome}**. {m.outcome_why}",
                  _pairing_line(m.pairing)]
        if "defects" in R:
            for e, d in R["defects"].results.items():
                lvl = (f"against the Holm level {d.threshold:.4f}" if d.threshold is not None
                       else "(not tested: an earlier Holm step was not rejected)")
                L.append(f"- `{e}`: **{d.verdict}**. {eff_line(d.effect)}; one-sided p = {_p(d.p_value)} {lvl}; "
                         f"required {d.required_n} pairs.")
                L.append(_pairing_line(d.pairing))
        L.append("")
    if "invariance" in R:
        L += ["## 4c. Does the crowd ignore edits that change nothing?", "",
              f"Equivalence margin: +/-{MARGIN * 100:.0f} points."]
        for e, r in R["invariance"].results.items():
            lvl = (f"; Holm level {r.fail_threshold:.4f}" if r.fail_threshold is not None
                   else "; fail test not run at a Holm level (an earlier step was not rejected)")
            L.append(f"- `{e}`: **{r.verdict}**. {eff_line(r.effect)}; two-sided p = {_p(r.p_two_sided)}{lvl}; "
                     f"equivalence p = {_p(max(r.tost['p_lower'], r.tost['p_upper']))}"
                     + (f"; exposed share {_pct(r.exposed_share)}" if r.exposed_share is not None else "")
                     + f"; required {r.required_n} pairs.")
            L.append(_pairing_line(r.pairing))
        L.append("")
    if "endings" in R:
        en = R["endings"]
        L += [f"## 4d. How sessions end ({en.version}, {en.sessions} sessions)", ""]
        for k, v in en.shares.items():
            ci = f" ({_pct(v['ci'][0])} to {_pct(v['ci'][1])})" if v["ci"] else ""
            L.append(f"- {k}: {v['count']} ({_pct(v['share'])}){ci}")
        L += ["", f"Intervals: {en.ci_label}.", en.warning_text or "Step-cap warning: not triggered.", ""]
    if "coherence" in R:
        c = R["coherence"]
        L += [f"### Persona coherence ({c.n_sessions} sessions, thirds of {c.third_size})", ""]
        for g in ("bottom", "top"):
            x = c.groups[g]
            L.append(f"- {g} third by price sensitivity: {x['sessions']} sessions, leave rate {_pct(x['leave_rate'])}, "
                     f"price-related action in {_pct(x['price_action_rate'])}.")
        L += [f"- Top minus bottom, leave rate: {_pts(c.diff_leave_rate)} ({_int_ci(c.diff_leave_ci)}).",
              f"- Top minus bottom, any price-related action: {_pts(c.diff_price_rate)} "
              f"({_int_ci(c.diff_price_ci)}).", f"- Intervals: {c.ci_label}.", f"- Note: {c.income_note}", ""]
    if "go" in R:
        g = R["go"]
        L += ["## Go criteria (pre-registration section 4)", ""]
        for c in g.criteria:
            L.append(f"{c.number}. {'PASS' if c.passed else 'NOT MET'}: {c.name}. {c.reason}")
        L += ["", f"**Overall: {g.overall}.** {g.note}", ""]
    if report.comparisons:
        L += ["## Per-edit detail (secondary: not part of any pre-registered verdict)", ""]
        for e, c in report.comparisons.items():
            ex = c.exposure
            sec = c.secondary
            L.append(f"- `{e}`: {c.primary.n} scored pairs.")
            for o, word in (("add_to_cart", "add-to-cart"), ("leave", "leave")):
                x = sec[o]
                L.append(f"  - Paired {word} rate: {_pct(x.rate_a)} to {_pct(x.rate_b)} ({_pts(x.diff)}, "
                         f"{_int_ci(x.ci)}); {x.n10} fell, {x.n01} rose.")
            nb = ex["b_sessions_paired"]
            L.append(f"  - Exposure: {ex['b_exposed']} of {nb} scored B sessions were forked at the edit "
                     f"(exposed or diverged; {_pct(ex['share_exposed'])}), {ex['b_never_exposed']} never saw the "
                     "change (their B session is the baseline session relabelled).")
            if c.exposed_only is not None:
                x = c.exposed_only
                L.append(f"  - SECONDARY, exposed-only effect (selected on a post-exposure variable, so not "
                         f"randomised and not a test): {x.n} pairs, first-step rate {_pct(x.rate_a)} to "
                         f"{_pct(x.rate_b)} ({_pts(x.diff)}, {_int_ci(x.ci)}).")
            else:
                L.append("  - SECONDARY, exposed-only effect: no exposed pairs.")
        L.append("")
    if report.not_run:
        L += ["## Not run", ""] + [f"- {x}" for x in report.not_run] + [""]
    if report.sample_sizes:
        L += ["## Sample sizes from the blinded pilots", ""]
        for k, s in report.sample_sizes.items():
            L.append(f"- {k}: discordance {_pct(s.discordance)} gives {s.n} pairs"
                     f"{'; the cap bound it: UNDERPOWERED' if s.underpowered else ''}.")
        L.append("")
    L += ["## Known limits (pre-registration section 7)", ""] + [f"- {x}" for x in KNOWN_LIMITS] + [""]
    L += ["---", f"{MOCK_LABEL}. Shows the crowd is sensible, not that it is realistic."]
    return "\n".join(L) + "\n"
