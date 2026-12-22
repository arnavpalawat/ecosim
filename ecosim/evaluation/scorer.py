"""Scorer (micro-phase 3.3): session logs in, the pre-registered Test 2 numbers and verdicts out.

Pure Python on log records (dicts, ``docs/logs.md``). No browser, no model. Statistics come from
``ecosim.evaluation.stats``; nothing is re-implemented here. Every definition, and every choice that goes beyond the
text of ``docs/PREREGISTRATION.md``, is in ``docs/scoring.md``.

The scorer reports; the human decides.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from statistics import NormalDist, median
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
PRICE_PATTERN = r"price|\$|\bcost|shipping|discount|\bsale\b|compare|\bdeal|\bfree\b"

Selector = Union[str, dict, Callable[[dict], bool], None]
Pair = tuple[int, int]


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


def funnel(records: Iterable[dict]) -> dict[str, Funnel]:
    """Per page version (label 'A', 'B', or 'B:<edit>'): the descriptive funnel over ALL sessions, errors included."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(_label(r), []).append(r)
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
            endings={e: ends.get(e, 0) for e in ENDS},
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

    @property
    def n(self) -> int:
        return len(self.pairs)

    @property
    def error_share_a(self) -> Optional[float]:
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
                "errors_b": self.errors_b, "duplicate_sessions": self.duplicates, "error_rule": self.error_rule,
                "matched": self.n_matched, "matched_errors_a": self.matched_errors_a,
                "matched_errors_b": self.matched_errors_b, "unusable": self.unusable}


def pairs(records: Iterable[dict], a: Selector = "A", b: Selector = "B", outcome: str = "first_step", *,
          edit: Optional[str] = None, match: str = "persona_seed", errors: str = "exclude",
          exposed_only: bool = False) -> PairSet:
    """Pair sessions of selection ``a`` with selection ``b``.

    ``match='persona_seed'`` pairs on (persona_id, seed) (shared seeds); ``'persona'`` pairs on persona_id only (A/A
    re-runs with fresh seeds). ``errors='exclude'`` (default) drops a pair if either session ended in ``error`` and
    counts it; ``'as_failure'`` keeps it with the binary outcome as recorded. ``exposed_only`` keeps pairs whose B
    session has ``first_exposure_step`` set (a secondary breakdown only).
    """
    if match not in ("persona_seed", "persona"):
        raise ValueError("match must be 'persona_seed' or 'persona'")
    if errors not in ("exclude", "as_failure"):
        raise ValueError("errors must be 'exclude' or 'as_failure'")
    recs = list(records)
    fa, fb = _matcher(a, edit, "a"), _matcher(b, edit, "b")
    sel_a = [r for r in recs if fa(r)]
    sel_b = [r for r in recs if fb(r)]
    dups = 0

    def index(rs: list[dict]) -> dict:
        nonlocal dups
        d: dict = {}
        for r in rs:
            k = _key(r, match)
            if k in d:
                dups += 1
            else:
                d[k] = r
        return d

    ia, ib = index(sel_a), index(sel_b)
    keys = [k for k in ia if k in ib]
    out_pairs, out_keys, ra, rb, excl = [], [], [], [], []
    for k in keys:
        x, y = ia[k], ib[k]
        if errors == "exclude" and (_errored(x) or _errored(y)):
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
                   duplicates=dups, error_rule=errors, n_matched=len(keys),
                   matched_errors_a=sum(_errored(ia[k]) for k in keys),
                   matched_errors_b=sum(_errored(ib[k]) for k in keys))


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


def compare(records: Iterable[dict], a: Selector = "A", b: Selector = "B", *, edit: Optional[str] = None,
            outcome: str = "first_step", match: str = "persona_seed", errors: str = "exclude", level: float = 0.95,
            n_boot: int = 10000, seed: int = 0) -> Comparison:
    """B - A on the primary outcome (all pairs), with secondary outcomes and the exposure breakdown."""
    recs = list(records)
    ps = pairs(recs, a, b, outcome, edit=edit, match=match, errors=errors)
    sec = {o: effect(pairs(recs, a, b, o, edit=edit, match=match, errors=errors).pairs, o, level, n_boot, seed)
           for o in SECONDARY}
    nb = len(ps.b_records)
    exposed = sum(1 for r in ps.b_records if r.get("first_exposure_step") is not None)
    exp_ps = pairs(recs, a, b, outcome, edit=edit, match=match, errors=errors, exposed_only=True)
    notes = []
    if ps.errors_a or ps.errors_b:
        notes.append(f"{ps.errors_a + ps.errors_b} error sessions ({ps.errors_a} on A, {ps.errors_b} on B); "
                     f"rule: {errors}; {len(ps.excluded_error)} pairs affected")
    if ps.unpaired_a or ps.unpaired_b:
        notes.append(f"unpaired personas: {len(ps.unpaired_a)} only on A, {len(ps.unpaired_b)} only on B (not scored)")
    return Comparison(
        a=str(a), b=str(b), edit=edit, match=match, primary=effect(ps.pairs, outcome, level, n_boot, seed),
        secondary=sec, steps_to_first_step=_steps_to_first(ps), pairing=ps.counts(),
        exposure={"b_sessions_paired": nb, "b_exposed": exposed, "share_exposed": _rate(exposed, nb)},
        exposed_only=effect(exp_ps.pairs, outcome, level, n_boot, seed) if exp_ps.n else None, notes=notes)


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

    def to_dict(self) -> dict:
        return asdict(self)


def aa_null_symmetry(records: Iterable[dict], a: Selector = "A", b: Selector = "B", *, match: str = "persona",
                     errors: str = "exclude", n_boot: int = 10000, seed: int = 0) -> NullSymmetryResult:
    """§4a: two-sided exact binomial on the A-only / B-only split of the unedited re-run. Pass iff p >= 0.05.

    Defaults to ``match='persona'`` because the pre-registered re-run uses fresh seeds."""
    ps = pairs(records, a, b, "first_step", match=match, errors=errors)
    p = stats.null_symmetry_test(ps.pairs)
    e = effect(ps.pairs, "first_step", 0.95, n_boot, seed)
    ok = ps.n > 0 and p >= 0.05 and not ps.unusable
    verdict = ps.unusable_text if ps.unusable else "no pairs: cannot pass" if ps.n == 0 else (
        ("pass (pipeline check: 0 discordant pairs, the re-run was identical to the baseline; this passes the "
         "test but says nothing about the shopper's own noise)" if e.n01 + e.n10 == 0 else "pass") if ok
        else "fail (the unedited crowd differs from itself: Phase 4 stops)")
    return NullSymmetryResult(n=ps.n, n01=e.n01, n10=e.n10, p_value=p if ps.n else None, threshold=0.05,
                              passed=ok, verdict=verdict, effect=e, pairing=ps.counts())


@dataclass
class DeterminismResult:
    n: int
    outcome_differs: int
    outcome_rate: Optional[float]
    sequence_differs: int
    sequence_rate: Optional[float]
    verdict: str
    pairing: dict

    def to_dict(self) -> dict:
        return asdict(self)


def determinism_rate(records: Iterable[dict], a: Selector = "A", b: Selector = "B", *, match: str = "persona_seed",
                     errors: str = "exclude") -> DeterminismResult:
    """§4a determinism: same page, same seed. Share of pairs whose first_step outcome differs, and share whose whole
    action sequence (type and target at every step) differs. Reported both; no pass/fail in the pre-registration."""
    ps = pairs(records, a, b, "first_step", match=match, errors=errors)
    od = sum(1 for x, y in ps.pairs if x != y)
    sd = sum(1 for x, y in zip(ps.a_records, ps.b_records) if _path(x) != _path(y))
    n = ps.n
    verdict = ps.unusable_text if ps.unusable else "no pairs" if n == 0 else (
        "deterministic: 0 pairs differ" if sd == 0 else
                                         f"nondeterministic: {sd} of {n} action sequences differ; part of every "
                                         "comparison's noise")
    return DeterminismResult(n=n, outcome_differs=od, outcome_rate=_rate(od, n), sequence_differs=sd,
                             sequence_rate=_rate(sd, n), verdict=verdict, pairing=ps.counts())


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


def pilot_sample_size(pilot_pairs: list[Pair], kind: str = "defect") -> SampleSize:
    """Blinded re-estimate. Uses ONLY ``stats.discordance`` (direction-blind), never the sign of the effect."""
    if kind not in ("defect", "invariance"):
        raise ValueError("kind must be 'defect' or 'invariance'")
    d = stats.discordance(pilot_pairs) if len(pilot_pairs) else 0.0
    if kind == "defect":
        lo, hi = DEFECT_BOUNDS
        raw = stats.n_for_mcnemar_power(d, MDE, alpha=0.05 / 3, power=0.80, one_sided=True)
    else:
        lo, hi = INVARIANCE_BOUNDS
        raw = stats.n_for_tost_power(d, MARGIN, 0.05, 0.80)
    inflated = math.ceil(raw * SAMPLE_INFLATION - 1e-9)
    n = min(max(inflated, lo), hi)
    return SampleSize(kind=kind, pilot_pairs=len(pilot_pairs), discordance=d, formula_n=raw, inflated_n=inflated,
                      minimum=lo, cap=hi, n=n, clamped="minimum" if inflated < lo else "cap" if inflated > hi else None,
                      underpowered=inflated > hi)


# ---------------------------------------------------------------------------------------------------------------
# §4b defects
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class DefectResult:
    edit: Optional[str]
    n: int
    effect: Effect
    p_value: float                   # one-sided exact McNemar, B lower
    threshold: float                 # level used (0.05, or the Holm step threshold)
    passed: bool
    verdict: str
    direction_ok: bool
    expected: str
    pairing: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _defect(ps: PairSet, edit: Optional[str], threshold: float, passed: bool, e: Effect, p: float) -> DefectResult:
    direction = e.diff is not None and e.diff < 0
    if ps.unusable:
        v, passed = ps.unusable_text, False
    elif ps.n == 0:
        v = "no pairs: cannot pass"
    elif passed:
        v = "pass: first-step rate fell significantly"
    elif e.diff is not None and e.diff > 0 and e.p_b_higher <= 0.05:
        v = "fail: rate moved the WRONG way (higher on the edited page)"
    else:
        v = "fail: no significant fall"
    return DefectResult(edit=edit, n=ps.n, effect=e, p_value=p, threshold=threshold, passed=passed, verdict=v,
                        direction_ok=direction, expected="first-step rate down (B lower)", pairing=ps.counts())


def defect_test(records: Iterable[dict], edit: Optional[str] = None, a: Selector = "A", b: Selector = "B", *,
                alpha: float = 0.05, match: str = "persona_seed", errors: str = "exclude", n_boot: int = 10000,
                seed: int = 0) -> DefectResult:
    """§4b: one-sided exact McNemar, expected direction B lower, at ``alpha`` (default 0.05: use for the mechanical
    check; the behavioural family uses ``defect_family``)."""
    ps = pairs(records, a, b, "first_step", edit=edit, match=match, errors=errors)
    e = effect(ps.pairs, "first_step", 0.95, n_boot, seed)
    return _defect(ps, edit, alpha, ps.n > 0 and e.p_b_lower <= alpha, e, e.p_b_lower)


def mechanical_check(records: Iterable[dict], edit: str = "remove-add-to-cart", **kw) -> DefectResult:
    """§4b mechanical check (plumbing only; must pass; reported separately)."""
    return defect_test(records, edit, **kw)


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
                  alpha: float = 0.05, match: str = "persona_seed", errors: str = "exclude", n_boot: int = 10000,
                  seed: int = 0) -> DefectFamily:
    """§4b: Holm across the behavioural defects. ``threshold`` on each result is the Holm level alpha/(m-rank) at
    which that edit was tested (alpha/m for the smallest p); ``passed`` is Holm's step-down decision."""
    recs = list(records)
    sets = {ed: pairs(recs, a, b, "first_step", edit=ed, match=match, errors=errors) for ed in edits}
    effs = {ed: effect(sets[ed].pairs, "first_step", 0.95, n_boot, seed) for ed in edits}
    ps_ = [(effs[ed].p_b_lower if sets[ed].n and not sets[ed].unusable else 1.0) for ed in edits]
    flags = stats.holm(ps_, alpha)
    order = sorted(range(len(edits)), key=lambda i: ps_[i])
    m = len(edits)
    thr = {edits[i]: alpha / (m - rank) for rank, i in enumerate(order)}
    res = {ed: _defect(sets[ed], ed, thr[ed], bool(f) and sets[ed].n > 0, effs[ed], p)
           for ed, f, p in zip(edits, flags, ps_)}
    return DefectFamily(alpha=alpha, results=res, holm_rejected=dict(zip(edits, [bool(f) for f in flags])))


# ---------------------------------------------------------------------------------------------------------------
# §4c invariance
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class InvarianceResult:
    edit: Optional[str]
    n: int
    classification: str              # pass | fail | inconclusive | unusable (A4: more than 5% errors)
    verdict: str
    effect: Effect
    p_two_sided: float
    fail_threshold: float
    tost: dict
    margin: float
    pipeline_check: bool             # zero discordant pairs
    exposed_share: Optional[float]
    underpowered: bool
    required_n: Optional[int]
    pairing: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _invariance(ps: PairSet, edit: Optional[str], cls: str, fail_thr: float, e: Effect,
                required_n: Optional[int]) -> InvarianceResult:
    t = stats.tost_paired(ps.pairs, MARGIN, 0.05)
    pipeline = ps.n > 0 and e.n01 + e.n10 == 0
    exposed = sum(1 for r in ps.b_records if r.get("first_exposure_step") is not None)
    under = required_n is not None and ps.n < required_n
    if ps.unusable:
        cls, v, pipeline = "unusable", ps.unusable_text, False
    elif ps.n == 0:
        cls, v = "inconclusive", "no pairs"
    elif pipeline:
        v = (f"{cls} (pipeline check: all {ps.n} sessions identical, 0 discordant pairs; says nothing about the "
             "shopper's sensitivity)")
    elif cls == "fail":
        v = "fail: significant difference after Holm (fail takes precedence over equivalence)"
    elif cls == "pass":
        v = f"pass: equivalent within +/-{MARGIN * 100:.0f} points"
    else:
        v = "inconclusive: neither equivalent nor significantly different" + ("; underpowered" if under else "")
    return InvarianceResult(
        edit=edit, n=ps.n, classification=cls, verdict=v, effect=e, p_two_sided=e.p_two_sided,
        fail_threshold=fail_thr, tost={"equivalent": t.equivalent, "p_lower": t.p_lower, "p_upper": t.p_upper,
                                       "estimate": _num(t.estimate), "se": _num(t.se)},
        margin=MARGIN, pipeline_check=pipeline, exposed_share=_rate(exposed, ps.n), underpowered=under,
        required_n=required_n, pairing=ps.counts())


def invariance_test(records: Iterable[dict], edit: Optional[str] = None, a: Selector = "A", b: Selector = "B", *,
                    fail_alpha: float = 0.05, required_n: Optional[int] = None, match: str = "persona_seed",
                    errors: str = "exclude", n_boot: int = 10000, seed: int = 0) -> InvarianceResult:
    """§4c on one edit. ``fail_alpha`` is the (Holm-adjusted) threshold; for a family use ``invariance_family``."""
    ps = pairs(records, a, b, "first_step", edit=edit, match=match, errors=errors)
    e = effect(ps.pairs, "first_step", 0.95, n_boot, seed)
    cls = stats.classify_invariance(ps.pairs, fail_alpha, MARGIN, 0.05)
    return _invariance(ps, edit, cls, fail_alpha, e, required_n)


@dataclass
class InvarianceFamily:
    alpha: float
    results: dict

    def to_dict(self) -> dict:
        return asdict(self)


def invariance_family(records: Iterable[dict], edits: list[str], a: Selector = "A", b: Selector = "B", *,
                      alpha: float = 0.05, required_n: Optional[dict] = None, match: str = "persona_seed",
                      errors: str = "exclude", n_boot: int = 10000, seed: int = 0) -> InvarianceFamily:
    """§4c with A3: TOST +/-5 points; fail (Holm over the family, two-sided) takes precedence; zero discordant pairs
    are reported as a pipeline check."""
    recs = list(records)
    sets = {ed: pairs(recs, a, b, "first_step", edit=ed, match=match, errors=errors) for ed in edits}
    classes = stats.classify_invariance_family([sets[ed].pairs for ed in edits], alpha, MARGIN, 0.05)
    pv = [stats.mcnemar_exact(sets[ed].pairs, "two-sided") for ed in edits]
    order = sorted(range(len(edits)), key=lambda i: pv[i])
    m = len(edits)
    thr = {edits[i]: alpha / (m - rank) for rank, i in enumerate(order)}
    res = {}
    for ed, cls in zip(edits, classes):
        e = effect(sets[ed].pairs, "first_step", 0.95, n_boot, seed)
        res[ed] = _invariance(sets[ed], ed, cls, thr[ed], e, (required_n or {}).get(ed))
    return InvarianceFamily(alpha=alpha, results=res)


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
    shares = {e: {"count": c.get(e, 0), "share": _rate(c.get(e, 0), n), "ci": wilson(c.get(e, 0), n)} for e in ENDS}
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


def go_no_go(results: dict, *, price_edit: str = "hide-price", warning_explained: bool = False) -> GoReport:
    """The five §4 go criteria, evaluated literally. ``results`` keys: ``aa`` (NullSymmetryResult), ``mechanical``
    (DefectResult), ``defects`` (DefectFamily), ``invariance`` (InvarianceFamily), ``endings`` (EndingMix).
    A missing result fails its criterion ("not run")."""
    cs: list[Criterion] = []

    aa = results.get("aa")
    if aa is None:
        cs.append(Criterion(1, "4a null symmetry passes", False, "not run"))
    else:
        cs.append(Criterion(1, "4a null symmetry passes", bool(aa.passed),
                            f"exact binomial p = {aa.p_value:.3f} on {aa.n01} B-only vs {aa.n10} A-only "
                            f"(pass needs p >= 0.05): {aa.verdict}" if aa.p_value is not None else aa.verdict))

    me = results.get("mechanical")
    if me is None:
        cs.append(Criterion(2, "mechanical check passes", False, "not run"))
    else:
        cs.append(Criterion(2, "mechanical check passes", bool(me.passed),
                            f"one-sided p = {me.p_value:.4f} at threshold {me.threshold:g}, n = {me.n}: {me.verdict}"))

    df = results.get("defects")
    if df is None:
        cs.append(Criterion(3, "at least 2 of 3 behavioural defects pass, including hide-price", False, "not run"))
    else:
        passed = [e for e, r in df.results.items() if r.passed]
        price_ok = price_edit in df.results and df.results[price_edit].passed
        ok = len(passed) >= 2 and price_ok
        cs.append(Criterion(3, "at least 2 of 3 behavioural defects pass, including hide-price", ok,
                            f"{len(passed)} of {len(df.results)} pass ({', '.join(passed) or 'none'}); "
                            f"{price_edit} {'passes' if price_ok else 'does not pass'}"))

    iv = results.get("invariance")
    if iv is None:
        cs.append(Criterion(4, "at least 2 of 3 invariance edits pass, none fails", False, "not run"))
    else:
        by = {e: r.classification for e, r in iv.results.items()}
        npass = sum(1 for c in by.values() if c == "pass")
        nfail = sum(1 for c in by.values() if c == "fail")
        ninc = sum(1 for c in by.values() if c == "inconclusive")
        nun = sum(1 for c in by.values() if c == "unusable")
        ok = npass >= 2 and nfail == 0 and nun == 0
        extra = f"; {ninc} inconclusive (not counted as a pass)" if ninc else ""
        if nun:
            extra += f"; {nun} unusable (more than 5% errors, A4): the criterion cannot be met until it is re-run"
        pc = [e for e, r in iv.results.items() if r.pipeline_check]
        if pc:
            extra += f"; pipeline check (identical sessions) counted as pass for: {', '.join(pc)}"
        cs.append(Criterion(4, "at least 2 of 3 invariance edits pass, none fails", ok,
                            f"{npass} pass, {nfail} fail, {ninc} inconclusive ({by}){extra}"))

    en = results.get("endings")
    if en is None:
        cs.append(Criterion(5, "step-cap warning not triggered (or explained)", False, "not run"))
    elif not en.warning:
        cs.append(Criterion(5, "step-cap warning not triggered (or explained)", True,
                            f"step_cap share {(en.step_cap_share or 0) * 100:.1f}% (limit 20%)"))
    else:
        cs.append(Criterion(5, "step-cap warning not triggered (or explained)", warning_explained,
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

    def to_dict(self) -> dict:
        return asdict(self)


def score(records: Iterable[dict], *, mechanical: str = "remove-add-to-cart", defects: tuple = (
        "hide-price", "vague-cta", "pricing-below-fold"), invariance: tuple = (
        "paraphrase-copy", "reorder-footer", "rename-classes"), aa_b: Selector = None,
        determinism_b: Selector = None, baseline: Selector = "A", n_boot: int = 10000, seed: int = 0) -> Report:
    """Run everything the records support. ``aa_b`` / ``determinism_b`` are selectors for the re-run sessions
    (e.g. ``{"crowd_id": "aa-1"}``); omitted means that check is not run and its go criterion fails as 'not run'."""
    recs = list(records)
    r: dict[str, Any] = {}
    if aa_b is not None:
        r["aa"] = aa_null_symmetry(recs, baseline, aa_b, n_boot=n_boot, seed=seed)
    if determinism_b is not None:
        r["determinism"] = determinism_rate(recs, baseline, determinism_b)
    kw = dict(n_boot=n_boot, seed=seed)
    if any(x.get("edit") == mechanical for x in recs):
        r["mechanical"] = mechanical_check(recs, mechanical, a=baseline, **kw)
    d_edits = [e for e in defects if any(x.get("edit") == e for x in recs)]
    if len(d_edits) == len(defects):
        r["defects"] = defect_family(recs, list(defects), baseline, **kw)
    i_edits = [e for e in invariance if any(x.get("edit") == e for x in recs)]
    if len(i_edits) == len(invariance):
        r["invariance"] = invariance_family(recs, list(invariance), baseline, **kw)
    r["endings"] = ending_mix(recs, baseline)
    r["coherence"] = persona_coherence(recs, baseline, seed=seed)
    r["go"] = go_no_go(r)
    return Report(funnels=funnel(recs), results=r)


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


def render_markdown(report: Report, *, commit: str, model: str, title: str = "Test 2 results") -> str:
    """A plain-language results page. Always carries the mock-store label, the commit and the model; every interval
    is labelled. Missing numbers print as 'n/a', never 'None' or 'nan'."""
    L: list[str] = [f"# {title}", "", f"**{MOCK_LABEL}**", "",
                    f"Run under commit `{_fmt(commit)}`, model `{_fmt(model)}`.", "",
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
    L += ["", f"First-step intervals: {WILSON_LABEL}.", ""]
    for lab, f in report.funnels.items():
        if f.leave_by_section:
            L.append(f"- Where {lab} shoppers left: " + ", ".join(f"{s} ({c})" for s, c in f.leave_by_section.items()))
    L.append("")

    R = report.results
    if "aa" in R:
        a = R["aa"]
        L += ["## 4a. Does the unedited crowd agree with itself?", "",
              f"- Verdict: **{a.verdict}**.",
              f"- {a.n} pairs; {a.n01} moved only on the re-run, {a.n10} only on the baseline; exact binomial "
              f"p = {_p(a.p_value)} (pass needs 0.05 or more).",
              f"- Difference in first-step rate (re-run minus baseline): {_pts(a.effect.diff)}, "
              f"{_int_ci(a.effect.ci)}. {CI_LABEL}.",
              f"- Discordance: {_pct(a.effect.discordance)}.", ""]
    if "determinism" in R:
        d = R["determinism"]
        L += ["### Determinism (same page, same seed)", "",
              f"- {d.verdict}.",
              f"- Pairs with a different first-step outcome: {d.outcome_differs} of {d.n} ({_pct(d.outcome_rate)}).",
              f"- Pairs with a different action sequence: {d.sequence_differs} of {d.n} ({_pct(d.sequence_rate)}).", ""]

    def eff_line(e: Effect) -> str:
        return (f"{e.n} pairs; first-step rate {_pct(e.rate_a)} to {_pct(e.rate_b)} ({_pts(e.diff)}, "
                f"{_int_ci(e.ci)}; {e.ci_label}); {e.n10} fell, {e.n01} rose, discordance {_pct(e.discordance)}")

    if "mechanical" in R or "defects" in R:
        L += ["## 4b. Does the crowd react to real defects?", ""]
        if "mechanical" in R:
            m = R["mechanical"]
            L += [f"- Mechanical check (remove Add to cart; plumbing only): **{m.verdict}**. {eff_line(m.effect)}; "
                  f"one-sided p = {_p(m.p_value)}."]
        if "defects" in R:
            for e, d in R["defects"].results.items():
                L.append(f"- `{e}`: **{d.verdict}**. {eff_line(d.effect)}; one-sided p = {_p(d.p_value)} against the "
                         f"Holm level {d.threshold:.4f}.")
        L.append("")
    if "invariance" in R:
        L += ["## 4c. Does the crowd ignore edits that change nothing?", "",
              f"Equivalence margin: +/-{MARGIN * 100:.0f} points."]
        for e, r in R["invariance"].results.items():
            L.append(f"- `{e}`: **{r.verdict}**. {eff_line(r.effect)}; two-sided p = {_p(r.p_two_sided)}; "
                     f"equivalence p = {_p(max(r.tost['p_lower'], r.tost['p_upper']))}"
                     + (f"; exposed share {_pct(r.exposed_share)}" if r.exposed_share is not None else "") + ".")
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
    if report.sample_sizes:
        L += ["## Sample sizes from the blinded pilots", ""]
        for k, s in report.sample_sizes.items():
            L.append(f"- {k}: discordance {_pct(s.discordance)} gives {s.n} pairs"
                     f"{'; capped, underpowered' if s.underpowered else ''}.")
        L.append("")
    L += ["---", f"{MOCK_LABEL}. Shows the crowd is sensible, not that it is realistic."]
    return "\n".join(L) + "\n"
