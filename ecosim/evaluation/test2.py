"""The Test 2 runner (micro-phases 4.2-4.4): the whole pre-registered mock-store test, in order, with one report.

    plan = plan_test2(Test2Config(model=..., prompt_commit=...))      # no model calls: stages, pairs, calls, dollars
    outcome = await run_test2(cfg, LiveBackend(...), meter=Meter())   # the run; resumable; writes results/test2/

Executes ``docs/PREREGISTRATION.md`` section 4 literally (and amendments A2 to A4), in this order:

    baseline   500 personas on the unedited page (the A side of everything)           [4a/4b/4c all use it]
    4a         determinism (50 pairs, same page and seed) and null symmetry (300 personas, fresh seeds).
               If null symmetry fails (or is unusable) NOTHING ELSE RUNS and the report says so.
    4b         the mechanical check (remove-add-to-cart, fixed 100 pairs), then the three behavioural defects,
               each by ``run_pilot_then_fixed`` (100-pair pilot, direction-blind sample size, cap 250)
    4c         the three neutral edits the same way (cap 300)
    report     4d from the baseline, the scorer's verdicts, ``go_no_go``, ``render_markdown``

Design rules (the tests pin them down):

* **Every edit sees the same personas in the same order**: the SAMPLED order, which is the ``persona_ids`` list in
  the baseline's identity file (never the file's completion order; ``compare_edit(n_pairs=k)`` takes the first k of
  it). The 100-pair pilot of one edit is the first 100 personas of every other edit's pilot. Each finished stage's
  ``.done.json`` records the exact persona ids it attempted (``persona_ids``) and the scorer scores exactly those;
  a session on disk for any other persona is an error (A6).
* **Stage outputs.** Each stage writes its own JSONL under ``out_dir`` and, when finished, ``<stage>.done.json``.
  The marker is written ONLY when the stage finished with zero failed sessions and its requested count (A6);
  otherwise ``<stage>.incomplete.json`` records the counts, the stage is never scored, and a re-run retries it.
  A re-run skips finished stages and resumes an unfinished one from its JSONL (the underlying runners skip session
  ids already on disk). A finished stage is never re-run.
* **Re-runs use the baseline's own personas** (built from the baseline records, not a fresh sample). The baseline's
  identity file stores a hash of the goals file and the persona seed; the runner refuses to continue if the current
  goals file hashes differently.
* **Provenance.** ``run_log.jsonl`` (append-only) records every invocation; each ``.done.json`` records the commit;
  the runner refuses to start if a served page's ``page_hash`` differs from the edit manifest's.
* **Prompt freeze.** Before any model stage the real backend runs ``tools/freeze_prompt.py``'s verification
  (``check_prompt_freeze``). ``docs/frozen_prompt.json`` present and drifted: refused, naming what drifted. Absent:
  refused unless ``Test2Config.dev`` (``--dev``). A dev invocation is labelled in ``run_log.jsonl``; every stage any
  part of which ran in one carries ``"dev": true`` in its marker for good, and a report with such a stage never
  says the go criteria pass.
* **Budget.** Before each stage the CUMULATIVE worst case (this stage and every unfinished stage after it: pairs at the
  cap, measured GPU dollars per session once the baseline exists, and for edit stages the MEASURED reuse factor: the
  highest any finished edit stage in this output directory showed, 0.8 before any has run) is compared with
  what is left in the ``test2`` allocation (which already has the spend subtracted). If it does not fit the run stops with ``needs_amendment`` and the pre-registered section 0 fallback is only *suggested*: scope is
  never cut silently. ``BudgetExceeded`` inside a stage marks it incomplete and writes a partial report that says so.
  Incomplete stages are never scored.
* **Stage spend** comes from the ledger for the intervals ``run_log.jsonl`` records: a ledger snapshot
  (``Meter.balance``: spent, remaining, time) is logged when a stage starts (also on a resume) and when it ends, and
  the stage's GPU dollars are ``Meter.spent_between`` over those intervals. An invocation killed inside a stage logs
  no end, so its interval closes at the next logged snapshot (the next invocation's start). Nothing is kept in
  memory across the stage, so a kill loses no spend (``stage_spend``).
* **Sizes.** The real backend refuses sizes below the pre-registered ones (``REGISTERED_SIZES``) unless ``dev``. In a
  dev run the minimums scale with the configured sizes (``check_sizes``) and the report says so.
* **Every invocation writes the report**, whatever ``only`` names. The headline is the most severe state present:
  a stage left incomplete (now or earlier) beats "partial".
* **Baseline errors, one rule** (``baseline.py``; A4, A6): a baseline session that ENDED in an error is excluded from
  every edit's pairs and counts toward the 5% cutoff; a session with an error STEP stays in the pairs and the step
  is replayed, so an edit nobody sees makes no model call.
* **Sample size** uses ``stopping.run_pilot_then_fixed``; the pilot sees pairs as ``(first_step A, first_step B)``
  including sessions that errored on B (their logged outcome), because only the direction-blind total is used. The
  verdicts (``scorer``) drop error pairs and apply A4's 5% cutoff.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

from ecosim.evaluation import scorer, stopping
from ecosim.infrastructure.spend import ALLOCATIONS, BudgetExceeded, Prices
from ecosim.profile.profile_sampler import sample

STORE_SLUG = "tamsin-hollow"
ALLOCATION = "test2"
PERSONA_SEED = 20261222          # frozen with the goal list (docs/test2.md)
SESSION_SEED = 0                 # baseline and determinism re-run: same pair seeds
NULL_SEED = 1                    # the null-symmetry re-run: fresh seeds
BASELINE_CROWD = "test2-baseline"
DETERMINISM_CROWD = "test2-determinism"
NULL_CROWD = "test2-null"

_ROLES = scorer.edit_roles(STORE_SLUG)          # the frozen edit manifest (4.1), not a hand-typed list
MECHANICAL = _ROLES["mechanical"]
DEFECTS = _ROLES["defects"]
NEUTRAL = _ROLES["invariance"]

PLANNING_USD_PER_STEP = 0.0003   # A2
GPU_USD_PER_STEP = 0.00027       # 2.1: GPU time per step at 16 calls in flight ($0.00020 at 48); $0.00064 at 10 (2.5)
SMOKE_GPU_USD_PER_STEP = 0.00064 # 2.5 smoke: what GPU time cost when only 10 calls were in flight (below the floor)
REUSE_FACTOR = 0.5               # 3.2: an edited re-run costs about half of a from-scratch B run (one test edit)
FALLBACK_REUSE = 0.8             # the budget check's reuse before any edit stage has run here (rehearsal: 0.64-0.84)
REUSE_CASES = ((0.5, "the 3.2 figure, measured on one test edit"),
               (0.8, "the rehearsal measured 0.64 to 0.84: the defects and paraphrase-copy change the buy box, so "
                     "91 to 94% of shoppers are re-run from step 1 or 2"),
               (1.0, "no reuse: every edited session is re-run from scratch"))
# The pre-registered sizes (section 4, A6). A run below any of them is refused unless --dev (check_sizes). The
# section 0 fallback "baseline 500 -> 400" needs a recorded amendment AND a change here.
REGISTERED_SIZES = {"n_baseline": 500, "determinism_pairs": 50, "null_pairs": 300, "mechanical_pairs": 100,
                    "pilot_pairs": stopping.PILOT_PAIRS}
DEFAULT_STEPS = 15
RUN_LOG = "run_log.jsonl"
DEV_LABEL = "DEV RUN: NOT A PRE-REGISTERED RESULT"
REPO = Path(__file__).resolve().parents[2]
METER_STEP = {"prompt_tokens": 4000, "cached_tokens": 2400, "completion_tokens": 300}   # spend.py's typical step

# The frozen goal list is stores/tamsin-hollow/goals.json (a data file, frozen by its commit before the run).
def load_goals() -> list:
    from ecosim.world.store import load_goals as _lg, load_store
    return _lg(load_store(STORE_SLUG))


GROUPS = ("baseline", "4a", "4b", "4c", "report")


class Test2Error(RuntimeError):
    """A precondition of the run is not met (stage order, files)."""


class _Stop(Exception):
    """Internal: the stage cannot finish (budget). Carries the stage's partial summary."""

    def __init__(self, why: str, summary: Optional[dict] = None):
        super().__init__(why)
        self.why, self.summary = why, summary or {}


# ---------------------------------------------------------------------------------------------------------------
# configuration and the plan
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Test2Config:
    model: str = "unset"
    prompt_commit: str = "unset"
    out_dir: str = "results/test2"
    n_baseline: int = 500
    determinism_pairs: int = 50
    null_pairs: int = 300
    mechanical_pairs: int = 100
    pilot_pairs: int = stopping.PILOT_PAIRS
    concurrency: int = 32
    steps_per_session: int = DEFAULT_STEPS
    usd_per_step: float = PLANNING_USD_PER_STEP
    reuse_factor: float = REUSE_FACTOR
    allocation: str = ALLOCATION
    n_boot: int = 10000             # paired-bootstrap resamples (tests lower it)
    edits: Optional[tuple] = None   # run only these edits (tiny test configurations); None = all seven
    dev: bool = False               # --dev: allow a run with no docs/frozen_prompt.json (labelled; never a GO)

    def bounds(self, kind: str) -> tuple:
        """``(minimum, cap)`` pairs for a 'defect' or 'neutral' edit. The registered bounds, unless ``pilot_pairs``
        is below the registered pilot (a dev run): then both scale with it (pilot 10: defects 10 to 25)."""
        lo, hi = scorer.DEFECT_BOUNDS if kind == "defect" else scorer.INVARIANCE_BOUNDS
        if self.pilot_pairs >= REGISTERED_SIZES["pilot_pairs"]:
            return lo, hi
        f = self.pilot_pairs / REGISTERED_SIZES["pilot_pairs"]
        return max(1, math.ceil(lo * f - 1e-9)), max(1, math.ceil(hi * f - 1e-9))

    @property
    def defect_cap(self) -> int:
        return min(self.bounds("defect")[1], self.n_baseline)       # a stage cannot run more pairs than personas

    @property
    def neutral_cap(self) -> int:
        return min(self.bounds("neutral")[1], self.n_baseline)


def reduced_sizes(cfg: Test2Config) -> dict:
    """{size name: {"configured", "registered"}} for every size below its pre-registered value."""
    return {k: {"configured": getattr(cfg, k), "registered": v} for k, v in REGISTERED_SIZES.items()
            if getattr(cfg, k) < v}


def check_sizes(cfg: Test2Config) -> dict:
    """Validate the sizes before anything runs. Below a pre-registered minimum: ``Test2Error`` naming each minimum,
    unless ``cfg.dev``. Returns ``reduced_sizes(cfg)`` (non-empty only for a dev run, whose minimums then scale with
    the configured sizes: 4a needs 90% of what it asked for, the mechanical check its configured count, and each
    edit's pilot minimum and cap scale with ``pilot_pairs``)."""
    for k in REGISTERED_SIZES:
        if not isinstance(getattr(cfg, k), int) or getattr(cfg, k) < 1:
            raise Test2Error(f"{k} must be a whole number of at least 1, got {getattr(cfg, k)!r}")
    over = [k for k in ("determinism_pairs", "null_pairs", "mechanical_pairs", "pilot_pairs")
            if getattr(cfg, k) > cfg.n_baseline]
    if over:
        raise Test2Error("; ".join(f"{k}={getattr(cfg, k)} is more than the baseline crowd (n_baseline="
                                   f"{cfg.n_baseline})" for k in over) + ": every stage draws its personas from "
                         "the baseline")
    red = reduced_sizes(cfg)
    if red and not cfg.dev:
        raise Test2Error("sizes below the pre-registered minimums: "
                         + "; ".join(f"{k}={v['configured']} (minimum {v['registered']})" for k, v in red.items())
                         + ". The registered test runs at the registered sizes (a stage run short would finish and "
                           "then be scored incomplete). Pass --dev for a development run with reduced sizes: its "
                           "minimums scale with the configured sizes, it is labelled, and it is never a GO")
    return red


@dataclass
class StageCost:
    stage: str
    group: str
    sessions: int          # worst-case sessions run
    from_scratch: bool     # False: forked at first exposure, costs about reuse_factor of a from-scratch session
    steps: float           # worst-case step-equivalents
    calls: float
    usd_planning: float
    usd_meter: float
    usd_gpu: float = 0.0


@dataclass
class Plan:
    cfg: Test2Config
    stages: list
    steps_per_session: float
    usd_per_step: float
    meter_step_usd: float
    remaining: float
    gpu_usd_per_step: float = GPU_USD_PER_STEP
    sensitivity: dict = field(default_factory=dict)
    reuse_cases: list = field(default_factory=list)   # [{reuse, why, usd_plan, usd_tokens, usd_gpu, worst, fits, left}]

    @property
    def total_calls(self) -> float:
        return sum(s.calls for s in self.stages)

    @property
    def total_planning(self) -> float:
        return sum(s.usd_planning for s in self.stages)

    @property
    def total_meter(self) -> float:
        return sum(s.usd_meter for s in self.stages)

    @property
    def total_gpu(self) -> float:
        return sum(s.usd_gpu for s in self.stages)

    @property
    def worst(self) -> float:
        return max(self.total_planning, self.total_meter, self.total_gpu)

    @property
    def fits(self) -> bool:
        return self.worst <= self.remaining + 1e-9

    def render(self) -> str:
        c = self.cfg
        L = ["Test 2 plan (no model calls were made)", "",
             f"Assumptions: {self.steps_per_session:g} steps per session (replace with the measured figure; the 2.5 smoke "
             f"run measured 20, all at the step cap), 1 call per step, ${self.usd_per_step:g} per step (A2 planning "
             f"figure) and ${self.meter_step_usd:.6f} per step at the meter's own prices ({METER_STEP['prompt_tokens']} "
             f"prompt tokens, {METER_STEP['cached_tokens']} cached, {METER_STEP['completion_tokens']} completion) and "
             f"${self.gpu_usd_per_step:g} per step of GPU time at 16 or more calls in flight (2.1: $0.00027 at 16, "
             f"$0.00020 at 48; the real bill, which the budget meter charges). "
             f"An edited re-run costs {c.reuse_factor:g} of a from-scratch session (3.2). Worst case = every pair "
             "count at its cap.", "",
             f"{'stage':<26}{'worst pairs':>12}{'step-equiv':>12}{'calls':>10}{'$ @plan':>9}{'$ @tokens':>10}{'$ @GPU':>8}"]
        for s in self.stages:
            L.append(f"{s.stage:<26}{s.sessions:>12}{s.steps:>12.0f}{s.calls:>10.0f}{s.usd_planning:>9.3f}"
                     f"{s.usd_meter:>10.3f}{s.usd_gpu:>8.3f}")
        L.append(f"{'TOTAL':<26}{'':>12}{sum(s.steps for s in self.stages):>12.0f}{self.total_calls:>10.0f}"
                 f"{self.total_planning:>9.3f}{self.total_meter:>10.3f}{self.total_gpu:>8.3f}")
        L += ["", f"Allocation {c.allocation!r}: ${self.remaining:.2f} available. Worst case "
                  f"${self.worst:.2f}: "
                  + ("FITS." if self.fits else "DOES NOT FIT: a pre-registered section 0 fallback needs an amendment.")]
        L += ["", f"Reuse factor: the share of a from-scratch session an edited re-run still costs. Three cases, each "
                  f"against the ${self.remaining:.2f} available (what is left over is what the checker tier can spend "
                  "from the same allocation). Dollars on the worst of the three bases above:", ""]
        cols = self.reuse_cases
        L.append(f"{'stage':<26}{'worst pairs':>12}" + "".join(f"{'reuse ' + format(rc['reuse'], '.1f'):>14}" for rc in cols))
        for i, st in enumerate(self.stages):
            L.append(f"{st.stage:<26}{st.sessions:>12}" + "".join(f"{rc['stage_usd'][i]:>14.3f}" for rc in cols))
        L.append(f"{'TOTAL':<26}{'':>12}" + "".join(f"{rc['worst']:>14.2f}" for rc in cols))
        L.append(f"{'fits the allocation':<26}{'':>12}" + "".join(f"{'FITS' if rc['fits'] else 'DOES NOT FIT':>14}" for rc in cols))
        L.append(f"{'left for the checker':<26}{'':>12}" + "".join(f"{max(rc['left'], 0.0):>14.2f}" for rc in cols))
        L.append(f"{'TOTAL at GPU time':<26}{'':>12}" + "".join(f"{rc['usd_gpu']:>14.2f}" for rc in cols))
        L += ["", f"The run's own budget check uses the reuse it MEASURES (the highest any finished edit stage in the "
                  f"output directory showed), and {FALLBACK_REUSE:g} before any edit stage has run.", ""]
        for rc in self.reuse_cases:
            L.append(f"  reuse {rc['reuse']:g} ({rc['why']}): worst case ${rc['worst']:.2f} "
                     f"(${rc['usd_plan']:.2f} at the planning figure, ${rc['usd_tokens']:.2f} at token prices, "
                     f"${rc['usd_gpu']:.2f} at GPU time): "
                     + (f"FITS, ${rc['left']:.2f} left for the checker." if rc["fits"] else
                        f"DOES NOT FIT, ${-rc['left']:.2f} over; nothing is left for the checker and a "
                        "pre-registered section 0 fallback needs an amendment.")
                     + f" On GPU time alone (the real bill): "
                     + (f"fits, ${self.remaining - rc['usd_gpu']:.2f} left." if rc["usd_gpu"] <= self.remaining + 1e-9
                        else f"does not fit, ${rc['usd_gpu'] - self.remaining:.2f} over."))
        L.append("")
        for name, (usd, fits) in self.sensitivity.items():
            L.append(f"  {name}: ${usd:.2f} ({'fits' if fits else 'does not fit'})")
        return "\n".join(L)


def _meter_step_usd(prices: Optional[Prices] = None) -> float:
    return (prices or Prices.from_env()).cost(SimpleNamespace(**METER_STEP))


def _stage_list(cfg: Test2Config) -> list[tuple[str, str, int, bool]]:
    """(stage, group, worst-case sessions, from_scratch)."""
    keep = (lambda e: cfg.edits is None or e in cfg.edits)
    out = [("baseline", "baseline", cfg.n_baseline, True),
           ("determinism", "4a", cfg.determinism_pairs, True),
           ("null-symmetry", "4a", cfg.null_pairs, True),
           ]
    out += [(f"edit:{MECHANICAL}", "4b", cfg.mechanical_pairs, False)] if keep(MECHANICAL) else []
    out += [(f"edit:{e}", "4b", cfg.defect_cap, False) for e in DEFECTS if keep(e)]
    out += [(f"edit:{e}", "4c", cfg.neutral_cap, False) for e in NEUTRAL if keep(e)]
    return out


def _costs(cfg: Test2Config, steps: float, usd_step: float, meter_step: float, *, reuse: Optional[float] = None,
           overrides: Optional[dict] = None, gpu_step: float = GPU_USD_PER_STEP) -> list[StageCost]:
    reuse = cfg.reuse_factor if reuse is None else reuse
    rows = []
    for stage, group, n, scratch in _stage_list(cfg):
        n = (overrides or {}).get(stage, n)
        eq = n * steps * (1.0 if scratch else reuse)
        rows.append(StageCost(stage, group, n, scratch, eq, eq, eq * usd_step, eq * meter_step, eq * gpu_step))
    return rows


def plan_test2(cfg: Test2Config, *, remaining: Optional[float] = None, prices: Optional[Prices] = None) -> Plan:
    """Stages, worst-case pair counts, calls and dollars, at the planning figure and at the meter's prices."""
    remaining = ALLOCATIONS[cfg.allocation] if remaining is None else remaining
    ms = _meter_step_usd(prices)
    plan = Plan(cfg, _costs(cfg, cfg.steps_per_session, cfg.usd_per_step, ms), cfg.steps_per_session,
                cfg.usd_per_step, ms, remaining)
    for reuse, why in REUSE_CASES:
        rows = _costs(cfg, cfg.steps_per_session, cfg.usd_per_step, ms, reuse=reuse)
        up, ut, ug = (sum(r.usd_planning for r in rows), sum(r.usd_meter for r in rows), sum(r.usd_gpu for r in rows))
        worst = max(up, ut, ug)
        basis = {up: "usd_planning", ut: "usd_meter", ug: "usd_gpu"}[worst]     # per-step prices: one basis is worst
        plan.reuse_cases.append({"reuse": reuse, "why": why, "usd_plan": up, "usd_tokens": ut, "usd_gpu": ug,
                                 "worst": worst, "fits": worst <= remaining + 1e-9, "left": remaining - worst,
                                 "stage_usd": [getattr(r, basis) for r in rows]})
    for label, kw in (("sensitivity: 20 steps per session (the 2.5 smoke measurement)",
                       dict(steps=20.0, reuse=None)),
                      (f"sensitivity: 20 steps per session AND reuse {FALLBACK_REUSE:g} (the smoke run's steps with "
                       "the rehearsal's reuse)", dict(steps=20.0, reuse=FALLBACK_REUSE)),
                      ("sensitivity: no reuse, every edit from scratch (reuse factor 1.0)",
                       dict(steps=float(cfg.steps_per_session), reuse=1.0)),
                      ("sensitivity: GPU time at 10 calls in flight ($0.00064 per step, the 2.5 smoke figure; "
                       "what a run below the 16-in-flight floor would cost)",
                       dict(steps=float(cfg.steps_per_session), reuse=None, gpu=SMOKE_GPU_USD_PER_STEP))):
        rows = _costs(cfg, kw["steps"], cfg.usd_per_step, ms, reuse=kw["reuse"],
                      gpu_step=kw.get("gpu", GPU_USD_PER_STEP))
        usd = max(sum(r.usd_planning for r in rows), sum(r.usd_meter for r in rows), sum(r.usd_gpu for r in rows))
        plan.sensitivity[label] = (usd, usd <= remaining + 1e-9)
    return plan


def fallback_suggestion(cfg: Test2Config, *, steps: float, usd_per_session_step: float, remaining: float,
                        reuse: Optional[float] = None) -> str:
    """The first pre-registered section 0 fallback (cumulative, in order) that would fit. Only a suggestion."""
    ms = usd_per_session_step
    steps_list = [("invariance pair cap 300 -> 200", {f"edit:{e}": 200 for e in NEUTRAL}),
                  ("behavioural-defect pair cap 250 -> 200", {f"edit:{e}": 200 for e in DEFECTS}),
                  ("baseline crowd 500 -> 400 (the pair caps shrink with it)",
                   {"baseline": 400, **{f"edit:{e}": 200 for e in NEUTRAL + DEFECTS}})]
    ov: dict = {}
    names = []
    for label, o in steps_list:
        ov.update(o)
        names.append(label)
        rows = _costs(cfg, steps, ms, ms, overrides=ov, reuse=reuse)
        if sum(r.usd_planning for r in rows) <= remaining + 1e-9:
            return ("pre-registered fallback that would fit (needs a section 9 amendment BEFORE running; not applied): "
                    + "; then ".join(names))
    return "no pre-registered fallback fits: stop and ask the human (section 0, step 4)"


# ---------------------------------------------------------------------------------------------------------------
# the backend: what actually runs sessions (tests replace it with a fake)
# ---------------------------------------------------------------------------------------------------------------

class LiveBackend:
    """Runs baseline, re-run and edit stages through the real crowd runner. Every method returns a plain dict:
    ``{"stopped": None | "budget", "failed": int, ...}``. The model client's key is never read or printed here."""

    def __init__(self, store, llm, *, model: str, prompt_commit: str, meter=None, concurrency: int = 32,
                 allocation: str = ALLOCATION):
        self.store, self.llm, self.model, self.prompt_commit = store, llm, model, prompt_commit
        self.meter, self.concurrency, self.allocation = meter, concurrency, allocation

    def _kw(self):
        return dict(llm=self.llm, model=self.model, prompt_commit=self.prompt_commit, concurrency=self.concurrency,
                    meter=self.meter, allocation=self.allocation)

    @staticmethod
    def _crowd(res) -> dict:
        return {"stopped": res.stopped, "failed": len(res.failed), "failures": res.failed[:5],
                "completed": len(res.completed), "skipped": len(res.skipped), "usd": res.usd, "calls": res.calls,
                "mean_in_flight": res.mean_in_flight, "wall_seconds": res.wall_seconds}

    def served_hashes(self) -> dict:
        """The ``page_hash`` of every page and edit the frozen manifest lists, computed from the store now (the same
        function the session logs use), for the runner's start-up comparison with the manifest."""
        from ecosim.world import variants
        m = json.loads((self.store.root / "edits" / "manifest.json").read_text())
        out = {"baseline": {p: variants.page_hash(self.store, None, p) for p in m["baseline_page_hashes"]}, "edits": {}}
        for e in m["edits"]:
            ed = variants.load_edit(self.store.root / "edits" / f"{e['name']}.edit.js")
            out["edits"][e["name"]] = {"edit_sha256": ed.content_hash,
                                       "page_hashes": {p: variants.page_hash(self.store, ed, p) for p in e["pages"]}}
        return out

    def prompt_freeze(self, dev: bool = False) -> dict:
        """The runner's start-up check that the prompt is the frozen one (see ``check_prompt_freeze``)."""
        return check_prompt_freeze(dev)

    def check_config(self, cfg: "Test2Config") -> dict:
        """The runner's start-up check of the sizes (see ``check_sizes``): the real backend refuses reduced sizes
        without ``--dev``. A test fake has no such method and may run any size."""
        return check_sizes(cfg)

    async def record_baseline(self, personas, out_path, crowd_id: str, stamp: Optional[dict] = None) -> dict:
        """``stamp`` (goals hash, persona seed) goes into the baseline's identity file before the first session runs,
        and a resume under a different stamp is refused (``baseline.record_baseline(extra_meta=...)``)."""
        from ecosim.simulation import baseline
        res = await baseline.record_baseline(self.store, personas, crowd_id=crowd_id, out_path=out_path,
                                             seed=SESSION_SEED, extra_meta=stamp, **self._kw())
        return self._crowd(res)

    async def rerun(self, personas, out_path, crowd_id: str, seed: int) -> dict:
        from ecosim.simulation import baseline, orchestrator
        sess = baseline.identity(self.store, model=self.model, prompt_commit=self.prompt_commit,
                                 seed=SESSION_SEED)["session"]
        res = await orchestrator.run_crowd(self.store, {"A": None}, personas, crowd_id=crowd_id, out_path=out_path,
                                           seed=seed, session_kwargs=sess, **self._kw())
        return self._crowd(res)

    async def compare(self, edit_name: str, baseline_path, out_path, n_pairs: int) -> dict:
        from ecosim.simulation import baseline
        from ecosim.world import variants
        edit = variants.load_edit(self.store.root / "edits" / f"{edit_name}.edit.js")
        s = await baseline.compare_edit(self.store, edit, baseline_path, out_path=out_path, n_pairs=n_pairs,
                                        **self._kw())
        d = s.to_dict()
        d["failed"] = len(s.failed)
        d["failures"] = s.failed[:5]
        d.pop("fork_steps", None)
        return d


# ---------------------------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class StageResult:
    stage: str
    status: str            # complete | cached | incomplete | needs_amendment | failed_check
    message: str = ""
    summary: dict = field(default_factory=dict)


@dataclass
class Test2Outcome:
    status: str            # complete | stopped_4a | incomplete | needs_amendment | partial (a subset of stages ran)
    message: str
    stages: list
    report_md: Optional[str] = None
    report_json: Optional[str] = None


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _dirty_code() -> bool:
    """Is the CODE dirty? ``results/`` (this run's own output) and ``data/`` (the spend ledger) are ignored: writing
    them must not make every report say the tree is dirty."""
    out = _git("status", "--porcelain", "--", ".", ":(exclude)results", ":(exclude)data")
    return out == "unknown" or bool(out)


def _usd_of(recs: list[dict]) -> tuple[float, int]:
    return sum((r.get("usage") or {}).get("usd", 0.0) for r in recs), sum((r.get("usage") or {}).get("calls", 0) for r in recs)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def _balance(meter, allocation: str) -> Optional[dict]:
    """The ledger's snapshot of the allocation, ``{spent, remaining, t}``, or None without a (full) meter.

    ``Meter.balance`` (the ledger's own snapshot: held GPU clocks accrued first, ``t`` the wall time every charge
    already written is at or before). A meter without it (a test stand-in) is read through ``totals`` and has no
    ``t``. This is the one place a balance is read for ``run_log.jsonl``."""
    if meter is None:
        return None
    try:
        fn = getattr(meter, "balance", None)
        t = fn(allocation) if fn is not None else meter.totals()[allocation]
        return {"spent": t.get("spent"), "remaining": t.get("remaining"), "t": t.get("t")}
    except Exception:
        return None


def _snapshot_in(ev: dict) -> Optional[dict]:
    """The ledger snapshot an event recorded, whichever field its kind keeps it in (None: no ledger)."""
    b = ev.get("balance") or ev.get("balance_before") or ev.get("balance_after")
    return b if b and b.get("spent") is not None else None


def stage_intervals(events: list[dict], stage: str) -> list[tuple]:
    """``[(snapshot at start, snapshot at end or None)]``: the stretches of the run log during which ``stage`` ran.

    Each ``stage_start`` (a first start or a resume) opens one at its ledger snapshot, which is on disk before the
    stage's first session. It closes at the stage's own ``stage_end``, or, when the invocation was killed inside
    the stage and logged no end, at the next snapshot any later invocation logged (its ``start`` line). ``None`` as
    the end: still open (the stage is running now, or nothing was logged after the kill yet)."""
    out, open_at, open_inv = [], None, None
    for ev in events:
        snap = _snapshot_in(ev)
        if open_at is not None and snap is not None and (
                (ev.get("event") == "stage_end" and ev.get("stage") == stage) or ev.get("invocation") != open_inv):
            out.append((open_at, snap))
            open_at = None
        if ev.get("event") == "stage_start" and ev.get("stage") == stage and snap is not None:
            if open_at is not None:
                out.append((open_at, snap))
            open_at, open_inv = snap, ev.get("invocation")
    if open_at is not None:
        out.append((open_at, None))
    return out


def stage_spend(events: list[dict], stage: str, meter=None, allocation: str = ALLOCATION) -> Optional[float]:
    """GPU dollars the ledger charged while ``stage`` ran: the sum over ``stage_intervals``. ``None`` when no start
    of the stage recorded a ledger snapshot.

    With a meter, each interval is ``Meter.spent_between(allocation, t0, t1)``: the ledger's own rows between the
    two logged snapshot times, written by any process, so an invocation killed inside the stage is counted (nothing
    of the stage's spend is kept in the running process). Without a meter (a report made from the files alone), or
    for a log whose snapshots carry no time, it is the difference of the two logged ``spent`` figures, which is the
    same dollars. An interval still open is counted up to now with a meter, and not at all without one."""
    ivs = stage_intervals(events, stage)
    if not ivs:
        return None
    between = getattr(meter, "spent_between", None)
    total = 0.0
    for a, b in ivs:
        if between is not None and a.get("t") is not None and (b is None or b.get("t") is not None):
            total += max(0.0, float(between(allocation, a["t"], None if b is None else b["t"])))
        elif b is not None:
            total += max(0.0, float(b["spent"]) - float(a["spent"]))
    return total


def _freeze_tool():
    """``tools/freeze_prompt.py`` as a module (``tools/`` is not a package; the tool is standard library only)."""
    spec = importlib.util.spec_from_file_location("ecosim_tools_freeze_prompt", REPO / "tools" / "freeze_prompt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_prompt_freeze(dev: bool = False, root: Optional[Path] = None) -> dict:
    """Is what the model sees still what was frozen? Returns ``{"state": "frozen", "commit", "content_hash"}``, or
    ``{"state": "dev"}`` when there is no freeze record and ``dev`` allows running anyway. Raises ``Test2Error`` when
    the record exists and anything drifted (the message names each drifted file, symbol or setting; ``dev`` does not
    excuse drift), or when there is no record and ``dev`` is false."""
    fp = _freeze_tool()
    root = Path(root) if root is not None else REPO
    path = root / fp.FROZEN_PATH
    if not path.is_file():
        if not dev:
            raise Test2Error(f"{fp.FROZEN_PATH} not found: the prompt is not frozen. Freeze it first "
                             "(python3 tools/freeze_prompt.py freeze), or pass --dev for a development run "
                             "(labelled in the run log and the report; its report can never say the go criteria pass)")
        return {"state": "dev", "why": f"no {fp.FROZEN_PATH}"}
    try:
        rec = fp.load_record(root)
        drift = fp.verify(root)
    except (fp.FreezeError, ValueError, KeyError, TypeError, OSError) as e:
        raise Test2Error(f"cannot verify the prompt freeze ({fp.FROZEN_PATH}): {type(e).__name__}: {e}; "
                         "refusing to run") from None
    if drift:
        raise Test2Error(f"the prompt or its settings differ from the freeze (commit {rec['commit'][:12]}); "
                         "refusing to run. " + "; ".join(drift))
    return {"state": "frozen", "commit": rec["commit"], "content_hash": rec["content_hash"]}


def goals_sha256() -> str:
    return "sha256:" + hashlib.sha256((REPO / "stores" / STORE_SLUG / "goals.json").read_bytes()).hexdigest()


def read_run_log(out_dir) -> list[dict]:
    p = Path(out_dir) / RUN_LOG
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def redrawn_stages(events: list[dict]) -> list[dict]:
    """Stages whose files shrank or disappeared between two logged snapshots: deleted and re-drawn. Each event holds
    ``stage_files`` = {stage: {"records": n, "done": bool}} taken at the start and the end of an invocation."""
    out, last = [], {}
    for ev in events:
        snap = ev.get("stage_files")
        if snap is None:
            continue
        for st, now in snap.items():
            was = last.get(st)
            if was and (now["records"] < was["records"] or (was["done"] and not now["done"])):
                out.append({"stage": st, "time": ev.get("time"), "records_before": was["records"],
                            "records_after": now["records"], "was_done": was["done"], "is_done": now["done"]})
        last = {**last, **snap}
    return out


# ---------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------

class _Run:
    def __init__(self, cfg: Test2Config, backend, *, remaining_fn: Callable[[], float], log: Callable[[str], None],
                 meter=None):
        self.cfg, self.backend, self.remaining_fn, self.log, self.meter = cfg, backend, remaining_fn, log, meter
        self.dir = Path(cfg.out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.personas = sample(cfg.n_baseline, PERSONA_SEED, load_goals())
        self.baseline_path = self.dir / "baseline.jsonl"
        self.commit = _git("rev-parse", "HEAD")
        self.dev = False                # set by run_test2: this invocation runs without a frozen prompt
        from ecosim.simulation import episode_logger
        self._read = episode_logger.read_jsonl

    # -- files -------------------------------------------------------------------------------------------
    def jsonl(self, stage: str) -> Path:
        return self.dir / (stage.replace(":", "-") + ".jsonl")

    def marker(self, stage: str) -> Path:
        return self.dir / (stage.replace(":", "-") + ".done.json")

    def incomplete_marker(self, stage: str) -> Path:
        return self.dir / (stage.replace(":", "-") + ".incomplete.json")

    def spend_file(self, stage: str) -> Path:
        return self.dir / (stage.replace(":", "-") + ".spend.json")

    def done(self, stage: str) -> Optional[dict]:
        p = self.marker(stage)
        return json.loads(p.read_text()) if p.exists() else None

    def incomplete(self, stage: str) -> Optional[dict]:
        p = self.incomplete_marker(stage)
        return json.loads(p.read_text()) if p.exists() else None

    def finish(self, stage: str, summary: dict) -> None:
        _atomic(self.marker(stage), summary)
        self.incomplete_marker(stage).unlink(missing_ok=True)

    def mark_incomplete(self, stage: str, why: str, summary: dict) -> None:
        _atomic(self.incomplete_marker(stage), {"stage": stage, "incomplete": True, "why": why, "time": _now(),
                                                "commit": self.commit, **summary})

    def dev_stages(self) -> list[str]:
        """Stages any part of which ran in a dev invocation (their done or incomplete marker says so)."""
        return [s for s, *_ in _stage_list(self.cfg)
                if (self.done(s) or {}).get("dev") or (self.incomplete(s) or {}).get("dev")]

    def records(self, stage: str) -> list[dict]:
        p = self.jsonl(stage)
        return list(self._read(p)) if p.exists() else []

    def stage_files(self) -> dict:
        return {s: {"records": len(self.records(s)), "done": self.done(s) is not None}
                for s, *_ in _stage_list(self.cfg)}

    def log_event(self, event: str, **kw) -> None:
        line = json.dumps({"event": event, "time": _now(), **kw}, default=str, sort_keys=True) + "\n"
        with open(self.dir / RUN_LOG, "a") as f:        # append-only: never rewritten
            f.write(line)
            f.flush()

    # -- the baseline's identity: personas, goals ---------------------------------------------------------
    def meta(self) -> Optional[dict]:
        p = self.baseline_path.with_name(self.baseline_path.name + ".meta.json")
        return json.loads(p.read_text()) if p.exists() else None

    def sampled_ids(self) -> list[str]:
        return [p.persona_id for p in self.personas]

    def check_baseline_identity(self) -> None:
        """Refuse to continue if the baseline was recorded for other personas or another goals file."""
        m = self.meta()
        if m is None:
            return
        if m.get("persona_ids") != self.sampled_ids():
            raise Test2Error("the baseline's persona list differs from the personas this configuration samples "
                             "(seed, count or goals changed); refusing to continue")
        if m.get("goals_sha256") is None or m.get("persona_seed") is None:
            raise Test2Error("the baseline's identity file has no goals hash / persona seed (it was not started by "
                             "this runner version); refusing to continue because the personas cannot be verified")
        if m["goals_sha256"] != goals_sha256():
            raise Test2Error(f"the goals file changed since the baseline was recorded (baseline {m['goals_sha256']}, "
                             f"now {goals_sha256()}); refusing to continue: every stage must use the baseline's "
                             "personas")
        if m["persona_seed"] != PERSONA_SEED:
            raise Test2Error(f"persona seed {PERSONA_SEED} differs from the baseline's {m['persona_seed']}")

    def order(self) -> list[str]:
        """THE persona order: the baseline meta's ``persona_ids`` (sampled order), used for every stage."""
        m = self.meta()
        return list(m["persona_ids"]) if m and m.get("persona_ids") else self.sampled_ids()

    def a_records(self) -> dict:
        return {r["persona"]["persona_id"]: r for r in self.records("baseline") if r["page_version"] == "A"}

    def check_served_hashes(self) -> None:
        fn = getattr(self.backend, "served_hashes", None)
        if fn is None:
            return
        try:
            m = json.loads((REPO / "stores" / STORE_SLUG / "edits" / "manifest.json").read_text())
        except OSError as e:
            raise Test2Error(f"cannot read the edit manifest: {e}") from None
        got, bad = fn(), []
        for path, want in (m.get("baseline_page_hashes") or {}).items():
            if got["baseline"].get(path) != want:
                bad.append(f"baseline {path}: served {got['baseline'].get(path)}, manifest {want}")
        for e in m.get("edits", []):
            g = (got["edits"] or {}).get(e["name"]) or {}
            if g.get("edit_sha256") != e.get("edit_sha256"):
                bad.append(f"edit {e['name']}: edit file {g.get('edit_sha256')}, manifest {e.get('edit_sha256')}")
            for path, want in (e.get("page_hashes") or {}).items():
                if (g.get("page_hashes") or {}).get(path) != want:
                    bad.append(f"edit {e['name']} {path}: served {(g.get('page_hashes') or {}).get(path)}, "
                               f"manifest {want}")
        if bad:
            raise Test2Error(f"{len(bad)} served page hash(es) differ from edits/manifest.json (the pages are not "
                             "the frozen ones); refusing to run. First: " + "; ".join(bad[:3]))

    # -- budget ------------------------------------------------------------------------------------------
    def spent(self) -> Optional[float]:
        b = _balance(self.meter, self.cfg.allocation)
        return None if b is None or b["spent"] is None else float(b["spent"])

    def add_spend(self, stage: str, delta: Optional[float]) -> float:
        """Add a GPU-dollar delta to ``<stage>.spend.json``. Not used by this runner any more (its stage spend comes
        from the run log's ledger snapshots, which a kill cannot lose); kept for ``compare._CompareRun``, whose own
        stage loop still books before/after deltas."""
        p = self.spend_file(stage)
        tot = json.loads(p.read_text())["gpu_usd"] if p.exists() else 0.0
        if delta is not None:
            tot += max(0.0, delta)
            _atomic(p, {"stage": stage, "gpu_usd": tot})
        return tot

    def stage_gpu_usd(self, stage: str) -> Optional[float]:
        """The stage's GPU dollars, derived from the run log's balances (``stage_spend``), so a killed invocation's
        spend is counted. An output directory written before the log carried stage balances falls back to its
        ``<stage>.spend.json``."""
        usd = stage_spend(read_run_log(self.dir), stage, self.meter, self.cfg.allocation)
        if usd is None:
            p = self.spend_file(stage)
            return json.loads(p.read_text())["gpu_usd"] if p.exists() else None
        return usd

    def write_spend(self, stage: str) -> Optional[float]:
        """Refresh ``<stage>.spend.json`` (a copy for people; the run log is the source) and return the dollars."""
        usd = self.stage_gpu_usd(stage)
        if usd is not None:
            _atomic(self.spend_file(stage), {"stage": stage, "gpu_usd": usd,
                                             "source": f"the ledger, between the stage's start, resume and end "
                                                       f"snapshots in {RUN_LOG}"})
        return usd

    def measured(self) -> tuple[Optional[float], float]:
        """(measured GPU dollars per fresh session, mean steps per session). The dollars are the ledger's GPU-dollar
        delta around the baseline stage divided by its sessions: the real bill (cold starts and idle time included),
        NOT the per-record token-priced ``usd``, which understates it. ``None`` until the baseline finished (or when
        there was no ledger)."""
        rs = [r for r in self.records("baseline") if (r.get("outcome") or {}).get("end") != "error"]
        steps = sum(len(r["steps"]) for r in rs) / len(rs) if rs else float(self.cfg.steps_per_session)
        gpu = self.stage_gpu_usd("baseline")
        n = len(self.records("baseline"))
        if not self.done("baseline") or not gpu or not n:
            return None, steps
        return gpu / n, steps

    def session_usd(self) -> tuple[float, str]:
        usd, steps = self.measured()
        if usd is not None:
            return usd, f"measured ${usd:.5f} per session ({steps:.1f} steps) from the ledger's GPU dollars"
        return steps * self.cfg.usd_per_step, f"planning figure ${self.cfg.usd_per_step:g} x {steps:g} steps"

    def stage_reuse(self, stage: str) -> Optional[float]:
        """A finished edit stage's measured reuse: its GPU dollars per session over a from-scratch (baseline)
        session's GPU dollars. ``None`` without a ledger measurement of both."""
        d = self.done(stage)
        per, _ = self.measured()
        gpu = self.stage_gpu_usd(stage)
        n = (d or {}).get("sessions") or 0
        if not d or per is None or gpu is None or not n:
            return None
        return gpu / (n * per)

    def reuse(self) -> tuple[float, str]:
        """The reuse factor the budget check uses for edit stages still to run, and where it came from: the HIGHEST
        reuse any finished edit stage in this output directory measured (edits differ: a relabel-only edit costs
        almost nothing, a buy-box defect most of a session, and the check is a worst case), or ``FALLBACK_REUSE``
        before any edit stage has a measurement."""
        got = {st: self.stage_reuse(st) for st, _g, _n, scratch in _stage_list(self.cfg) if not scratch}
        got = {st: r for st, r in got.items() if r is not None}
        if not got:
            return FALLBACK_REUSE, f"reuse {FALLBACK_REUSE:g} (no edit stage has been measured here yet)"
        st = max(got, key=got.get)
        return got[st], (f"reuse {got[st]:.2f}, measured (the highest of {len(got)} finished edit stage(s): "
                         f"{st.split(':', 1)[1]})")

    def check_fits(self, stage: str) -> Optional[str]:
        """Cumulative: this stage plus every unfinished stage after it must fit what is left in the allocation."""
        per, basis = self.session_usd()
        reuse, reuse_basis = self.reuse()
        basis = f"{basis}; edited re-runs at {reuse_basis}"
        todo = [x for x in _stage_list(self.cfg) if not self.done(x[0])]
        names = [x[0] for x in todo]
        rest = todo[names.index(stage):] if stage in names else []
        cost = lambda n, scratch: per * n * (1.0 if scratch else reuse)
        mine = next((cost(n, sc) for st, _g, n, sc in rest if st == stage), 0.0)
        cum = sum(cost(n, sc) for _st, _g, n, sc in rest)
        rem = self.remaining_fn()
        if cum <= rem + 1e-9:
            return None
        _, steps = self.measured()
        sug = fallback_suggestion(self.cfg, steps=steps, usd_per_session_step=per / max(steps, 1e-9), remaining=rem,
                                  reuse=reuse)
        return (f"stage {stage}: worst case ${mine:.2f} for the stage and ${cum:.2f} for it and every unfinished stage "
                f"after it ({basis}) does not fit the ${rem:.2f} left in {self.cfg.allocation!r}. Needs an amendment; "
                f"{sug}")

    # -- stages ------------------------------------------------------------------------------------------
    def _need(self, res: dict, stage: str, summary: Optional[dict] = None) -> None:
        if res.get("stopped") == "budget":
            raise _Stop(f"budget exhausted during {stage}", {**res, **(summary or {})})

    def _bad_ids(self, stage: str, recs: list[dict], ids: list[str]) -> None:
        extra = sorted({r["persona"]["persona_id"] for r in recs} - set(ids))
        if extra:
            raise Test2Error(f"{stage}: {len(extra)} sessions on disk are for personas the stage did not attempt "
                             f"(e.g. {extra[0]}); extra records are never scored. Move the file away or fix the "
                             "cause, and record it")

    @staticmethod
    def _missing_split(res: dict, missing: list[str], reported_failed: Optional[int] = None) -> dict:
        """Personas with no session on disk, split into FAILED (the session ran and raised, so nothing was written)
        and NEVER STARTED (the runner stopped first: the failure breaker tripped). Only a run that was stopped can
        leave sessions unstarted; then the runner's own count of failures says how many of the missing ones failed."""
        n = len(missing)
        rep_ = res.get("failed") if reported_failed is None else reported_failed
        failed = min(int(rep_ or 0), n) if res.get("stopped") else n
        ids = missing
        if failed < n:       # which of the missing ones failed: the runner names the first few
            named = [str(f.get("session_id", "")).split("/")[-2] for f in res.get("failures") or []
                     if str(f.get("session_id", "")).count("/") >= 2]
            ids = [i for i in missing if i in set(named)]
        return {"failed": failed, "never_started": n - failed, "failed_ids": ids[:20], "missing_ids": missing[:20],
                "stopped_by": res.get("stopped")}

    @staticmethod
    def _missing_text(split: dict, completed: int, requested: Optional[int] = None) -> str:
        of = f" of {requested}" if requested is not None else ""
        why = " (the run stopped after repeated failures)" if split["never_started"] else ""
        return (f"{split['failed']}{of} sessions failed (not written), {split['never_started']} never started{why}, "
                f"{completed} completed")

    def _need_complete(self, stage: str, recs: list[dict], ids: list[str], res: dict, extra: Optional[dict] = None
                       ) -> dict:
        """The disk is the truth: a stage is complete only if EVERY attempted persona has a session on disk."""
        self._bad_ids(stage, recs, ids)
        have = {r["persona"]["persona_id"] for r in recs}
        missing = [i for i in ids if i not in have]
        split = self._missing_split(res, missing)
        summary = {"persona_ids": ids, "requested": len(ids), "sessions": len(recs), **split,
                   "completed": len(recs), "failures": res.get("failures", []),
                   "mean_in_flight": res.get("mean_in_flight"), **(extra or {})}
        if missing:
            raise _Stop(self._missing_text(split, len(recs), len(ids)), summary)
        return summary

    async def stage_baseline(self) -> dict:
        stamp = {"goals_sha256": goals_sha256(), "persona_seed": PERSONA_SEED}
        res = await self.backend.record_baseline(self.personas, self.baseline_path, BASELINE_CROWD, stamp=stamp)
        self.check_baseline_identity()
        self._need(res, "baseline")
        recs = self.records("baseline")
        errs = sum(1 for r in recs if r["outcome"]["end"] == "error")
        usd, calls = _usd_of(recs)
        s = self._need_complete("baseline", recs, self.sampled_ids(), res,
                                {"errors": errs, "usd": usd, "calls": calls, "wall_seconds": res.get("wall_seconds")})
        return s

    def rerun_personas(self, n: int) -> list:
        """The re-run's personas: the baseline's own records (never a fresh sample), in the baseline's order."""
        from ecosim.profile.profile_sampler import Persona
        a = self.a_records()
        return [Persona.from_dict(a[pid]["persona"]) for pid in self.order()[:n]]

    async def stage_rerun(self, stage: str, crowd: str, n: int, seed: int) -> dict:
        ids = self.order()[:n]
        res = await self.backend.rerun(self.rerun_personas(n), self.jsonl(stage), crowd, seed)
        self._need(res, stage, {"persona_ids": ids})
        recs = self.records(stage)
        usd, calls = _usd_of(recs)
        return self._need_complete(stage, recs, ids, res, {"usd": usd, "calls": calls})

    def baseline_selector(self) -> dict:
        return {"crowd_id": BASELINE_CROWD, "page_version": "A"}

    def all_records(self, stages: list[str]) -> list[dict]:
        out = list(self.records("baseline"))
        for st in stages:
            out += self.records(st)
        return out

    def attempted(self, done: dict) -> dict:
        """{key: persona ids} from the finished stages' markers; the scorer scores exactly these."""
        out = {}
        for key, stage in (("aa", "null-symmetry"), ("determinism", "determinism")):
            if stage in done:
                out[key] = self._ids(stage, done[stage])
        for e in (MECHANICAL,) + DEFECTS + NEUTRAL:
            if f"edit:{e}" in done:
                out[e] = self._ids(f"edit:{e}", done[f"edit:{e}"])
        return out

    @staticmethod
    def _ids(stage: str, d: dict) -> list:
        if not d.get("persona_ids"):
            raise Test2Error(f"{stage}.done.json records no persona_ids (written by an older runner): it cannot be "
                             "scored exactly; move its files away and re-run the stage")
        return d["persona_ids"]

    def check_4a(self) -> dict:
        done = {s: self.done(s) for s in ("determinism", "null-symmetry")}
        recs = self.records("baseline") + self.records("determinism") + self.records("null-symmetry")
        sel = self.baseline_selector()
        aa = scorer.aa_null_symmetry(recs, sel, {"crowd_id": NULL_CROWD, "page_version": "A"}, n_boot=self.cfg.n_boot,
                                     requested=self.cfg.null_pairs, attempted=self._ids("null-symmetry", done["null-symmetry"]))
        dt = scorer.determinism_rate(recs, sel, {"crowd_id": DETERMINISM_CROWD, "page_version": "A"},
                                     requested=self.cfg.determinism_pairs,
                                     attempted=self._ids("determinism", done["determinism"]))
        ok = bool(aa.passed) and not aa.incomplete and not dt.incomplete
        verdict = aa.verdict if not (aa.passed and dt.incomplete) else f"determinism check {dt.verdict}"
        return {"passed": ok, "verdict": verdict, "p_value": aa.p_value, "n": aa.n, "required": aa.required,
                "n01": aa.n01, "n10": aa.n10, "determinism": dt.verdict, "determinism_n": dt.n,
                "determinism_required": dt.required, "determinism_sequence_rate": dt.sequence_rate,
                "determinism_outcome_rate": dt.outcome_rate}

    async def stage_edit(self, name: str, kind: str) -> dict:
        """``kind``: 'mechanical' (fixed pairs), 'defect' (cap 250) or 'neutral' (cap 300)."""
        out, base = self.jsonl(f"edit:{name}"), self.baseline_path
        a_recs = self.a_records()
        order = self.order()                                  # the baseline meta's sampled order: the same for every edit
        acc = {"compare_calls": 0, "calls": 0, "usd": 0.0, "never_exposed": 0, "exposed": 0, "diverged": 0,
               "changed_unflagged": 0, "baseline_error_steps": 0, "failed_sessions": 0}
        prev = self.incomplete(f"edit:{name}") or {}          # an earlier invocation's partial counts (if it logged any)
        for k in acc:
            if isinstance(prev.get(k), (int, float)) and k != "failed_sessions":
                acc[k] += prev[k]
        state = {"cursor": 0, "baseline_error_ids": [], "failed_ids": []}
        loop = asyncio.get_running_loop()

        async def draw(n: int) -> list:
            pairs: list = []
            while len(pairs) < n and state["cursor"] < len(order):
                upto = min(len(order), state["cursor"] + (n - len(pairs)))
                s = await self.backend.compare(name, base, out, upto)
                acc["compare_calls"] += 1
                acc["calls"] += s.get("calls_made", 0)
                acc["usd"] += s.get("usd_spent", 0.0)
                for k in ("never_exposed", "exposed", "diverged", "changed_unflagged", "baseline_error_steps"):
                    acc[k] += s.get(k, 0)
                acc["failed_sessions"] += s.get("failed", 0)
                partial = {**acc, "pairs_so_far": len(pairs), "persona_ids": order[:upto]}
                if s.get("stopped") == "budget":
                    raise _Stop(f"budget exhausted during edit {name}", partial)
                b = {r["persona"]["persona_id"]: r for r in self.records(f"edit:{name}")}
                for pid in order[state["cursor"]:upto]:
                    ar, br = a_recs[pid], b.get(pid)
                    if ar["outcome"]["end"] == "error":       # the baseline ENDED in an error: excluded from the
                        state["baseline_error_ids"].append(pid)   # pairs, never re-run, counts toward the 5% (A6)
                        continue
                    if br is None:                            # the session failed: the stage cannot be complete
                        state["failed_ids"].append(pid)
                        continue
                    pairs.append((int(bool(ar["outcome"]["first_step"])), int(bool(br["outcome"]["first_step"]))))
                state["cursor"] = upto
                if state["failed_ids"]:
                    split = self._missing_split(s, state["failed_ids"], acc["failed_sessions"])
                    done_n = sum(1 for pid in order[:upto] if pid in b)
                    raise _Stop(self._missing_text(split, done_n), {**partial, **split, "completed": done_n})
            return pairs

        def next_batch(n: int):
            return asyncio.run_coroutine_threadsafe(draw(n), loop).result()

        if kind == "mechanical":
            pairs = await draw(self.cfg.mechanical_pairs)
            summary = {"kind": kind, "n_pairs": len(pairs), "fixed_pairs": self.cfg.mechanical_pairs,
                       "scored_outcome": scorer.MECHANICAL_OUTCOME, "scored_outcome_why": scorer.MECHANICAL_WHY}
            short = len(pairs) < self.cfg.mechanical_pairs
            why = f"the baseline ran out after {len(pairs)} of {self.cfg.mechanical_pairs} pairs"
        else:
            # scaled bounds: a Test 2 dev run with a reduced pilot only (compare's own config has no ``bounds``)
            scaled = (self.cfg.bounds(kind) if hasattr(self.cfg, "bounds")
                      and self.cfg.pilot_pairs < REGISTERED_SIZES["pilot_pairs"] else None)
            run = await asyncio.to_thread(stopping.run_pilot_then_fixed, next_batch, kind=kind,
                                          pilot=self.cfg.pilot_pairs, bounds=scaled)
            summary = {"kind": kind, "n_pairs": run.n, "pilot_pairs": run.pilot_pairs, "target": run.target,
                       "short": run.short, "note": run.note, "sample_size": asdict(run.sample_size)}
            short, why = run.short, f"the baseline ran out after {run.n} of {run.target} pairs"
        ids = order[:state["cursor"]]
        recs = self.records(f"edit:{name}")
        self._bad_ids(f"edit:{name}", recs, ids)
        summary.update(acc, persona_ids=ids, requested=len(ids), sessions=len(recs),
                       baseline_error_ids=state["baseline_error_ids"], baseline_errors=len(state["baseline_error_ids"]),
                       failed=0, baseline_sessions=len(order))
        if short:
            raise _Stop(why, summary)
        return summary

    # -- exposure counts for the report ------------------------------------------------------------------
    @staticmethod
    def _is_copy(r: dict) -> bool:
        """Is this B record a relabelled baseline copy (no step of its own, no model call)? ``forked_from.step``
        says so exactly; a record without it is judged by never having seen the change."""
        f = r.get("forked_from")
        if isinstance(f, dict) and isinstance(f.get("step"), int):
            return f["step"] >= len(r.get("steps") or [])
        return r.get("first_exposure_step") is None

    def exposure(self, edit: str, d: Optional[dict]) -> dict:
        """What happened to each persona the edit attempted. ``never_exposed`` counts baseline COPIES (no model
        call); every other session was re-run from its fork step, for one of four reasons. ``baseline_errors`` are
        the personas whose baseline session ended in an error: excluded, no B session (A6)."""
        recs = self.records(f"edit:{edit}")
        never = sum(1 for r in recs if self._is_copy(r))
        forked = len(recs) - never
        kinds = ("exposed", "diverged", "changed_unflagged", "baseline_error_steps")
        out = {"sessions": len(recs), "never_exposed": never, "forked": forked,
               "baseline_errors": (d or {}).get("baseline_errors"), "calls": _usd_of(recs)[1]}
        if d and sum(d.get(k, 0) for k in kinds) == forked:
            out.update({k: d.get(k, 0) for k in kinds})
        else:
            out.update({k: None for k in kinds})    # the stage ran over several invocations: the split was lost
        return out

    # -- the report --------------------------------------------------------------------------------------
    def scoring_report(self, complete_edits: list[str], done: dict) -> scorer.Report:
        """Scores only what finished, and on exactly the personas each stage attempted."""
        recs = self.all_records(["determinism", "null-symmetry"] + [f"edit:{e}" for e in complete_edits])
        ssz = {e: scorer.SampleSize(**done[f"edit:{e}"]["sample_size"]) for e in complete_edits
               if (done.get(f"edit:{e}") or {}).get("sample_size")}
        att = self.attempted({k: v for k, v in done.items() if k in ("determinism", "null-symmetry")
                              or k.startswith("edit:")})
        rep = scorer.score(recs, baseline_crowd=BASELINE_CROWD,
                           aa_crowd=NULL_CROWD if "null-symmetry" in done else None,
                           determinism_crowd=DETERMINISM_CROWD if "determinism" in done else None,
                           sample_sizes=ssz, roles=_ROLES, n_boot=self.cfg.n_boot, attempted=att,
                           requested={"aa": self.cfg.null_pairs, "determinism": self.cfg.determinism_pairs,
                                      "mechanical": self.cfg.mechanical_pairs})
        return rep

    def provenance(self, stages_seen: list[str]) -> dict:
        manifest = {}
        mp = REPO / "stores" / STORE_SLUG / "edits" / "manifest.json"      # relative to the repo, never the cwd
        try:
            manifest = json.loads(mp.read_text())
        except OSError:
            pass
        seen: dict[str, set] = {}
        for st in ["baseline"] + stages_seen:
            for r in self.records(st):
                key = r["page_version"] if not r.get("edit") else f"{r['page_version']}:{r['edit']}"
                seen.setdefault(key, set()).update(s["page_hash"] for s in r["steps"] if s.get("page_hash"))
        m = self.meta() or {}
        return {"commit": self.commit, "dirty": _dirty_code(),
                "model": self.cfg.model, "prompt_commit": self.cfg.prompt_commit, "store": STORE_SLUG,
                "persona_seed": PERSONA_SEED, "goals": load_goals(), "goals_sha256": goals_sha256(),
                "goals_sha256_in_baseline_meta": m.get("goals_sha256"),
                "manifest_baseline_page_hashes": manifest.get("baseline_page_hashes"),
                "manifest_edit_page_hashes": {e["name"]: {"edit_sha256": e.get("edit_sha256"),
                                                          "page_hashes": e.get("page_hashes")}
                                              for e in manifest.get("edits", [])},
                "page_hashes_seen": {k: sorted(v) for k, v in sorted(seen.items())}}


def _status_block(run: _Run, results: list[StageResult], status: str, message: str, done: dict, prov: dict) -> str:
    L = ["## Run status", "", f"**{status}**: {message}", ""]
    if prov.get("reduced_sizes"):
        L += ["**REDUCED SIZES (development run; the minimums below are scaled with the configured sizes, not the "
              "pre-registered ones):** "
              + "; ".join(f"`{k}` {v['configured']} (registered {v['registered']})"
                          for k, v in prov["reduced_sizes"].items())
              + ". " + prov.get("reduced_sizes_note", ""), ""]
    if prov.get("dev_stages"):
        L += [f"**{DEV_LABEL}** Stages run (in whole or in part) without a frozen prompt: "
              + ", ".join(f"`{s}`" for s in prov["dev_stages"]) + ". Nothing on this page is a pre-registered result "
              "and no go call can be made from it.", ""]
    L += ["| Stage | State | Pairs / sessions | Dollars (logged, token-priced) | GPU dollars (ledger) | Note |",
          "|---|---|---|---|---|---|"]
    by = {r.stage: r for r in results}
    for stage, _g, _n, _s in _stage_list(run.cfg):
        d = done.get(stage)
        r = by.get(stage)
        inc = run.incomplete(stage)
        state = "complete" if d else ("incomplete" if inc else (r.status if r else "not run"))
        recs = run.records(stage)
        usd, _ = _usd_of(recs)
        n = (d or {}).get("n_pairs", (d or {}).get("sessions", len(recs)))
        note = (r.message if r and not d else (d or {}).get("note") or (inc or {}).get("why") or "")
        gpu = run.stage_gpu_usd(stage)
        L.append(f"| {stage} | {state} | {n} | ${usd:.4f} | {'n/a' if gpu is None else f'${gpu:.4f}'} | {note} |")
    ex = [(e, run.exposure(e, done.get(f'edit:{e}'))) for e in (MECHANICAL,) + DEFECTS + NEUTRAL if f"edit:{e}" in done]
    if ex:
        L += ["", "### Exposure by edit (all sessions run for the edit)", "",
              "| Edit | Sessions | Never exposed (baseline copy) | Exposed | Diverged | Other forks | "
              "Re-run from a baseline error step | Baseline ended in an error (excluded) | Model calls | "
              "Measured reuse |", "|---|---|---|---|---|---|---|---|---|---|"]
        for e, x in ex:
            f = lambda v: "n/a (resumed)" if v is None else v
            ru = run.stage_reuse(f"edit:{e}")
            L.append(f"| {e} | {x['sessions']} | {x['never_exposed']} | {f(x['exposed'])} | {f(x['diverged'])} | "
                     f"{f(x['changed_unflagged'])} | {f(x['baseline_error_steps'])} | "
                     f"{'n/a' if x['baseline_errors'] is None else x['baseline_errors']} | {x['calls']} | "
                     f"{'n/a' if ru is None else format(ru, '.2f')} |")
        L += ["", "A session is a baseline copy (no model call) or was re-run from its fork step. Re-runs: the "
              "shopper saw the change (exposed), the shopper's action no longer exists (diverged), the page read "
              "differently with nothing changed in view (other forks), or a baseline error step did not repeat on "
              "the edited page (re-run from a baseline error step; a step that repeats is replayed, not re-run). "
              "A persona whose baseline session ENDED in an error has no B session: it is excluded from the edit's "
              "pairs and counts toward the 5% cutoff (A4, A6). Measured reuse: the stage's GPU dollars per session "
              "over the baseline's."]
    L += ["", "### Provenance", "",
          f"- Commit `{prov['commit']}`{' (code dirty)' if prov['dirty'] else ''}; model `{prov['model']}`; "
          f"prompt commit `{prov['prompt_commit']}`; store `{prov['store']}`; persona seed {prov['persona_seed']}.",
          f"- Goals file {prov['goals_sha256']}; in the baseline's identity file: "
          f"{prov.get('goals_sha256_in_baseline_meta') or 'n/a'}.",
          f"- Model and prompt commit in the session records: {', '.join(prov.get('records_models') or ['n/a'])} / "
          f"{', '.join(prov.get('records_prompt_commits') or ['n/a'])}"
          + ("" if prov.get('records_match_config', True) else " (DIFFERS from the configured model or prompt commit)")
          + ".",
          f"- Page hashes seen: " + "; ".join(f"{k}: {len(v)}" for k, v in prov["page_hashes_seen"].items())
          + " (all listed in report.json).", ""]
    events = read_run_log(run.dir)
    starts = [e for e in events if e["event"] == "start"]
    ends = {e.get("invocation"): e for e in events if e["event"] == "end"}
    L += [f"### Invocations ({RUN_LOG}, append-only)", ""]
    if not starts:
        L += ["No invocation was logged.", ""]
    else:
        L += ["| # | Time (UTC) | Arguments | Commit | Code dirty | Prompt | Ledger before | Ledger after | Result |",
              "|---|---|---|---|---|---|---|---|---|"]
        frz = lambda f: "not checked" if not f else "DEV (not frozen)" if f.get("state") == "dev" else (
            f"frozen `{str(f.get('content_hash'))[:16]}`")
        bal = lambda b: "n/a" if not b or b.get("spent") is None else (
            f"spent ${b['spent']:.4f}, left ${b['remaining']:.4f}")
        for st in starts:
            en = ends.get(st["invocation"]) or {}
            args = st.get("args") or {}
            L.append(f"| {st['invocation']} | {st['time']} | {', '.join(f'{k}={v}' for k, v in args.items())} | "
                     f"`{str(st.get('commit'))[:10]}` | {'yes' if st.get('dirty_code') else 'no'} | "
                     f"{frz(st.get('prompt_freeze'))} | "
                     f"{bal(st.get('balance_before'))} | {bal(en.get('balance_after'))} | "
                     f"{en.get('status', 'no end logged (killed or crashed)')} |")
        L.append("")
    red = redrawn_stages(events)
    if red:
        L += ["**RE-DRAWN STAGES (files were deleted and the stage drawn again; the log shows when):**", ""]
        for x in red:
            L.append(f"- `{x['stage']}`: {x['records_before']} records"
                     f"{' and a done marker' if x['was_done'] else ''} before, {x['records_after']} records"
                     f"{' and no done marker' if x['was_done'] and not x['is_done'] else ''} at {x['time']}. "
                     "An 'unusable' stage may be re-run only after its cause is fixed and recorded.")
        L.append("")
    return "\n".join(L) + "\n"


def write_report(run: _Run, results: list[StageResult], status: str, message: str) -> tuple[str, str]:
    done = {s: run.done(s) for s, *_ in _stage_list(run.cfg)}
    done = {k: v for k, v in done.items() if v}
    complete_edits = [e for e in (MECHANICAL,) + DEFECTS + NEUTRAL if f"edit:{e}" in done]
    stages_seen = [s for s in done if s != "baseline"]
    cfg_model, cfg_pc = run.cfg.model, run.cfg.prompt_commit
    rep = run.scoring_report(complete_edits, done) if "baseline" in done else None
    prov = run.provenance(stages_seen)
    prov["dev_stages"] = run.dev_stages()
    prov["reduced_sizes"] = reduced_sizes(run.cfg)
    if prov["reduced_sizes"]:
        c = run.cfg
        prov["reduced_sizes_note"] = (
            f"Scaled minimums: determinism {scorer.min_pairs_4a(c.determinism_pairs)} of {c.determinism_pairs}, null "
            f"symmetry {scorer.min_pairs_4a(c.null_pairs)} of {c.null_pairs}, mechanical check {c.mechanical_pairs} "
            f"pairs, defects {c.bounds('defect')[0]} to {c.defect_cap} pairs, neutral edits {c.bounds('neutral')[0]} "
            f"to {c.neutral_cap}. Not a pre-registered result.")
    if rep is not None and prov["dev_stages"] and "go" in rep.results:
        rep.results["go"] = dataclasses.replace(
            rep.results["go"], all_pass=False,
            overall="not met: " + DEV_LABEL + " (" + ", ".join(prov["dev_stages"]) + " ran without a frozen prompt), "
                    "so the criteria above are not a pre-registered result",
            note="No go call can be made from a dev run.")
    if rep is not None:
        prov["records_models"], prov["records_prompt_commits"] = rep.models, rep.prompt_commits
        prov["records_match_config"] = (rep.models in ([], [cfg_model]) and rep.prompt_commits in ([], [cfg_pc]))
    status_md = _status_block(run, results, status, message, done, prov)
    if rep is None:
        md = (f"# Test 2 results\n\n**{scorer.MOCK_LABEL}**\n\nRun under commit `{prov['commit']}`, model "
              f"`{prov['model']}`.\n\nNo baseline crowd has finished, so there is nothing to score.\n\n" + status_md
              + f"---\n{scorer.MOCK_LABEL}.\n")
    else:
        md = scorer.render_markdown(rep, commit=prov["commit"])
        head, sep, tail = md.partition("\n## ")
        md = head + "\n" + status_md + (sep + tail if sep else "")
    payload = {"status": status, "message": message, "label": scorer.MOCK_LABEL, "provenance": prov,
               "dev": bool(prov["dev_stages"]), "dev_stages": prov["dev_stages"],
               "reduced_sizes": prov["reduced_sizes"],
               "exposure": {e: run.exposure(e, done.get(f"edit:{e}")) for e in complete_edits},
               "stage_gpu_usd": {s: run.stage_gpu_usd(s) for s, *_ in _stage_list(run.cfg)},
               "stages": {s: done.get(s) for s, *_ in _stage_list(run.cfg)},
               "stage_states": {r.stage: {"status": r.status, "message": r.message} for r in results},
               "incomplete_stages": {s: run.incomplete(s) for s, *_ in _stage_list(run.cfg) if run.incomplete(s)},
               "invocations": read_run_log(run.dir), "redrawn_stages": redrawn_stages(read_run_log(run.dir)),
               "scorer": rep.to_dict() if rep else None}
    mdp, jp = run.dir / "report.md", run.dir / "report.json"
    mdp.write_text(md)
    jp.write_text(json.dumps(payload, indent=2, default=str, allow_nan=False) + "\n")
    return str(mdp), str(jp)


def _remaining(meter, allocation: str) -> Callable[[], float]:
    if meter is None:
        return lambda: ALLOCATIONS[allocation]
    return lambda: meter.totals()[allocation]["remaining"]


async def run_test2(cfg: Test2Config, backend, *, meter=None, only: Optional[list[str]] = None,
                    log: Callable[[str], None] = print) -> Test2Outcome:
    """Run Test 2 in the pre-registered order. ``only``: a subset of ``GROUPS``; prerequisites must already be done."""
    groups = list(GROUPS) if not only else [g for g in GROUPS if g in only]
    bad = set(only or ()) - set(GROUPS)
    if bad:
        raise Test2Error(f"unknown stage group(s) {sorted(bad)}; known: {list(GROUPS)}")
    fn = getattr(backend, "check_config", None)          # the real backend only: refuses reduced sizes without --dev
    reduced = fn(cfg) if fn is not None else reduced_sizes(cfg)
    run = _Run(cfg, backend, remaining_fn=_remaining(meter, cfg.allocation), log=log, meter=meter)
    run.check_baseline_identity()
    freeze = None
    if set(groups) - {"report"}:
        run.check_served_hashes()
        fn = getattr(backend, "prompt_freeze", None)     # the real backend only; a test fake has no prompt to drift
        if fn is not None:
            freeze = fn(cfg.dev)                         # Test2Error: drifted, or not frozen and not --dev
    run.dev = bool(freeze) and freeze.get("state") == "dev"
    if run.dev:
        log(f"[test2] {DEV_LABEL}. No frozen prompt ({freeze.get('why')}); every stage this invocation touches is "
            "marked dev and the report cannot say the go criteria pass.")
    prior = read_run_log(run.dir)
    inv = 1 + max([e.get("invocation", 0) for e in prior], default=0)
    run.log_event("start", invocation=inv, argv=sys.argv, commit=run.commit, dirty_code=_dirty_code(),
                  args={"model": cfg.model, "prompt_commit": cfg.prompt_commit, "only": ",".join(only or []) or "all",
                        "concurrency": cfg.concurrency, "n_baseline": cfg.n_baseline, "dev": cfg.dev,
                        **{k: getattr(cfg, k) for k in REGISTERED_SIZES if k != "n_baseline"}},
                  reduced_sizes=reduced,
                  prompt_freeze=freeze, dev=run.dev,
                  balance_before=_balance(meter, cfg.allocation), stage_files=run.stage_files())
    results: list[StageResult] = []
    state = {"status": None, "message": ""}

    def prereq(stage: str) -> None:
        if not run.done(stage):
            raise Test2Error(f"stage {stage!r} must finish before this one (run it first; --stages is a subset, "
                             "not a reordering)")

    async def do(stage: str, group: str, sessions: int, scratch: bool, fn) -> bool:
        """Run one stage unless finished. Returns False when the run must stop."""
        if run.done(stage):
            results.append(StageResult(stage, "cached", "finished earlier; not re-run", run.done(stage)))
            return True
        why = run.check_fits(stage)
        if why:
            results.append(StageResult(stage, "needs_amendment", why))
            state.update(status="needs_amendment", message=why)
            return False
        # dev is sticky per stage: set before the first session (so a killed dev stage is still marked), carried by
        # the incomplete marker into any later resume, and written into the done marker.
        earlier = run.incomplete(stage) or {}
        dev = {"dev": True} if run.dev or earlier.get("dev") else {}
        if run.dev:      # keeps what an earlier partial run of the stage recorded (its counts), adds the mark
            keep = {k: v for k, v in earlier.items() if k not in ("stage", "incomplete", "why", "time", "commit")}
            run.mark_incomplete(stage, earlier.get("why") or "started in a dev run (no frozen prompt) and not finished",
                                {**keep, **dev})
        log(f"[test2] {stage}: starting" + (" (dev)" if dev else ""))
        t0 = time.monotonic()

        def close(status: str) -> Optional[float]:
            """Log the ledger balance at the stage's end and return the stage's GPU dollars so far (all invocations)."""
            run.log_event("stage_end", invocation=inv, stage=stage, status=status,
                          balance=_balance(meter, cfg.allocation))
            return run.write_spend(stage)

        # the balance at the stage's start (or resume) goes to disk BEFORE the first session: a kill cannot lose it
        run.log_event("stage_start", invocation=inv, stage=stage, resumed=bool(run.records(stage)),
                      balance=_balance(meter, cfg.allocation))
        try:
            summary = await fn()
        except (_Stop, BudgetExceeded) as e:
            close("incomplete")
            reason = getattr(e, "why", None) or str(e)
            msg = f"{reason}: stage {stage} is incomplete (its records stay; a re-run resumes and retries it)"
            run.mark_incomplete(stage, reason, {**(getattr(e, "summary", None) or {}), **dev})
            results.append(StageResult(stage, "incomplete", msg, getattr(e, "summary", {})))
            state.update(status="incomplete", message=msg)
            return False
        except BaseException:        # Ctrl-C or a crash: say so in the log if we still can, then let it go
            try:
                close("interrupted")
            except Exception:
                pass
            raise
        gpu = close("complete")
        summary["wall_seconds_stage"] = round(time.monotonic() - t0, 1)
        summary.update(commit=run.commit, gpu_usd=gpu, finished=_now())
        summary.update(dev)
        if stage == "baseline":
            summary["usd_per_session"] = (gpu / summary["sessions"]) if gpu and summary.get("sessions") else None
        elif not scratch:
            per = (run.done("baseline") or {}).get("usd_per_session")
            summary["reuse_measured"] = (gpu / (summary["sessions"] * per)
                                         if gpu is not None and per and summary.get("sessions") else None)
        run.finish(stage, summary)
        results.append(StageResult(stage, "complete", "", summary))
        log(f"[test2] {stage}: complete ({summary.get('sessions', summary.get('n_pairs'))} sessions/pairs)")
        return True

    def group_stages(g: str):
        return [x for x in _stage_list(cfg) if x[1] == g]

    ok = True
    try:
        if "baseline" in groups and ok:
            ok = await do("baseline", "baseline", cfg.n_baseline, True, run.stage_baseline)
        if "4a" in groups and ok:
            prereq("baseline")
            ok = await do("determinism", "4a", cfg.determinism_pairs, True,
                          lambda: run.stage_rerun("determinism", DETERMINISM_CROWD, cfg.determinism_pairs,
                                                  SESSION_SEED))
            if ok:
                ok = await do("null-symmetry", "4a", cfg.null_pairs, True,
                              lambda: run.stage_rerun("null-symmetry", NULL_CROWD, cfg.null_pairs, NULL_SEED))
        if ok and ("4b" in groups or "4c" in groups or "4a" in groups) and run.done("null-symmetry") \
                and run.done("determinism"):
            chk = run.done("null-symmetry").get("check") or None
            if chk is None:
                chk = run.check_4a()
                d = run.done("null-symmetry")
                d["check"] = chk
                run.finish("null-symmetry", d)
            if not chk["passed"]:
                msg = (f"4a did not pass ({chk['verdict']}). Phase 4 stops here: no edit was run and "
                       "no A/B result is interpreted (pre-registration section 4a).")
                results.append(StageResult("null-symmetry", "failed_check", msg, chk))
                state.update(status="stopped_4a", message=msg)
                ok = False
        for g in ("4b", "4c"):
            if g in groups and ok:
                prereq("baseline")
                prereq("null-symmetry")
                for stage, _g, n, scratch in group_stages(g):
                    name = stage.split(":", 1)[1]
                    kind = ("mechanical" if name == MECHANICAL else "defect" if name in DEFECTS else "neutral")
                    ok = await do(stage, g, n, scratch, lambda name=name, kind=kind: run.stage_edit(name, kind))
                    if not ok:
                        break
    finally:
        pass

    if state["status"] is None:
        state.update(zip(("status", "message"), headline(run)))
    out = Test2Outcome(state["status"], state["message"], results)
    run.log_event("end", invocation=inv, status=state["status"], message=state["message"],
                  balance_after=_balance(meter, cfg.allocation), stage_files=run.stage_files())
    # every invocation writes the report, whatever ``only`` names (a partial --stages run included)
    out.report_md, out.report_json = write_report(run, results, state["status"], state["message"])
    log(f"[test2] report written: {out.report_md}")
    return out


def headline(run: _Run) -> tuple[str, str]:
    """The run's status when this invocation itself hit nothing (no budget stop, no failed check): the most severe
    state PRESENT in the output directory. A stage left incomplete (by this or an earlier invocation) beats a failed
    4a, which beats "partial" (stages not yet run), which beats "complete"."""
    stages = [s for s, *_ in _stage_list(run.cfg)]
    inc = {s: run.incomplete(s) for s in stages if not run.done(s) and run.incomplete(s)}
    if inc:
        return "incomplete", ("incomplete stage(s): " + "; ".join(
            f"{s} ({(m.get('why') or 'not finished')})" for s, m in inc.items())
            + ". Their records stay and nothing from them is scored; run the stage again to resume it")
    chk = (run.done("null-symmetry") or {}).get("check")
    if chk and not chk.get("passed"):
        return "stopped_4a", (f"4a did not pass ({chk.get('verdict')}). Phase 4 stops here: no A/B result is "
                              "interpreted (pre-registration section 4a).")
    if all(run.done(s) for s in stages):
        return "complete", "every stage finished"
    return "partial", "the requested stages finished; others have not run"
