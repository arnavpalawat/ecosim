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

* **Every edit sees the same personas in the same order**: the baseline file's own order, taken from the front
  (``compare_edit(n_pairs=k)`` takes the first k baseline sessions). The 100-pair pilot of one edit is the first 100
  personas of every other edit's pilot.
* **Stage outputs.** Each stage writes its own JSONL under ``out_dir`` and, when finished, ``<stage>.done.json``.
  A re-run skips finished stages and resumes an unfinished one from its JSONL (the underlying runners skip session
  ids already on disk). A finished stage is never re-run.
* **Budget.** Before each stage its worst-case cost (pairs at the cap, measured dollars per session once the baseline
  exists, reuse factor 0.5 for edit stages) is compared with what is left in the ``test2`` allocation. If it does not
  fit the run stops with ``needs_amendment`` and the pre-registered section 0 fallback is only *suggested*: scope is
  never cut silently. ``BudgetExceeded`` inside a stage marks it incomplete and writes a partial report that says so.
  Incomplete stages are never scored.
* **Sample size** uses ``stopping.run_pilot_then_fixed``; the pilot sees pairs as ``(first_step A, first_step B)``
  including sessions that errored on B (their logged outcome), because only the direction-blind total is used. The
  verdicts (``scorer``) drop error pairs and apply A4's 5% cutoff.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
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
REUSE_FACTOR = 0.5               # 3.2: an edited re-run costs about half of a from-scratch B run
DEFAULT_STEPS = 15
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

    @property
    def defect_cap(self) -> int:
        return scorer.DEFECT_BOUNDS[1]

    @property
    def neutral_cap(self) -> int:
        return scorer.INVARIANCE_BOUNDS[1]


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
             f"$0.00020 at 48; the real bill, which the budget meter is being changed to charge). "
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
    for label, kw in (("sensitivity: 20 steps per session (the 2.5 smoke measurement)",
                       dict(steps=20.0, reuse=None)),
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


def fallback_suggestion(cfg: Test2Config, *, steps: float, usd_per_session_step: float, remaining: float) -> str:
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
        rows = _costs(cfg, steps, ms, ms, overrides=ov)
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

    async def record_baseline(self, personas, out_path, crowd_id: str) -> dict:
        from ecosim.simulation import baseline
        res = await baseline.record_baseline(self.store, personas, crowd_id=crowd_id, out_path=out_path,
                                             seed=SESSION_SEED, **self._kw())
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


def _usd_of(recs: list[dict]) -> tuple[float, int]:
    return sum((r.get("usage") or {}).get("usd", 0.0) for r in recs), sum((r.get("usage") or {}).get("calls", 0) for r in recs)


# ---------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------

class _Run:
    def __init__(self, cfg: Test2Config, backend, *, remaining_fn: Callable[[], float], log: Callable[[str], None]):
        self.cfg, self.backend, self.remaining_fn, self.log = cfg, backend, remaining_fn, log
        self.dir = Path(cfg.out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.personas = sample(cfg.n_baseline, PERSONA_SEED, load_goals())
        self.baseline_path = self.dir / "baseline.jsonl"
        from ecosim.simulation import episode_logger
        self._read = episode_logger.read_jsonl

    # -- files -------------------------------------------------------------------------------------------
    def jsonl(self, stage: str) -> Path:
        return self.dir / (stage.replace(":", "-") + ".jsonl")

    def marker(self, stage: str) -> Path:
        return self.dir / (stage.replace(":", "-") + ".done.json")

    def done(self, stage: str) -> Optional[dict]:
        p = self.marker(stage)
        return json.loads(p.read_text()) if p.exists() else None

    def finish(self, stage: str, summary: dict) -> None:
        tmp = self.marker(stage).with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
        tmp.replace(self.marker(stage))

    def records(self, stage: str) -> list[dict]:
        p = self.jsonl(stage)
        return list(self._read(p)) if p.exists() else []

    # -- budget ------------------------------------------------------------------------------------------
    def measured(self) -> tuple[Optional[float], float]:
        """(measured dollars per fresh session, mean steps per session) from the baseline file, or (None, planning)."""
        rs = [r for r in self.records("baseline") if (r.get("outcome") or {}).get("end") != "error"]
        if not rs:
            return None, float(self.cfg.steps_per_session)
        usd = sum((r.get("usage") or {}).get("usd", 0.0) for r in rs) / len(rs)
        steps = sum(len(r["steps"]) for r in rs) / len(rs)
        return (usd if usd > 0 else None), steps

    def session_usd(self) -> tuple[float, str]:
        usd, steps = self.measured()
        if usd is not None:
            return usd, f"measured ${usd:.5f} per session ({steps:.1f} steps) in the baseline"
        return steps * self.cfg.usd_per_step, f"planning figure ${self.cfg.usd_per_step:g} x {steps:g} steps"

    def check_fits(self, stage: str, sessions: int, scratch: bool) -> Optional[str]:
        per, basis = self.session_usd()
        worst = per * sessions * (1.0 if scratch else self.cfg.reuse_factor)
        rem = self.remaining_fn()
        if worst <= rem + 1e-9:
            return None
        _, steps = self.measured()
        sug = fallback_suggestion(self.cfg, steps=steps, usd_per_session_step=per / max(steps, 1e-9),
                                  remaining=rem)
        return (f"stage {stage}: worst case ${worst:.2f} ({sessions} sessions, {basis}) does not fit the "
                f"${rem:.2f} left in {self.cfg.allocation!r}. Needs an amendment; {sug}")

    # -- stages ------------------------------------------------------------------------------------------
    def _need(self, res: dict, stage: str) -> None:
        if res.get("stopped") == "budget":
            raise _Stop(f"budget exhausted during {stage}", res)

    async def stage_baseline(self) -> dict:
        res = await self.backend.record_baseline(self.personas, self.baseline_path, BASELINE_CROWD)
        self._need(res, "baseline")
        recs = self.records("baseline")
        errs = sum(1 for r in recs if r["outcome"]["end"] == "error")
        usd, calls = _usd_of(recs)
        per, steps = self.measured()
        return {"sessions": len(recs), "errors": errs, "failed": res.get("failed", 0), "usd": usd, "calls": calls,
                "usd_per_session": per, "steps_per_session": steps,
                "usd_per_step": (per / steps if per and steps else None),
                "mean_in_flight": res.get("mean_in_flight"), "wall_seconds": res.get("wall_seconds")}

    async def stage_rerun(self, stage: str, crowd: str, n: int, seed: int) -> dict:
        res = await self.backend.rerun(self.personas[:n], self.jsonl(stage), crowd, seed)
        self._need(res, stage)
        recs = self.records(stage)
        usd, calls = _usd_of(recs)
        return {"sessions": len(recs), "requested": n, "failed": res.get("failed", 0), "usd": usd, "calls": calls,
                "mean_in_flight": res.get("mean_in_flight")}

    def baseline_selector(self) -> dict:
        return {"crowd_id": BASELINE_CROWD, "page_version": "A"}

    def all_records(self, stages: list[str]) -> list[dict]:
        out = list(self.records("baseline"))
        for st in stages:
            out += self.records(st)
        return out

    def check_4a(self) -> dict:
        base = self.records("baseline")
        det = self.records("determinism")
        nul = self.records("null-symmetry")
        recs = base + det + nul
        sel = self.baseline_selector()
        aa = scorer.aa_null_symmetry(recs, sel, {"crowd_id": NULL_CROWD, "page_version": "A"}, n_boot=self.cfg.n_boot)
        dt = scorer.determinism_rate(recs, sel, {"crowd_id": DETERMINISM_CROWD, "page_version": "A"})
        return {"passed": bool(aa.passed), "verdict": aa.verdict, "p_value": aa.p_value, "n": aa.n,
                "n01": aa.n01, "n10": aa.n10, "determinism": dt.verdict, "determinism_sequence_rate": dt.sequence_rate,
                "determinism_outcome_rate": dt.outcome_rate}

    async def stage_edit(self, name: str, kind: str) -> dict:
        """``kind``: 'mechanical' (fixed pairs), 'defect' (cap 250) or 'neutral' (cap 300)."""
        out, base = self.jsonl(f"edit:{name}"), self.baseline_path
        a_recs = {r["persona"]["persona_id"]: r for r in self.records("baseline") if r["page_version"] == "A"}
        order = list(a_recs)                                  # the baseline file's own order: the same for every edit
        acc = {"compare_calls": 0, "calls": 0, "usd": 0.0, "never_exposed": 0, "exposed": 0, "diverged": 0,
               "changed_unflagged": 0, "baseline_errors": 0, "failed_sessions": 0}
        state = {"cursor": 0, "missing": 0}
        loop = asyncio.get_running_loop()

        async def draw(n: int) -> list:
            pairs: list = []
            while len(pairs) < n and state["cursor"] < len(order):
                upto = min(len(order), state["cursor"] + (n - len(pairs)))
                s = await self.backend.compare(name, base, out, upto)
                acc["compare_calls"] += 1
                acc["calls"] += s.get("calls_made", 0)
                acc["usd"] += s.get("usd_spent", 0.0)
                for k in ("never_exposed", "exposed", "diverged", "changed_unflagged"):
                    acc[k] += s.get(k, 0)
                acc["failed_sessions"] += s.get("failed", 0)
                if s.get("stopped") == "budget":
                    raise _Stop(f"budget exhausted during edit {name}", {**acc, "pairs_so_far": len(pairs)})
                b = {r["persona"]["persona_id"]: r for r in self.records(f"edit:{name}")}
                for pid in order[state["cursor"]:upto]:
                    ar, br = a_recs[pid], b.get(pid)
                    if br is None:                            # baseline errored (not forked) or the session failed
                        state["missing"] += 1
                        continue
                    pairs.append((int(bool(ar["outcome"]["first_step"])), int(bool(br["outcome"]["first_step"]))))
                state["cursor"] = upto
            return pairs

        def next_batch(n: int):
            return asyncio.run_coroutine_threadsafe(draw(n), loop).result()

        if kind == "mechanical":
            pairs = await draw(self.cfg.mechanical_pairs)
            summary = {"kind": kind, "n_pairs": len(pairs), "fixed_pairs": self.cfg.mechanical_pairs}
        else:
            run = await asyncio.to_thread(stopping.run_pilot_then_fixed, next_batch, kind=kind,
                                          pilot=self.cfg.pilot_pairs)
            summary = {"kind": kind, "n_pairs": run.n, "pilot_pairs": run.pilot_pairs, "target": run.target,
                       "short": run.short, "note": run.note, "sample_size": asdict(run.sample_size)}
        acc["baseline_errors"] = sum(1 for r in a_recs.values() if r["outcome"]["end"] == "error")
        summary.update(acc, missing_pairs=state["missing"], baseline_sessions=len(order))
        return summary

    # -- the report --------------------------------------------------------------------------------------
    def scoring_report(self, complete_edits: list[str], done: dict) -> scorer.Report:
        """Scores only what finished. A finished edit's required pairs and underpowered flag come from its pilot."""
        recs = self.all_records(["determinism", "null-symmetry"] + [f"edit:{e}" for e in complete_edits])
        ssz = {e: scorer.SampleSize(**done[f"edit:{e}"]["sample_size"]) for e in complete_edits
               if (done.get(f"edit:{e}") or {}).get("sample_size")}
        rep = scorer.score(recs, baseline_crowd=BASELINE_CROWD,
                           aa_crowd=NULL_CROWD if "null-symmetry" in done else None,
                           determinism_crowd=DETERMINISM_CROWD if "determinism" in done else None,
                           sample_sizes=ssz, roles=_ROLES, n_boot=self.cfg.n_boot)
        return rep

    def provenance(self, stages_seen: list[str]) -> dict:
        manifest = {}
        mp = Path("stores") / STORE_SLUG / "edits" / "manifest.json"
        try:
            manifest = json.loads(mp.read_text())
        except OSError:
            pass
        seen: dict[str, set] = {}
        for st in ["baseline"] + stages_seen:
            for r in self.records(st):
                key = r["page_version"] if not r.get("edit") else f"{r['page_version']}:{r['edit']}"
                seen.setdefault(key, set()).update(s["page_hash"] for s in r["steps"] if s.get("page_hash"))
        return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain")),
                "model": self.cfg.model, "prompt_commit": self.cfg.prompt_commit, "store": STORE_SLUG,
                "persona_seed": PERSONA_SEED, "goals": load_goals(),
                "manifest_baseline_page_hashes": manifest.get("baseline_page_hashes"),
                "manifest_edit_page_hashes": {e["name"]: {"edit_sha256": e.get("edit_sha256"),
                                                          "page_hashes": e.get("page_hashes")}
                                              for e in manifest.get("edits", [])},
                "page_hashes_seen": {k: sorted(v) for k, v in sorted(seen.items())}}


def _status_block(run: _Run, results: list[StageResult], status: str, message: str, done: dict, prov: dict) -> str:
    L = ["## Run status", "", f"**{status}**: {message}", ""]
    L += ["| Stage | State | Pairs / sessions | Dollars (logged) | Note |", "|---|---|---|---|---|"]
    by = {r.stage: r for r in results}
    for stage, _g, _n, _s in _stage_list(run.cfg):
        d = done.get(stage)
        r = by.get(stage)
        state = "complete" if d else (r.status if r else "not run")
        recs = run.records(stage)
        usd, _ = _usd_of(recs)
        n = (d or {}).get("n_pairs", (d or {}).get("sessions", len(recs)))
        note = (r.message if r and not d else (d or {}).get("note") or "")
        L.append(f"| {stage} | {state} | {n} | ${usd:.4f} | {note} |")
    L += ["", "### Provenance", "",
          f"- Commit `{prov['commit']}`{' (working tree dirty)' if prov['dirty'] else ''}; model `{prov['model']}`; "
          f"prompt commit `{prov['prompt_commit']}`; store `{prov['store']}`; persona seed {prov['persona_seed']}.",
          f"- Model and prompt commit in the session records: {', '.join(prov.get('records_models') or ['n/a'])} / "
          f"{', '.join(prov.get('records_prompt_commits') or ['n/a'])}"
          + ("" if prov.get('records_match_config', True) else " (DIFFERS from the configured model or prompt commit)")
          + ".",
          f"- Page hashes seen: " + "; ".join(f"{k}: {len(v)}" for k, v in prov["page_hashes_seen"].items())
          + " (all listed in report.json).", ""]
    return "\n".join(L) + "\n"


def write_report(run: _Run, results: list[StageResult], status: str, message: str) -> tuple[str, str]:
    done = {s: run.done(s) for s, *_ in _stage_list(run.cfg)}
    done = {k: v for k, v in done.items() if v}
    complete_edits = [e for e in (MECHANICAL,) + DEFECTS + NEUTRAL if f"edit:{e}" in done]
    stages_seen = [s for s in done if s != "baseline"]
    cfg_model, cfg_pc = run.cfg.model, run.cfg.prompt_commit
    rep = run.scoring_report(complete_edits, done) if "baseline" in done else None
    prov = run.provenance(stages_seen)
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
               "stages": {s: done.get(s) for s, *_ in _stage_list(run.cfg)},
               "stage_states": {r.stage: {"status": r.status, "message": r.message} for r in results},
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
    run = _Run(cfg, backend, remaining_fn=_remaining(meter, cfg.allocation), log=log)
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
        why = run.check_fits(stage, sessions, scratch)
        if why:
            results.append(StageResult(stage, "needs_amendment", why))
            state.update(status="needs_amendment", message=why)
            return False
        log(f"[test2] {stage}: starting")
        t0 = time.monotonic()
        try:
            summary = await fn()
        except (_Stop, BudgetExceeded) as e:
            msg = f"{getattr(e, 'why', None) or e}: stage {stage} is incomplete (its records stay; a re-run resumes)"
            results.append(StageResult(stage, "incomplete", msg, getattr(e, "summary", {})))
            state.update(status="incomplete", message=msg)
            return False
        if summary.get("failed", 0) or summary.get("failed_sessions", 0):
            log(f"[test2] {stage}: {summary.get('failed') or summary.get('failed_sessions')} sessions failed twice "
                "(not written; re-running retries them)")
        summary["wall_seconds_stage"] = round(time.monotonic() - t0, 1)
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
        if ok and ("4b" in groups or "4c" in groups or "4a" in groups) and run.done("null-symmetry"):
            chk = run.done("null-symmetry").get("check") or None
            if chk is None:
                chk = run.check_4a()
                d = run.done("null-symmetry")
                d["check"] = chk
                run.finish("null-symmetry", d)
            if not chk["passed"]:
                msg = (f"4a null symmetry did not pass ({chk['verdict']}). Phase 4 stops here: no edit was run and "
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
        every = all(run.done(s) for s, *_ in _stage_list(cfg))
        state.update(status="complete" if every else "partial",
                     message="every stage finished" if every else "the requested stages finished; others have not run")
    out = Test2Outcome(state["status"], state["message"], results)
    if "report" in groups:
        out.report_md, out.report_json = write_report(run, results, state["status"], state["message"])
        log(f"[test2] report written: {out.report_md}")
    return out
