"""One command: a store and one or more page edits in, a verdict out (``ecosim_compare.py``; guide: docs/compare.md).

    out = await run_compare(CompareConfig(store="stores/tamsin-hollow", edits=("x.edit.js",), out_dir=..., max_usd=4),
                            LiveBackend(cfg), meter=run_meter(cfg))

This is an AD-HOC comparison, not one of the pre-registered tests. It composes the pieces those tests use and adds
nothing statistical of its own:

    checks      the store validates; every edit passes the edit guard and changes what the page reader sees; the
                prompt matches the freeze (or ``dev``); the worst-case plan fits the budget; the endpoint serves the
                expected model. A failed check refuses the run before any session.
    baseline    ``baseline.record_baseline``: the sampled personas on the unedited page (the A side of every edit)
    edit:<name> ``baseline.compare_edit`` (fork at first exposure), sized by ``stopping.run_pilot_then_fixed``: a
                direction-blind pilot, then the rest. One stage per edit, in command order, on the same personas.
    noise-check ``orchestrator.run_crowd`` again on the unedited page with other seeds (only with ``noise_check``)
    report      ``scorer.compare`` per edit, ``scorer.funnel``, cost from the spend ledger, provenance

What is reused from the Test 2 runner (``evaluation/test2.py``): the stage files and markers, the invocation log, the
resume rules and the pilot-then-fixed edit stage are ``test2._Run``'s, inherited by ``_CompareRun``; the backend is
``test2.LiveBackend`` with this run's store, edits, seed and entry page. A finished stage (``<stage>.done.json``) is
never run again; an unfinished one continues from its JSONL; ``run_log.jsonl`` gets a ``start`` and an ``end`` line for
every invocation, refused ones included.

Wording. The verdict sentences, the label and the "what this does not show" block are constants in this file.
``assert_conservative`` refuses to write a report whose prose makes a claim about real people ("customers will ...").

Budget. GPU time is charged through the spend meter to ``allocation``. ``run_meter`` builds a meter whose cap for that
allocation is what the run may still spend (``max_usd`` minus what this output directory already spent, and never
more than a pre-registered allocation has left), so the meter itself stops a call that would cross ``max_usd``. Before
every stage the stage's worst case is compared with what is left, and the run stops there if it does not fit.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ecosim.evaluation import scorer, stats, stopping, test2
from ecosim.evaluation.test2 import (GPU_USD_PER_STEP, PLANNING_USD_PER_STEP, RUN_LOG, StageResult, Test2Error,
                                     _atomic, _balance, _dirty_code, _git, _meter_step_usd, _now, _Stop, _usd_of,
                                     check_prompt_freeze, read_run_log, redrawn_stages)
from ecosim.infrastructure.spend import ALLOCATIONS, BudgetExceeded, Meter, Prices
from ecosim.profile.profile_sampler import sample

REPO = Path(__file__).resolve().parents[2]
BASELINE_CROWD = "compare-baseline"
NOISE_CROWD = "compare-noise"
ADHOC = "adhoc"                      # the default allocation: not one of the pre-registered four (spend.ALLOCATIONS)
ALPHA = 0.05
EDIT_CAP = scorer.DEFECT_BOUNDS[1]   # 250: the pre-registered pair cap of the sizing rule this command uses
STEP_CAP = 20                        # SessionConfig.max_steps: no session makes more steps than this
EXPECTED_REUSE = 0.5                 # 3.2: an edited re-run costs about half of a from-scratch session
COLD_START_S = 131.0                 # results/2.1-smoke.md: first request to a scaled-to-zero server
IDLE_TAIL_S = 120.0                  # the server's scaledown window: billed after the last call unless it is stopped
CALLS_PER_MINUTE = 268.0             # results/2.1-smoke.md at 16 calls in flight (358 at 48)
RUNG0_PATH = "results/rung0-report.json"
RUN_FILE = "run.json"
CHECKS_FILE = "checks.json"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# ---------------------------------------------------------------------------------------------------------------
# fixed wording (tests pin every string below; nothing in a report's prose comes from anywhere else)
# ---------------------------------------------------------------------------------------------------------------

LABEL = scorer.MOCK_LABEL            # docs/PREREGISTRATION.md section 6, verbatim
NOT_SHOWN_HEADING = "## What this does not show"
NOT_SHOWN = (
    "- The simulator has not been validated against real visitors.\n"
    "- A simulated difference is a hypothesis to test with real traffic, not a prediction.\n"
    "- This is an ad-hoc comparison of simulated sessions, not one of the pre-registered tests.\n"
    "- The page reader sees text and layout, not pixels: a purely visual edit is invisible to it."
)
OUTCOME_PHRASE = {"first_step": "took a first purchase step", "add_to_cart": "added to cart"}
VERDICT_TEXT = {
    "more": "Simulated shoppers {phrase} MORE often on the edited page than on the original page.",
    "less": "Simulated shoppers {phrase} LESS often on the edited page than on the original page.",
    "none": ("No detectable difference in how often simulated shoppers {phrase} on the edited page and on the "
             "original page. That is not evidence that the two pages perform the same."),
    "unusable": ("Not interpreted: more than 5% of the simulated sessions on one side ended in an error, so this "
                 "comparison is unusable."),
    "not_scored": "Not scored: this edit's stage did not finish, so there is no result to read.",
}
NOISE_SKIPPED = ("The noise check was not run (no `--noise-check`). Without it there is no measure of how much this "
                 "crowd differs between two runs of the identical page, so an edit's difference cannot be judged "
                 "against the crowd's own noise. Running it is recommended.")
NOISE_INCOMPLETE = "The noise check was asked for but did not finish, so it has no result."
NOISE_EXPLAIN = ("The noise check ran the unedited page a second time for the same simulated shoppers with different "
                 "seeds. Both sides are the identical page, so any difference below is the crowd's own noise. Read "
                 "each edit's difference against it: a difference no larger than this is not distinguishable from "
                 "re-running the same page.")
NOISE_DIFFERS = ("CAUTION: the two runs of the identical page differed detectably. Edit differences from this crowd "
                 "should not be interpreted until the cause is found.")
RUNG0_MISSING = ("The simulator's own pre-registered tests have not been run (`results/rung0-report.json` does not "
                 "exist), so there is no evidence yet that the simulated crowd behaves sensibly.")
RUNG0_PRESENT = ("The simulator's own pre-registered tests (`results/rung0-report.json`) state the overall verdict "
                 "`{overall}`. That verdict is about the simulator being sensible on a mock store, not realistic.")
RUNG0_UNREADABLE = "The simulator's own test report (`results/rung0-report.json`) exists but could not be read."
DEV_LABEL = "DEV RUN: the shopper prompt was not frozen (no docs/frozen_prompt.json) for these stages"
SECONDARY_NOTE = "secondary outcome, not adjusted for multiple comparisons"
EXPOSED_NOTE = ("SECONDARY, descriptive only: pairs whose edited session had the change in view. Selecting on "
                "exposure breaks the pairing's fairness, so this never decides the verdict.")

# Prose a report may never contain: a claim about what real people will do. Text between backticks (names, hashes,
# headings and other data-derived strings) is not prose and is not checked.
FORBIDDEN = (
    r"\b(?:customers?|visitors?|buyers?|users?|people|consumers?|real shoppers?|your shoppers?|humans?)\s+"
    r"(?:will|would|are going to|are likely to|should)\b",
    r"\bwill\s+(?:increase|decrease|improve|boost|lift|raise|lower|reduce|hurt|convert|buy|sell|win|lose)\b",
    r"\b(?:predicts?|predicted|guarantees?|guaranteed|proves?|proven)\b",
    r"\b(?:conversions?|revenue|sales)\s+(?:will|would)\b",
)
_FORBIDDEN_RE = [re.compile(p, re.I) for p in FORBIDDEN]


class CompareError(RuntimeError):
    """The run is refused: a check before spending failed. Nothing was run."""


class ClaimRefused(RuntimeError):
    """A report's prose would make a claim about real people. The report is not written."""


def assert_conservative(markdown: str) -> None:
    """Raise ``ClaimRefused`` if the report's prose (everything outside backticks) matches ``FORBIDDEN``."""
    prose = re.sub(r"`[^`\n]*`", "` `", markdown)
    for rx in _FORBIDDEN_RE:
        m = rx.search(prose)
        if m:
            raise ClaimRefused(f"refusing to write a report that says {m.group(0)!r}: a simulated result is not a "
                               "claim about real people")


def verdict_key(diff: Optional[float], p: Optional[float], rejected: bool) -> str:
    """more / less / none from the paired difference (B minus A) and whether its test rejected."""
    if not rejected or diff is None or p is None or diff == 0:
        return "none"
    return "more" if diff > 0 else "less"


def verdict_text(key: str, outcome: str = "first_step") -> str:
    return VERDICT_TEXT[key].format(phrase=OUTCOME_PHRASE[outcome])


# ---------------------------------------------------------------------------------------------------------------
# serving (docs/serving.md): the command never deploys or stops anything; it prints these
# ---------------------------------------------------------------------------------------------------------------

SERVING = {
    "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8": {
        "app": "ecosim-vllm", "gpu": "H100", "usd_per_second": "0.001192", "exports": [],
        "warm": ['curl -sS -H "Authorization: Bearer $ECOSIM_LLM_API_KEY" "$ECOSIM_LLM_BASE_URL/models"'
                 "     # any tiny request; the first one pays the cold start (about 131 s)"]},
    "Qwen/Qwen3-8B-FP8": {
        "app": "ecosim-vllm-8b", "gpu": "L40S", "usd_per_second": "0.000553",
        "exports": ["export ECOSIM_VLLM_APP_NAME=ecosim-vllm-8b ECOSIM_VLLM_MODEL=Qwen/Qwen3-8B-FP8 "
                    "ECOSIM_VLLM_GPU=L40S",
                    "export ECOSIM_VLLM_DEFAULT_CHAT_KWARGS='{\"enable_thinking\": false}'"],
        "warm": ["export ECOSIM_LLM_EXTRA_BODY='{\"chat_template_kwargs\": {\"enable_thinking\": false}}'",
                 "python3 scripts/verify_thinking_off.py     # warms the server AND verifies thinking is off"]},
}


def stop_command(model: Optional[str]) -> str:
    app = (SERVING.get(model or "") or {}).get("app")
    if app is None:
        return ("modal app list        # find the app serving this model (it is not in docs/serving.md), then:\n"
                "modal app stop -y <app>")
    return f"modal app stop -y {app}\nmodal app list        # {app} must read \"stopped\""


def serve_commands(model: Optional[str]) -> str:
    """The deploy, warm-up and stop commands of docs/serving.md for ``model``. Printed, never executed."""
    s = SERVING.get(model or "")
    if s is None:
        known = ", ".join(sorted(SERVING))
        return (f"Model {model!r} is not in docs/serving.md (known: {known}). Set ECOSIM_VLLM_APP_NAME, "
                "ECOSIM_VLLM_MODEL and ECOSIM_VLLM_GPU for it, then use the same three steps as below with your "
                "app name.\n\n" + serve_commands(sorted(SERVING)[0]))
    L = [f"# Serving {model} on Modal (docs/serving.md). Deploying is a deliberate human or lead action:",
         "# this command only prints the steps; it never runs them.", "", "# 1. deploy (from the repo root)"]
    L += s["exports"]
    L += ["modal run scripts/modal_vllm.py::download_weights     # CPU only, no GPU seconds",
          "modal run scripts/modal_vllm.py                       # CPU only flag check: every line must say OK",
          "python -m modal deploy scripts/modal_vllm.py          # prints the URL", "",
          "# 2. warm up (the client's settings; the key comes from the Modal secret, never from a file here)",
          f"export ECOSIM_LLM_BASE_URL=https://<ws>--{s['app']}-serve.modal.run/v1 ECOSIM_LLM_MODEL={model} "
          "ECOSIM_LLM_API_KEY=<key>",
          f"export ECOSIM_GPU_USD_PER_SECOND={s['usd_per_second']}     # {s['gpu']}: the rate the budget meter charges",
          "export SSL_CERT_FILE=/etc/ssl/cert.pem                # macOS python.org builds"]
    L += s["warm"]
    L += ["", "# 3. stop, and confirm stopped (an idle server bills until its 120 s scaledown)"]
    L += stop_command(model).splitlines()
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------
# configuration and the plan
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CompareConfig:
    store: str                        # a local store directory (never a URL)
    edits: tuple                      # edit files, in the order they are run
    out_dir: str
    max_usd: float
    pairs: int = 300                  # personas in the baseline crowd = the most pairs any edit can have
    seed: int = 0                     # persona sample seed and session seed; the noise check uses seed + 1
    entry: str = "/index.html"
    noise_check: bool = False
    noise_pairs: int = 100
    allocation: str = ADHOC
    concurrency: int = 32
    model: str = "unset"
    dev: bool = False                 # allow a run with no docs/frozen_prompt.json (labelled)
    pilot_pairs_max: int = stopping.PILOT_PAIRS
    n_boot: int = 10000
    usd_per_step: float = PLANNING_USD_PER_STEP
    steps_per_session: int = STEP_CAP
    rung0_path: Optional[str] = None  # tests; default results/rung0-report.json in the repo

    @property
    def pilot_pairs(self) -> int:     # read by test2._Run.stage_edit
        return min(self.pilot_pairs_max, self.pairs)

    @property
    def n_noise(self) -> int:
        return min(self.noise_pairs, self.pairs)

    @property
    def edit_cap(self) -> int:
        return min(self.pairs, EDIT_CAP)


def is_url(s: str) -> bool:
    s = str(s).strip().lower()
    return "://" in s or s.startswith(("www.", "http:", "https:", "//"))


def worst_step_usd(cfg: CompareConfig, prices: Optional[Prices] = None) -> float:
    """Dollars per step for the worst case: the largest of the planning figure, the meter's token prices for a typical
    step, and measured GPU time at 16 calls in flight (the three bases the Test 2 plan uses)."""
    return max(cfg.usd_per_step, _meter_step_usd(prices), GPU_USD_PER_STEP)


@dataclass
class PlanRow:
    stage: str
    sessions: int               # still to run, at the cap
    calls_worst: float
    usd_worst: float
    usd_expected: float
    minutes_worst: float
    basis: str


@dataclass
class Plan:
    rows: list
    overhead_usd: float
    available: float
    budget_note: str
    gpu_rate: float

    @property
    def sessions(self) -> int:
        return sum(r.sessions for r in self.rows)

    @property
    def calls(self) -> float:
        return sum(r.calls_worst for r in self.rows)

    @property
    def worst(self) -> float:
        return sum(r.usd_worst for r in self.rows) + (self.overhead_usd if self.rows else 0.0)

    @property
    def expected(self) -> float:
        return sum(r.usd_expected for r in self.rows) + (self.overhead_usd if self.rows else 0.0)

    @property
    def minutes(self) -> float:
        return sum(r.minutes_worst for r in self.rows) + ((COLD_START_S + IDLE_TAIL_S) / 60 if self.rows else 0.0)

    @property
    def fits(self) -> bool:
        return self.worst <= self.available + 1e-9

    def to_dict(self) -> dict:
        return {"rows": [asdict(r) for r in self.rows], "overhead_usd": self.overhead_usd, "sessions": self.sessions,
                "calls_worst": self.calls, "usd_worst": self.worst, "usd_expected": self.expected,
                "minutes_worst": self.minutes, "available": self.available, "fits": self.fits,
                "budget_note": self.budget_note, "gpu_usd_per_second": self.gpu_rate}

    def render(self) -> str:
        L = ["Plan (what is still to run; no model call has been made)", "",
             f"{'stage':<30}{'sessions':>9}{'calls':>9}{'$ worst':>9}{'$ expected':>11}{'minutes':>9}"]
        for r in self.rows:
            L.append(f"{r.stage:<30}{r.sessions:>9}{r.calls_worst:>9.0f}{r.usd_worst:>9.2f}{r.usd_expected:>11.2f}"
                     f"{r.minutes_worst:>9.1f}")
        if self.rows:
            L.append(f"{'cold start + idle tail':<30}{'':>9}{'':>9}{self.overhead_usd:>9.2f}{self.overhead_usd:>11.2f}"
                     f"{(COLD_START_S + IDLE_TAIL_S) / 60:>9.1f}")
        L.append(f"{'TOTAL':<30}{self.sessions:>9}{self.calls:>9.0f}{self.worst:>9.2f}{self.expected:>11.2f}"
                 f"{self.minutes:>9.1f}")
        for b in sorted({r.basis for r in self.rows}):
            L.append(f"  basis: {b}")
        L += [f"  GPU rate ${self.gpu_rate:.6f} per second (set ECOSIM_GPU_USD_PER_SECOND to the served GPU's rate, "
              "docs/serving.md).",
              f"Budget: {self.budget_note}",
              f"Worst case ${self.worst:.2f} against ${self.available:.2f} available: "
              + ("FITS." if self.fits else "DOES NOT FIT.")]
        return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------
# the budget meter for one run
# ---------------------------------------------------------------------------------------------------------------

def run_spent(out_dir) -> float:
    """GPU dollars every invocation on this output directory has charged so far (its ``*.spend.json`` files)."""
    tot = 0.0
    for p in sorted(Path(out_dir).glob("*.spend.json")):
        try:
            tot += float(json.loads(p.read_text()).get("gpu_usd") or 0.0)
        except (OSError, ValueError):
            continue
    return tot


def check_allocation(name: str) -> None:
    if name != ADHOC and name not in ALLOCATIONS:
        raise CompareError(f"unknown allocation {name!r}: use {ADHOC!r} (the default, outside the pre-registered "
                           f"budget) or one of the pre-registered {sorted(ALLOCATIONS)}")


def run_meter(cfg: CompareConfig, *, ledger=None, prices: Optional[Prices] = None, clock=time.monotonic) -> Meter:
    """The spend meter for this run. Its cap for ``cfg.allocation`` is what is already committed there plus what this
    run may still spend (``max_usd`` minus ``run_spent``); for a pre-registered allocation it is never above that
    allocation's own cap. ``adhoc`` is added through the meter's ``allocations`` argument: ``spend.ALLOCATIONS`` (the
    pre-registered $20) is not edited and ``adhoc`` spending does not count against it."""
    check_allocation(cfg.allocation)
    probe = Meter(ledger, prices, allocations={**ALLOCATIONS, cfg.allocation: float("inf")}, clock=clock)
    t = probe.totals()[cfg.allocation]
    committed = t["spent"] + t["reserved"]
    cap = committed + max(0.0, cfg.max_usd - run_spent(cfg.out_dir))
    if cfg.allocation in ALLOCATIONS:
        cap = min(cap, ALLOCATIONS[cfg.allocation])
    return Meter(ledger, prices, allocations={**ALLOCATIONS, cfg.allocation: cap}, clock=clock)


# ---------------------------------------------------------------------------------------------------------------
# the backend (tests replace it with a fake that has the same methods)
# ---------------------------------------------------------------------------------------------------------------

def list_models(config, timeout: float = 300.0) -> list[str]:
    """The model ids an OpenAI-compatible endpoint reports (``GET <base_url>/models``). The key is sent as a Bearer
    header and is scrubbed from any error. The timeout covers a cold start."""
    headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
    scrub = (lambda s: s.replace(config.api_key, "<redacted>")) if config.api_key else (lambda s: s)
    try:
        req = urllib.request.Request(config.base_url + "/models", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
        return [str(m.get("id")) for m in data.get("data", []) if isinstance(m, dict)]
    except urllib.error.HTTPError as e:
        raise CompareError(f"the model endpoint answered HTTP {e.code} to GET /models") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, AttributeError) as e:
        raise CompareError(f"the model endpoint did not answer GET /models: {type(e).__name__}: "
                           f"{scrub(str(e))[:200]}") from None


class LiveBackend(test2.LiveBackend):
    """The real crowd runner for one compare run. ``load()`` (called by the run's checks) reads the store, the edit
    files and the model settings; until then nothing is touched, so a bad argument is refused inside the logged run.

    ``llm`` / ``endpoint`` / ``freeze`` are seams for the end-to-end test: a scripted model, the ids its "endpoint"
    reports, and the prompt-freeze check. By default they are the real client, ``list_models`` and
    ``test2.check_prompt_freeze``."""

    def __init__(self, cfg: CompareConfig, *, meter=None, llm=None, endpoint: Optional[Callable[[], list]] = None,
                 freeze: Optional[Callable[[bool], dict]] = None, allow_dirty: bool = False):
        self.cfg, self.meter = cfg, meter
        self.llm, self._endpoint, self._freeze, self.allow_dirty = llm, endpoint, freeze, allow_dirty
        self.concurrency, self.allocation = cfg.concurrency, cfg.allocation
        self.model, self.prompt_commit = cfg.model, "unset"
        self.store = None
        self._edits: dict = {}
        self._frozen: Optional[dict] = None

    # -- loading and identity ---------------------------------------------------------------------------
    def load(self) -> None:
        from ecosim.world import variants
        from ecosim.world.store import FactsError, load_store
        root = Path(self.cfg.store)
        try:
            self.store = load_store(root.resolve().name, stores_dir=root.resolve().parent)
        except FactsError as e:
            raise CompareError(f"the store does not load: {e}") from None
        self._edits = {}
        for path in self.cfg.edits:
            if is_url(path) or not Path(path).is_file():
                raise CompareError(f"edit {path!r} is not a local file")
            try:
                ed = variants.load_edit(path)
            except (variants.EditError, OSError, UnicodeDecodeError) as e:
                raise CompareError(f"edit file {path!r} cannot be read: {e}") from None
            if ed.name in self._edits:
                raise CompareError(f"two edit files are both named {ed.name!r}; names must be unique in one run")
            self._edits[ed.name] = ed
        if self.llm is None:
            from ecosim.infrastructure.llm_client import Client, Config, LLMConfigError
            try:
                conf = Config.from_env()          # never prints the key
            except LLMConfigError as e:
                raise CompareError(f"the model client is not configured: {e}") from None
            if self.cfg.model not in ("unset", conf.model):
                raise CompareError(f"--model {self.cfg.model!r} differs from ECOSIM_LLM_MODEL {conf.model!r}; the "
                                   "report would record the wrong model")
            self.model = conf.model
            self.llm = Client(conf)
            if self._endpoint is None:
                self._endpoint = lambda: list_models(conf)

    def edits(self) -> dict:
        return {n: e.content_hash for n, e in self._edits.items()}

    def goals(self) -> list:
        from ecosim.world.store import FactsError, load_goals
        try:
            return load_goals(self.store)
        except FactsError as e:
            raise CompareError(f"the store has no usable goals.json (the personas' goals come from it): {e}") from None

    def identity(self) -> dict:
        from ecosim.simulation import baseline
        return {"store": self.store.slug, "store_fingerprint": baseline._fingerprint(self.store),
                "goals_sha256": "sha256:" + hashlib.sha256((self.store.root / "goals.json").read_bytes()).hexdigest()}

    # -- checks -------------------------------------------------------------------------------------------
    def store_problems(self) -> list:
        from ecosim.world.store import validate
        return validate(self.store)

    async def edit_check(self, name: str) -> dict:
        """The edit guard's problems (visible to humans, no hidden text, no invented facts) and how many elements
        and sections of the READER's view the edit changes. Zero changes means no shopper can see the edit."""
        from ecosim.simulation import orchestrator
        from ecosim.world import variants
        from ecosim.world.browser import Browser
        edit = self._edits[name]
        problems = await asyncio.to_thread(variants.check_edit, self.store, edit)
        if problems:
            return {"problems": problems, "changed": 0}
        base, var = variants.VariantServer(self.store, None), variants.VariantServer(self.store, edit)
        try:
            async with Browser() as browser:
                ch = await orchestrator.compute_changed_ids(self.store, edit, base, var, browser)
        finally:
            base.close()
            var.close()
        return {"problems": [], "changed": len(ch.elements) + len(ch.sections)}

    def prompt_freeze(self, dev: bool = False) -> dict:
        """Frozen: the sessions record the freeze's commit as their prompt commit (the freeze check is what proves
        the prompt is that commit's, so unrelated commits do not block a resume). Dev: the current commit, checked
        by the crowd runner (``orchestrator.check_prompt_commit``)."""
        f = (self._freeze or check_prompt_freeze)(dev)
        self._frozen = f
        if f.get("state") == "frozen":
            self.prompt_commit = str(f["commit"])[:12]
        else:
            self.prompt_commit = _git("rev-parse", "--short", "HEAD")
        return f

    def endpoint_models(self) -> list:
        return list(self._endpoint()) if self._endpoint is not None else [self.model]

    # -- stages -------------------------------------------------------------------------------------------
    def _kw(self):
        frozen = bool(self._frozen) and self._frozen.get("state") == "frozen"
        return dict(super()._kw(), allow_dirty=self.allow_dirty or frozen)

    def _session(self) -> dict:
        return {"entry_path": self.cfg.entry}

    async def record_baseline(self, personas, out_path, crowd_id: str, stamp: Optional[dict] = None) -> dict:
        from ecosim.simulation import baseline
        res = await baseline.record_baseline(self.store, personas, crowd_id=crowd_id, out_path=out_path,
                                             seed=self.cfg.seed, session_kwargs=self._session(), extra_meta=stamp,
                                             **self._kw())
        return self._crowd(res)

    async def rerun(self, personas, out_path, crowd_id: str, seed: int) -> dict:
        from ecosim.simulation import baseline, orchestrator
        sess = baseline.identity(self.store, model=self.model, prompt_commit=self.prompt_commit, seed=self.cfg.seed,
                                 session_kwargs=self._session())["session"]
        res = await orchestrator.run_crowd(self.store, {"A": None}, personas, crowd_id=crowd_id, out_path=out_path,
                                           seed=seed, session_kwargs=sess, **self._kw())
        return self._crowd(res)

    async def compare(self, edit_name: str, baseline_path, out_path, n_pairs: int) -> dict:
        from ecosim.simulation import baseline
        s = await baseline.compare_edit(self.store, self._edits[edit_name], baseline_path, out_path=out_path,
                                        n_pairs=n_pairs, **self._kw())
        d = s.to_dict()
        d["failed"] = len(s.failed)
        d["failures"] = s.failed[:5]
        d.pop("fork_steps", None)
        return d


# ---------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class CompareOutcome:
    status: str            # complete | refused | budget_stop | incomplete
    message: str
    stages: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    plan: Optional[Plan] = None
    report_md: Optional[str] = None
    report_json: Optional[str] = None


class _CompareRun(test2._Run):
    """``test2._Run`` for an arbitrary store and edit list: the stage files, markers, invocation log, spend files and
    the pilot-then-fixed edit stage are inherited; what names the Test 2 configuration is replaced."""

    def __init__(self, cfg: CompareConfig, backend, *, log: Callable[[str], None], meter=None):
        self.cfg, self.backend, self.log, self.meter = cfg, backend, log, meter
        self.dir = Path(cfg.out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.baseline_path = self.dir / "baseline.jsonl"
        self.commit = _git("rev-parse", "HEAD")
        self.dev = False
        self.freeze: Optional[dict] = None
        self.files_spent_at_start = run_spent(self.dir)
        self.personas: list = []
        self.edit_names: list = []
        self.ident: dict = {}
        from ecosim.simulation import episode_logger
        self._read = episode_logger.read_jsonl

    # -- stages of this configuration ---------------------------------------------------------------------
    def stages(self) -> list:
        """(stage, sessions at the cap, from_scratch) in run order."""
        out = [("baseline", self.cfg.pairs, True)]
        out += [(f"edit:{e}", self.cfg.edit_cap, False) for e in self.edit_names]
        if self.cfg.noise_check:
            out.append(("noise-check", self.cfg.n_noise, True))
        return out

    def stage_files(self) -> dict:
        return {s: {"records": len(self.records(s)), "done": self.done(s) is not None} for s, *_ in self.stages()}

    def dev_stages(self) -> list:
        return [s for s, *_ in self.stages() if (self.done(s) or {}).get("dev") or (self.incomplete(s) or {}).get("dev")]

    # -- identity: what a resume must match ---------------------------------------------------------------
    def check_identity(self) -> None:
        """``run.json`` holds what the first invocation ran under. A resume under anything else is refused: the
        stages on disk would otherwise be mixed with sessions made under other settings. Listing a NEW edit is
        allowed (it becomes a new stage); changing a listed edit's file is not."""
        now = {"store": self.ident["store"], "store_fingerprint": self.ident["store_fingerprint"],
               "goals_sha256": self.ident["goals_sha256"], "seed": self.cfg.seed, "pairs": self.cfg.pairs,
               "entry": self.cfg.entry, "model": self.backend.model, "prompt_commit": self.backend.prompt_commit}
        edits = self.backend.edits()
        p = self.dir / RUN_FILE
        old = json.loads(p.read_text()) if p.exists() else None
        if old is not None:
            diffs = [f"{k}: this directory was started with {old.get(k)!r}, now {v!r}" for k, v in now.items()
                     if old.get(k) != v]
            diffs += [f"edit {n!r}: its file changed since this directory first ran it"
                      for n, h in edits.items() if (old.get("edits") or {}).get(n, h) != h]
            if diffs:
                raise CompareError("this output directory holds a run made under other settings; refusing to mix "
                                   "them (use a new --out, or restore what changed): " + "; ".join(diffs))
        _atomic(p, {**now, "edits": {**((old or {}).get("edits") or {}), **edits}})

    def check_baseline_identity(self) -> None:
        m = self.meta()
        if m is None:
            return
        if m.get("persona_ids") != self.sampled_ids():
            raise CompareError("the baseline's persona list differs from the personas this command samples (seed, "
                               "--pairs or the goals changed); refusing to continue")
        if m.get("goals_sha256") != self.ident["goals_sha256"] or m.get("persona_seed") != self.cfg.seed:
            raise CompareError("the baseline was recorded under another goals file or persona seed; refusing to "
                               "continue: every stage must use the baseline's personas")

    # -- budget ---------------------------------------------------------------------------------------------
    def available(self) -> float:
        left = self.cfg.max_usd - run_spent(self.dir)
        if self.meter is not None:
            left = min(left, float(self.meter.totals()[self.cfg.allocation]["remaining"]))
        return left

    def budget_note(self) -> str:
        spent = run_spent(self.dir)
        s = f"--max-usd ${self.cfg.max_usd:.2f}, of which this output directory has spent ${spent:.4f}"
        b = _balance(self.meter, self.cfg.allocation)
        if self.cfg.allocation in ALLOCATIONS:
            s += (f"; charged to the pre-registered allocation {self.cfg.allocation!r} "
                  f"(${ALLOCATIONS[self.cfg.allocation]:.2f} cap"
                  + (f", ${b['spent']:.4f} spent in the ledger" if b and b.get("spent") is not None else "") + ")")
        else:
            s += (f"; charged to {self.cfg.allocation!r}, which is outside the pre-registered $"
                  f"{sum(ALLOCATIONS.values()):.2f} budget and capped by --max-usd only")
        return s + "."

    def gpu_rate(self) -> float:
        return (self.meter.prices if self.meter is not None else Prices.from_env()).gpu_usd_per_second()

    def stage_worst(self, stage: str, cap: int) -> tuple:
        """(sessions still to run, worst-case dollars, basis). Worst case: every remaining session at the step cap,
        an edited re-run costing as much as a from-scratch session; once the baseline is finished, the ledger's
        measured GPU dollars per baseline session instead of the planning figure."""
        n = max(0, cap - len(self.records(stage)))
        per, _steps = self.measured()
        if per is not None:
            return n, n * per, f"measured ${per:.5f} of GPU time per baseline session (the spend ledger)"
        w = worst_step_usd(self.cfg, self.meter.prices if self.meter is not None else None)
        return n, n * STEP_CAP * w, (f"{STEP_CAP} steps per session (the step cap), 1 call per step, ${w:.6f} per "
                                     "step (the largest of the planning figure, token prices and measured GPU time)")

    def plan(self) -> Plan:
        rows = []
        for stage, cap, scratch in self.stages():
            if self.done(stage):
                continue
            n, usd, basis = self.stage_worst(stage, cap)
            exp = n * STEP_CAP * GPU_USD_PER_STEP * (1.0 if scratch else EXPECTED_REUSE)
            rows.append(PlanRow(stage, n, n * STEP_CAP, usd, min(exp, usd), n * STEP_CAP / CALLS_PER_MINUTE, basis))
        return Plan(rows, (COLD_START_S + IDLE_TAIL_S) * self.gpu_rate(), self.available(), self.budget_note(),
                    self.gpu_rate())

    # -- stages ---------------------------------------------------------------------------------------------
    async def stage_baseline(self) -> dict:
        stamp = {"goals_sha256": self.ident["goals_sha256"], "persona_seed": self.cfg.seed}
        res = await self.backend.record_baseline(self.personas, self.baseline_path, BASELINE_CROWD, stamp=stamp)
        self.check_baseline_identity()
        self._need(res, "baseline")
        recs = self.records("baseline")
        usd, calls = _usd_of(recs)
        return self._need_complete("baseline", recs, self.sampled_ids(), res,
                                   {"errors": sum(1 for r in recs if r["outcome"]["end"] == "error"), "usd": usd,
                                    "calls": calls})

    async def stage_one_edit(self, name: str) -> dict:
        """The inherited pilot-then-fixed stage (direction-blind pilot, then the rest). When the baseline crowd is
        smaller than the count the pilot asks for, the stage is complete at what there is, and says so."""
        try:
            return await self.stage_edit(name, "defect")
        except _Stop as e:
            s = e.summary or {}
            if s.get("short") and "target" in s and not s.get("failed_ids"):
                note = (f"the blinded pilot asked for {s['target']} pairs but the baseline crowd supplies "
                        f"{s.get('n_pairs')} (--pairs {self.cfg.pairs}): underpowered for a 10-point difference")
                return {**s, "capped_by_pairs": True, "note": note}
            raise

    async def stage_noise(self) -> dict:
        return await self.stage_rerun("noise-check", NOISE_CROWD, self.cfg.n_noise, self.cfg.seed + 1)


def _refuse(checks: list, name: str, detail: str):
    checks.append({"check": name, "ok": False, "detail": detail})
    raise CompareError(f"{name}: {detail}")


async def _run_checks(run: _CompareRun, checks: list, log: Callable[[str], None]) -> Plan:
    """Every check before spending, in order. Raises ``CompareError`` on the first failure; returns the plan."""
    cfg, be = run.cfg, run.backend
    ok = lambda name, detail: checks.append({"check": name, "ok": True, "detail": detail})

    if is_url(cfg.store):
        _refuse(checks, "local store", f"{cfg.store!r} is a URL. This command only runs local store directories "
                                       "(a mock store or a local copy) and never touches a live store")
    if not Path(cfg.store).is_dir():
        _refuse(checks, "local store", f"{cfg.store!r} is not a directory")
    ok("local store", f"{cfg.store} is a local directory")
    if not cfg.edits:
        _refuse(checks, "edits", "no --edit file was given: there is nothing to compare")
    if cfg.pairs < 1 or cfg.max_usd <= 0:
        _refuse(checks, "arguments", "--pairs must be at least 1 and --max-usd above 0")
    try:
        check_allocation(cfg.allocation)
        be.load()
    except CompareError as e:
        _refuse(checks, "arguments", str(e))
    run.edit_names = list(be.edits())
    bad = [n for n in run.edit_names if not _NAME_RE.match(n)]
    if bad:
        _refuse(checks, "edits", f"edit name {bad[0]!r} must be letters, digits, '.', '_' or '-' (it names files)")
    problems = be.store_problems()
    if problems:
        _refuse(checks, "store", f"the store does not validate ({len(problems)} problems; first: {problems[0]})")
    ok("store", "the store validates")
    try:
        run.personas = sample(cfg.pairs, cfg.seed, be.goals())
    except CompareError as e:
        _refuse(checks, "store", str(e))
    run.ident = be.identity()

    try:
        freeze = be.prompt_freeze(cfg.dev)
    except Test2Error as e:
        _refuse(checks, "prompt", str(e))
    run.freeze = freeze
    run.dev = freeze.get("state") == "dev"
    ok("prompt", "matches docs/frozen_prompt.json (content hash " + str(freeze.get("content_hash"))[:16] + ")"
       if not run.dev else "NOT frozen: a dev run (--dev), labelled in the log and the report")
    try:
        run.check_identity()
        run.check_baseline_identity()
    except CompareError as e:
        _refuse(checks, "resume", str(e))
    ok("resume", "the output directory matches these settings")

    for name in run.edit_names:
        if run.done(f"edit:{name}"):
            ok(f"edit {name}", "its stage is finished (same file); not checked again")
            continue
        r = await be.edit_check(name)
        if r["problems"]:
            _refuse(checks, f"edit {name}", "refused by the edit guard (an edit must be visible to humans, add no "
                    f"hidden text and invent no facts): {'; '.join(r['problems'][:3])}")
        if not r["changed"]:
            _refuse(checks, f"edit {name}", "the edit does not change anything the page reader sees on any page it "
                    "applies to, so no simulated shopper could be exposed to it (a purely visual change is "
                    "invisible to the reader)")
        ok(f"edit {name}", f"passes the edit guard and changes {r['changed']} element(s) or section(s) of the page")

    plan = run.plan()
    log(plan.render())
    if not plan.fits:
        per = max((r.usd_worst / r.sessions for r in plan.rows if r.sessions), default=0.0)
        hint = ""
        if not run.done("baseline") and per > 0:
            scale = (plan.available - plan.overhead_usd) / max(plan.worst - plan.overhead_usd, 1e-12)
            hint = f" or lower --pairs to about {max(0, math.floor(cfg.pairs * scale))}"
        _refuse(checks, "budget", f"the worst case of what is still to run is ${plan.worst:.2f}, above the "
                f"${plan.available:.2f} available ({run.budget_note()}) Raise --max-usd to at least "
                f"${plan.worst + run_spent(run.dir):.2f}{hint}")
    ok("budget", f"worst case ${plan.worst:.2f} fits the ${plan.available:.2f} available")
    return plan


async def run_compare(cfg: CompareConfig, backend, *, meter=None, log: Callable[[str], None] = print
                      ) -> CompareOutcome:
    """Run (or continue) one comparison. See the module docstring. Never raises for a refusal: the outcome's status
    is ``refused`` and its message says why. An exception from a stage (a crash, Ctrl-C) propagates after the
    invocation's ``end`` line is logged; running the same command again continues from the files on disk."""
    run = _CompareRun(cfg, backend, log=log, meter=meter)
    prior = read_run_log(run.dir)
    inv = 1 + max([e.get("invocation", 0) for e in prior], default=0)
    run.log_event("start", invocation=inv, argv=sys.argv, commit=run.commit, dirty_code=_dirty_code(),
                  args={k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
                  balance_before=_balance(meter, cfg.allocation), run_spent_before=run_spent(run.dir))
    checks: list = []
    results: list = []
    out = CompareOutcome("refused", "", results, checks)
    state = {"status": None, "message": ""}
    from ecosim.simulation import orchestrator

    def end(status: str, message: str) -> None:
        run.log_event("end", invocation=inv, status=status, message=message, checks=checks,
                      prompt_freeze=run.freeze, dev=run.dev, model=getattr(backend, "model", None),
                      prompt_commit=getattr(backend, "prompt_commit", None),
                      balance_after=_balance(meter, cfg.allocation), run_spent_after=run_spent(run.dir),
                      stage_files=run.stage_files())

    try:
        out.plan = await _run_checks(run, checks, log)
    except CompareError as e:
        out.message = str(e)
        _atomic(run.dir / CHECKS_FILE, {"time": _now(), "invocation": inv, "checks": checks})
        end("refused", out.message)
        return out
    # the stage files as this invocation found them: a stage that shrank since the last snapshot was re-drawn
    run.log_event("stages", invocation=inv, stage_files=run.stage_files())

    async def do(stage: str, cap: int, fn) -> bool:
        """Run one stage unless it is finished. False: the run must stop."""
        if run.done(stage):
            results.append(StageResult(stage, "cached", "finished earlier; not re-run", run.done(stage)))
            return True
        n, worst, basis = run.stage_worst(stage, cap)
        left = run.available()
        if worst > left + 1e-9:
            msg = (f"stopped before {stage}: its worst case is ${worst:.2f} ({n} sessions; {basis}) and only "
                   f"${left:.2f} is left of --max-usd ${cfg.max_usd:.2f}. Nothing of this stage ran. Re-run with a "
                   f"higher --max-usd (at least ${worst + run_spent(run.dir):.2f}) to continue")
            results.append(StageResult(stage, "budget_stop", msg))
            state.update(status="budget_stop", message=msg)
            return False
        dev = {"dev": True} if run.dev or (run.incomplete(stage) or {}).get("dev") else {}
        if run.dev:
            run.mark_incomplete(stage, "started in a dev run (no frozen prompt) and not finished", dev)
        log(f"[compare] {stage}: starting" + (" (dev)" if dev else ""))
        t0, before = time.monotonic(), run.spent()
        try:
            summary = await fn()
        except (_Stop, BudgetExceeded) as e:
            after = run.spent()
            run.add_spend(stage, None if before is None or after is None else after - before)
            reason = getattr(e, "why", None) or str(e)
            msg = f"{reason}: stage {stage} is incomplete (its records stay; running the command again continues it)"
            run.mark_incomplete(stage, reason, {**(getattr(e, "summary", None) or {}), **dev})
            results.append(StageResult(stage, "incomplete", msg, getattr(e, "summary", {})))
            state.update(status="incomplete", message=msg)
            return False
        except BaseException:
            after = run.spent()
            run.add_spend(stage, None if before is None or after is None else after - before)
            raise
        after = run.spent()
        gpu = run.add_spend(stage, None if before is None or after is None else after - before)
        summary.update(commit=run.commit, finished=_now(), wall_seconds_stage=round(time.monotonic() - t0, 1),
                       gpu_usd=gpu if run.stage_gpu_usd(stage) is not None else None, **dev)
        run.finish(stage, summary)
        results.append(StageResult(stage, "complete", summary.get("note") or "", summary))
        log(f"[compare] {stage}: complete ({summary.get('n_pairs', summary.get('sessions'))} pairs/sessions)")
        return True

    todo = [s for s, *_ in run.stages() if not run.done(s)]
    t_before = run.spent()
    try:
        # one GPU clock for the whole invocation: the server bills between stages too (edit guards, page replays)
        with orchestrator.gpu_clock(meter if todo else None, cfg.allocation, None):
            if todo:
                ids = await asyncio.to_thread(backend.endpoint_models)
                if backend.model not in ids:
                    _refuse(checks, "endpoint", f"the endpoint serves {ids!r}, not the expected model "
                                                f"{backend.model!r}")
                checks.append({"check": "endpoint", "ok": True, "detail": f"answers and serves {backend.model}"})
            _atomic(run.dir / CHECKS_FILE, {"time": _now(), "invocation": inv, "checks": checks,
                                            "plan": out.plan.to_dict()})
            ok = await do("baseline", cfg.pairs, run.stage_baseline)
            for name in run.edit_names:
                if not ok:
                    break
                ok = await do(f"edit:{name}", cfg.edit_cap, lambda name=name: run.stage_one_edit(name))
            if ok and cfg.noise_check:
                ok = await do("noise-check", cfg.n_noise, run.stage_noise)
    except CompareError as e:
        out.message = str(e)
        _atomic(run.dir / CHECKS_FILE, {"time": _now(), "invocation": inv, "checks": checks})
        _book_overhead(run, t_before)
        end("refused", out.message)
        return out
    except BaseException as e:
        _book_overhead(run, t_before)
        end("crashed", f"{type(e).__name__}: {str(e)[:300]}")
        raise
    _book_overhead(run, t_before)

    if state["status"] is None:
        state.update(status="complete", message="every stage finished")
    out.status, out.message = state["status"], state["message"]
    end(out.status, out.message)
    out.report_md, out.report_json = write_report(run, results, out.status, out.message)
    log(f"[compare] report written: {out.report_md}")
    return out


def _book_overhead(run: _CompareRun, before: Optional[float]) -> None:
    """GPU dollars this invocation charged outside any stage (the endpoint check's cold start, edit guards and gaps
    between stages) go to ``overhead.spend.json``, so the spend files add up to the ledger's bill for the run."""
    after = run.spent()
    if before is None or after is None:
        return
    staged = run_spent(run.dir) - run.files_spent_at_start
    run.add_spend("overhead", max(0.0, after - before - staged))


# ---------------------------------------------------------------------------------------------------------------
# scoring and the report
# ---------------------------------------------------------------------------------------------------------------

_A = {"crowd_id": BASELINE_CROWD, "page_version": "A"}
_B = {"crowd_id": BASELINE_CROWD, "page_version": "B"}
_N = {"crowd_id": NOISE_CROWD, "page_version": "A"}


def _clean(x: Any) -> Any:
    """JSON-safe: NaN and infinities become None, tuples lists."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _tick(s: Any, limit: int = 80) -> str:
    """A data-derived string for the report: in backticks, so it is shown as data and never read as prose."""
    return "`" + str(s).replace("`", "'").replace("\n", " ")[:limit] + "`"


def _pts(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f} points"


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _ci(ci) -> str:
    return "n/a" if not ci else f"{ci[0] * 100:+.1f} to {ci[1] * 100:+.1f} points"


def _effect_line(e: dict) -> str:
    return (f"original {_pct(e['rate_a'])}, edited {_pct(e['rate_b'])}, difference (edited minus original) "
            f"{_pts(e['diff'])}, 95% interval {_ci(e['ci'])}, {e['n']} pairs ({e['n01']} only on the edited page, "
            f"{e['n10']} only on the original), exact McNemar two-sided p = {e['p_two_sided']:.4f}")


def score_edits(run: _CompareRun) -> dict:
    """Per listed edit: ``scorer.compare`` on exactly the personas its finished stage attempted. The verdict is on
    the first-step rate, two-sided exact McNemar at 0.05 with Holm's correction over the edits scored in this
    report. Add-to-cart is reported with the same test, unadjusted, as a secondary outcome."""
    base = run.records("baseline")
    out: dict = {}
    for name in run.edit_names:
        d = run.done(f"edit:{name}")
        if not d:
            out[name] = {"scored": False, "verdict": {"key": "not_scored", "text": verdict_text("not_scored")},
                         "stage": run.incomplete(f"edit:{name}")}
            continue
        c = scorer.compare(base + run.records(f"edit:{name}"), _A, _B, edit=name, n_boot=run.cfg.n_boot,
                           attempted=d["persona_ids"]).to_dict()
        out[name] = {"scored": True, "first_step": c["primary"], "add_to_cart": c["secondary"]["add_to_cart"],
                     "exposure": {**c["exposure"], **run.exposure(name, d)}, "exposed_only": c["exposed_only"],
                     "pairing": c["pairing"], "unusable": bool(c["pairing"]["unusable"]),
                     "sample": {k: d.get(k) for k in ("n_pairs", "pilot_pairs", "target", "sample_size", "note",
                                                      "capped_by_pairs", "baseline_errors")}}
    usable = [n for n, r in out.items() if r["scored"] and not r["unusable"]]
    rejected = dict(zip(usable, stats.holm([out[n]["first_step"]["p_two_sided"] for n in usable], ALPHA)))
    for n, r in out.items():
        if not r["scored"]:
            continue
        if r["unusable"]:
            r["verdict"] = {"key": "unusable", "text": verdict_text("unusable")}
            r["add_to_cart_finding"] = {"key": "unusable", "text": verdict_text("unusable")}
            continue
        fs, atc = r["first_step"], r["add_to_cart"]
        k = verdict_key(fs["diff"], fs["p_two_sided"], rejected[n])
        r["verdict"] = {"key": k, "text": verdict_text(k, "first_step"), "holm_family": len(usable), "alpha": ALPHA}
        k2 = verdict_key(atc["diff"], atc["p_two_sided"], atc["p_two_sided"] <= ALPHA)
        r["add_to_cart_finding"] = {"key": k2, "text": verdict_text(k2, "add_to_cart"), "note": SECONDARY_NOTE}
    return out


def score_noise(run: _CompareRun) -> dict:
    """The identical page run twice (same personas, other seeds): the paired difference and how many shoppers
    changed outcome. ``state``: ``not_run`` | ``incomplete`` | ``done``."""
    if not run.cfg.noise_check and not run.done("noise-check"):
        return {"state": "not_run", "text": NOISE_SKIPPED}
    d = run.done("noise-check")
    if not d:
        return {"state": "incomplete", "text": NOISE_INCOMPLETE, "stage": run.incomplete("noise-check")}
    recs = run.records("baseline") + run.records("noise-check")
    res = {"state": "done", "text": NOISE_EXPLAIN, "pairs_requested": len(d["persona_ids"])}
    for o in ("first_step", "add_to_cart"):
        ps = scorer.pairs(recs, _A, _N, o, match="persona", attempted=d["persona_ids"])
        res[o] = scorer.effect(ps.pairs, o, 0.95, run.cfg.n_boot).to_dict()
        res["unusable"] = bool(ps.unusable)
        res["pairing"] = ps.counts()
    res["differs"] = (not res["unusable"]) and res["first_step"]["p_two_sided"] < ALPHA
    return res


def section_reach(records: list, top: int = 12) -> list:
    """Where the sessions of one page version were: per section, how many sessions were in it at some step and how
    many left from it. Headings come from the sessions' own scroll targets."""
    heading, page, reach, left = {}, {}, {}, {}
    for r in records:
        seen = set()
        for s in r.get("steps", []):
            t = s.get("target") or {}
            if t.get("role") == "section" and t.get("id") and t.get("text"):
                heading.setdefault(t["id"], t["text"])
            sec = s.get("section")
            if sec:
                seen.add(sec)
                page.setdefault(sec, s.get("url"))
        for sec in seen:
            reach[sec] = reach.get(sec, 0) + 1
        o = r.get("outcome") or {}
        if o.get("end") == "leave":
            k = o.get("section") or "(none)"
            left[k] = left.get(k, 0) + 1
    n = len(records)
    rows = [{"section": k, "heading": heading.get(k), "page": page.get(k), "sessions_reached": reach.get(k, 0),
             "share_reached": (reach.get(k, 0) / n) if n else None, "left_here": left.get(k, 0)}
            for k in sorted(set(reach) | set(left), key=lambda k: (-reach.get(k, 0), -left.get(k, 0), k))]
    return rows[:top]


def rung0_statement(cfg: CompareConfig) -> dict:
    p = Path(cfg.rung0_path) if cfg.rung0_path else REPO / RUNG0_PATH
    if not p.is_file():
        return {"present": False, "overall": None, "text": RUNG0_MISSING}
    try:
        overall = str(json.loads(p.read_text())["overall"])
    except (OSError, ValueError, KeyError, TypeError):
        return {"present": True, "overall": None, "text": RUNG0_UNREADABLE}
    return {"present": True, "overall": overall, "text": RUNG0_PRESENT.format(overall=overall.replace("`", "'"))}


def cost_table(run: _CompareRun) -> dict:
    rate = run.gpu_rate()
    rows = []
    for stage in [s for s, *_ in run.stages()] + ["overhead"]:
        recs = run.records(stage) if stage != "overhead" else []
        usd, calls = _usd_of(recs)
        gpu = run.stage_gpu_usd(stage)
        rows.append({"stage": stage, "sessions": len(recs), "calls": calls, "token_priced_usd": usd, "gpu_usd": gpu,
                     "gpu_seconds": None if gpu is None else gpu / rate,
                     "wall_seconds": (run.done(stage) or {}).get("wall_seconds_stage")})
    total = run_spent(run.dir)
    return {"rows": rows, "gpu_usd_total": total, "gpu_seconds_total": total / rate, "gpu_usd_per_second": rate,
            "max_usd": run.cfg.max_usd, "allocation": run.cfg.allocation, "metered": run.meter is not None}


def build_report(run: _CompareRun, results: list, status: str, message: str) -> dict:
    cfg = run.cfg
    events = read_run_log(run.dir)
    base = run.records("baseline")
    recs = list(base)
    for s, *_ in run.stages():
        if s != "baseline":
            recs += run.records(s)
    fun = {k: v.to_dict() for k, v in scorer.funnel(recs, baseline_crowd=BASELINE_CROWD).items()} if recs else {}
    groups: dict = {}
    for r in recs:
        lab = scorer._label(r) if r.get("crowd_id") == BASELINE_CROWD else f"{r.get('crowd_id')} ({scorer._label(r)})"
        groups.setdefault(lab, []).append(r)
    ident = json.loads((run.dir / RUN_FILE).read_text()) if (run.dir / RUN_FILE).exists() else {}
    prov = {"commit": run.commit, "dirty_code": _dirty_code(), "model": getattr(run.backend, "model", None),
            "prompt_commit": getattr(run.backend, "prompt_commit", None), "prompt_freeze": run.freeze,
            "models_in_records": sorted({str(r.get("model")) for r in recs}),
            "prompt_commits_in_records": sorted({str(r.get("prompt_commit")) for r in recs}),
            "store": ident.get("store"), "store_fingerprint": ident.get("store_fingerprint"),
            "goals_sha256": ident.get("goals_sha256"), "entry": cfg.entry, "edits": ident.get("edits"),
            "seeds": {"persona_sample": cfg.seed, "sessions": cfg.seed, "noise_check": cfg.seed + 1,
                      "per_shopper": "orchestrator.pair_seed(store, persona index, seed): the same on both pages"},
            "stage_commits": {s: (run.done(s) or {}).get("commit") for s, *_ in run.stages()},
            "dev_stages": run.dev_stages()}
    return _clean({
        "title": "Simulated comparison", "label": LABEL, "status": status, "message": message,
        "not_shown": NOT_SHOWN, "rung0": rung0_statement(cfg), "dev": bool(prov["dev_stages"]),
        "edits": score_edits(run) if run.done("baseline") else
        {n: {"scored": False, "verdict": {"key": "not_scored", "text": verdict_text("not_scored")}}
         for n in run.edit_names},
        "noise_check": score_noise(run), "funnel": fun,
        "sections": {k: section_reach(v) for k, v in sorted(groups.items())},
        "stages": {s: {"done": run.done(s), "incomplete": run.incomplete(s)} for s, *_ in run.stages()},
        "stage_states": {r.stage: {"status": r.status, "message": r.message} for r in results},
        "cost": cost_table(run), "provenance": prov, "invocations": events,
        "redrawn_stages": redrawn_stages(events)})


def render_report(rep: dict) -> str:
    """Markdown from ``build_report``'s dict. Prose is this file's constants; data-derived strings are in backticks."""
    L = [f"# {rep['title']}", "", f"**{LABEL}**", "", f"Run status: **{rep['status']}**. {rep['message']}", ""]
    if rep["dev"]:
        L += [f"**{DEV_LABEL}:** " + ", ".join(_tick(s) for s in rep["provenance"]["dev_stages"]) + ".", ""]
    noise = rep["noise_check"]
    L += ["## Verdicts", "",
          "Each verdict is about the first-step rate (the share of simulated shoppers who took a first purchase "
          "step: add to cart, choosing a product option, or a buy or checkout control), tested with a two-sided "
          f"exact McNemar test at {ALPHA} with Holm's correction across the edits scored here.", ""]
    for name, r in rep["edits"].items():
        L += [f"### Edit {_tick(name)}", "", f"**{r['verdict']['text']}**", ""]
        if not r.get("scored"):
            why = (r.get("stage") or {}).get("why")
            if why:
                L += [f"Stage state: {_tick(why, 300)}.", ""]
            continue
        if noise.get("differs"):
            L += [NOISE_DIFFERS, ""]
        L += [f"- First-step rate: {_effect_line(r['first_step'])}. {scorer.CI_LABEL}.",
              f"- Add-to-cart rate ({SECONDARY_NOTE}): {_effect_line(r['add_to_cart'])}. "
              f"{r['add_to_cart_finding']['text']}"]
        x = r["exposure"]
        L.append(f"- Exposure: of {x['b_sessions_paired']} scored edited sessions, {x['b_exposed']} had the change in "
                 f"view at some step and {x['b_never_exposed']} never did (those keep their original-page session).")
        if r["exposed_only"]:
            L.append(f"- Exposed-only effect on the first-step rate. {EXPOSED_NOTE} {_effect_line(r['exposed_only'])}.")
        if noise["state"] == "done":
            L.append(f"- Against the noise check: this edit's first-step difference is "
                     f"{_pts(r['first_step']['diff'])}; two runs of the identical page differed by "
                     f"{_pts(noise['first_step']['diff'])} (95% interval {_ci(noise['first_step']['ci'])}).")
        s = r["sample"]
        L.append(f"- Sample: {s.get('n_pairs')} pairs run; the direction-blind pilot of {s.get('pilot_pairs')} pairs "
                 f"set the count to {s.get('target')}." + (f" Note: {_tick(s['note'], 300)}." if s.get("note") else ""))
        p = r["pairing"]
        L += [f"- Pairing: {p['pairs']} pairs scored; {p['excluded_error_pairs']} dropped because a side ended in an "
              f"error; original-page errors among the shoppers attempted: {p['attempted_errors_a']}.", ""]
    L += ["## Noise check", "", noise["text"], ""]
    if noise["state"] == "done":
        if noise.get("differs"):
            L += [NOISE_DIFFERS, ""]
        for o in ("first_step", "add_to_cart"):
            e = noise[o]
            L.append(f"- {scorer.OUTCOME_WORDS[o]} rate, identical page twice: first run {_pct(e['rate_a'])}, second "
                     f"run {_pct(e['rate_b'])}, difference {_pts(e['diff'])}, 95% interval {_ci(e['ci'])}; "
                     f"{_pct(e['discordance'])} of the {e['n']} shoppers changed outcome between the runs; two-sided "
                     f"exact p = {e['p_two_sided']:.4f}.")
        L.append("")
    L += ["## Funnel by page version", "",
          "All sessions, errors included, so these rates can differ from the paired rates above (a comparison counts "
          "only matched pairs, and an edit's row covers only the shoppers run for it).", "",
          "| Version | Sessions | First step | Add to cart | Reached checkout | Left | Step cap | Errors | Mean steps |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, f in rep["funnel"].items():
        n = f["sessions"] or 1
        L.append(f"| {_tick(k)} | {f['sessions']} | {_pct(f['first_step_rate'])} | {_pct(f['add_to_cart_rate'])} | "
                 f"{_pct(f['reached_checkout_rate'])} | {_pct(f['leave_rate'])} | "
                 f"{_pct(f['endings']['step_cap'] / n)} | {_pct(f['error_share'])} | "
                 + ("n/a" if f["mean_steps"] is None else f"{f['mean_steps']:.1f}") + " |")
    L += ["", "### By section: where simulated shoppers were, and where they left", ""]
    for k, rows in rep["sections"].items():
        L += [f"Version {_tick(k)}:", "", "| Section | Page | Sessions that were in it | Share | Left from it |",
              "|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {_tick(r['heading'] or r['section'])} | {_tick(r['page'])} | {r['sessions_reached']} | "
                     f"{_pct(r['share_reached'])} | {r['left_here']} |")
        L.append("")
    c = rep["cost"]
    L += ["## Cost and GPU time", "",
          f"Charged to allocation {_tick(c['allocation'])} at ${c['gpu_usd_per_second']:.6f} per GPU second; limit "
          f"for this output directory ${c['max_usd']:.2f}. Total so far: **${c['gpu_usd_total']:.4f}** "
          f"({c['gpu_seconds_total']:.0f} GPU seconds)."
          + ("" if c["metered"] else " No spend meter was attached to this run, so GPU dollars were not recorded."),
          "", "| Stage | Sessions on disk | Model calls | GPU dollars (ledger) | GPU seconds | Token-priced dollars |",
          "|---|---|---|---|---|---|"]
    for r in c["rows"]:
        g = "n/a" if r["gpu_usd"] is None else f"${r['gpu_usd']:.4f}"
        gs = "n/a" if r["gpu_seconds"] is None else f"{r['gpu_seconds']:.0f}"
        L.append(f"| {_tick(r['stage'])} | {r['sessions']} | {r['calls']} | {g} | {gs} | ${r['token_priced_usd']:.4f} |")
    L += ["", "The overhead row is GPU time outside any stage (the endpoint check and its cold start, edit guards, "
          "gaps between stages). The server keeps billing after the run until it is stopped.", "",
          NOT_SHOWN_HEADING, "", NOT_SHOWN, "", rep["rung0"]["text"], ""]
    p = rep["provenance"]
    fz = p.get("prompt_freeze") or {}
    L += ["## Provenance", "",
          f"- Code commit {_tick(p['commit'])}" + (" (code dirty)" if p["dirty_code"] else "") + f"; model "
          f"{_tick(p['model'])}; prompt commit {_tick(p['prompt_commit'])}; prompt "
          + (f"frozen, content hash {_tick(str(fz.get('content_hash'))[:16])}" if fz.get("state") == "frozen"
             else "NOT frozen (dev)") + ".",
          f"- In the session records: models {_tick(', '.join(p['models_in_records']))}; prompt commits "
          f"{_tick(', '.join(p['prompt_commits_in_records']))}.",
          f"- Store {_tick(p['store'])}, fingerprint {_tick(p['store_fingerprint'])}; goals file "
          f"{_tick(p['goals_sha256'])}; entry page {_tick(p['entry'])}.",
          "- Edits: " + "; ".join(f"{_tick(n)} {_tick(h)}" for n, h in (p["edits"] or {}).items()) + ".",
          f"- Seeds: persona sample {p['seeds']['persona_sample']}, sessions {p['seeds']['sessions']}, noise check "
          f"{p['seeds']['noise_check']}; each shopper has the same seed on both pages.", "",
          "### Invocations (run_log.jsonl, append-only)", "",
          "| # | Time (UTC) | Commit | Result | Spent before | Spent after |", "|---|---|---|---|---|---|"]
    ends = {e.get("invocation"): e for e in rep["invocations"] if e.get("event") == "end"}
    for st in [e for e in rep["invocations"] if e.get("event") == "start"]:
        en = ends.get(st["invocation"]) or {}
        f = lambda v: "n/a" if v is None else f"${v:.4f}"
        L.append(f"| {st['invocation']} | {st['time']} | {_tick(str(st.get('commit'))[:10])} | "
                 f"{_tick(en.get('status', 'no end logged (killed or crashed)'))} | "
                 f"{f(st.get('run_spent_before'))} | {f(en.get('run_spent_after'))} |")
    L.append("")
    if rep["redrawn_stages"]:
        L += ["**RE-DRAWN STAGES (files were deleted and the stage drawn again):** "
              + ", ".join(_tick(x["stage"]) for x in rep["redrawn_stages"]) + ".", ""]
    L += ["---", f"{LABEL}.", ""]
    return "\n".join(L)


def write_report(run: _CompareRun, results: list, status: str, message: str) -> tuple:
    rep = build_report(run, results, status, message)
    md = render_report(rep)
    assert_conservative(md)
    for must in (LABEL, NOT_SHOWN_HEADING, NOT_SHOWN):
        if must not in md:
            raise ClaimRefused("the report lost its mandatory label or its limits block; not written")
    mdp, jp = run.dir / "report.md", run.dir / "report.json"
    mdp.write_text(md)
    jp.write_text(json.dumps(rep, indent=2, default=str, allow_nan=False) + "\n")
    return str(mdp), str(jp)
