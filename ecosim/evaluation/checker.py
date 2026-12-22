"""Checker tier (micro-phase 3.5; pre-registration section 5, gate G5 = decision 0017). DESCRIPTIVE ONLY.

A stronger model (Qwen4-35B-A3B) re-does about 10% of the logged sessions, to see whether the cheap crowd model is
drifting. Nothing here feeds the go/no-go (pre-registration section 5): it reports, it never decides.

    sample = choose_sample(records, frac=0.10, seed=0)
    sc = await check_steps(store, sample, llm=llm, edits={...}, meter=meter)          # teacher-forced
    oc = await check_outcomes(store, sample, llm=llm, edits={...}, model=..., prompt_commit=..., meter=meter)
    report = agreement_report(sc, oc, checker_model=..., crowd_model=...)           # dict; render_markdown(report)
    report = await check(store, records, llm=llm, frac=0.10, mode="steps")           # the plan's check(logs, frac)

CLI (``python -m ecosim.evaluation.checker --help``): takes the sample seed, fraction, mode and pool, runs the check on a
finished Test 2 directory and writes a report that records all four (see ``main``).

Two modes
---------
* **Step agreement (teacher-forced).** Logs keep ``obs_hash`` only, never page text, so the exact observation is
  recovered by re-driving the browser: for each sampled session, open its entry page on the right page version
  (the session's edit, or the unedited store), and for every step ``read`` the page, require ``obs.obs_hash`` to equal
  the logged one, rebuild the prompt exactly as ``run_session`` did (``build_messages`` with the persona, the history
  rebuilt from the replay, the previous step's logged mental state, the logged variant, and the shopper-memory
  ``SeenTracker`` fed every page read so far in the replay, this step's included; ``step_schema`` with the live
  ``can_go_back``), ask the checker, compare, then execute the CROWD's logged action and carry on. The checker never
  steers the page, so each step is an independent paired comparison.
  An ``obs_hash`` mismatch is REPORTED (in ``SessionStepCheck.mismatch``, and in the report) and ends that session's
  check there; the steps before it still count. A step the crowd model itself failed (``action`` null) is excluded and
  counted. Steps copied from a baseline into a forked B session (``forked_from``) are replayed but not sent to the
  checker (``skip_copied=True``): they are the baseline session's own steps, checked once through its A record.
* **Relabelled never-exposed B copies are not sampled.** A B record whose first ``len(steps)`` steps are all copied
  from its baseline session (``forked_from.step >= len(steps)``, no model call of its own) is the A session under
  another label; sampling it would spend a slot on a session the checker sees twice, at zero information. ``check``
  drops them before ``choose_sample`` (``is_relabelled_copy``) and reports how many.
* **One session's exception does not lose the others.** A browser or page error inside one session is collected in
  ``failed`` (session id and error) and the remaining sessions finish; only ``BudgetExceeded`` stops the run.
* **Outcome agreement (free-running).** The session is re-run end to end with the checker (``run_session``), same
  persona, seed, page version and edit, then ``first_step``, ``add_to_cart`` and ``end`` are compared. The crowd ran
  at temperature 0.7 and so did this (``temperature`` argument), so this compares two samplers, not argmax with
  sample; expect it to be noisier than step agreement.

What is compared (step mode)
----------------------------
* metric type: one of the nine pre-registered types. A checker click is ``click_purchase`` iff its target matches a
  facts ``purchase_intent`` entry on that page (the same test the executor applies to the crowd's click).
* exact action: the full ``Action`` (type, target id, value, text) equal. A type mismatch is never an exact match.
* Invalid checker output (schema/parse/legality failure after the client's retry) counts as a disagreement with the
  checker type ``"invalid"``, never as an exclusion (the same rule as Test 1).

Intervals: step-level rates use a session-cluster percentile bootstrap (steps in a session are not independent, so a
plain Wilson interval would be too narrow); session-level rates (outcomes) use Wilson. Both are "simple" intervals,
descriptive only.

Spend: calls go through the supplied ``llm`` with ``meter`` and ``allocation`` (default ``"test2"`` for the library
functions; the command line has no default and must be told), so each call reserves and settles against the meter.
``BudgetExceeded`` stops new work, keeps what finished, and sets ``stopped="budget"``.

The budget is enforced on GPU time (``ecosim/infrastructure/spend.py``). ``check(..., gpu_clock=True)``, which is what
the command line does, holds the meter's GPU clock on the allocation for the whole run, as ``run_crowd`` does: the
ledger is charged wall seconds x the GPU rate, each call's tokens are recorded as zero-dollar rows, and the report's
cost is the GPU figure (the token-priced figure is kept beside it as ``token_usd``, for information). Without the
clock the calls are charged at token prices, which understate the bill; that is for tests and ad-hoc use only.
``cold_start_seconds`` is GPU time already spent before the run (cold start, warm-up): ``check`` charges it once, up
front, via ``meter.charge_gpu_seconds``, whichever modes run. GPU time after the run (idle until the server stops) is
not seen by this module; whoever stops the server charges it. The three windows do not overlap.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from contextlib import AsyncExitStack, ExitStack
from dataclasses import dataclass, field

from ecosim.cognition.mental_state import MentalState, StepOutputError
from ecosim.cognition.prompts import HistoryItem, SeenTracker, build_messages, parse_step, step_schema
from ecosim.config.action_config import CLICK, CLICK_OTHER, CLICK_PURCHASE, LEAVE, Action, IllegalAction, \
    StaleObservation, metric_type, validate
from ecosim.evaluation.scorer import wilson
from ecosim.infrastructure.llm_client import Client, LLMError, LLMOutputError, Usage
from ecosim.infrastructure.spend import ALLOCATIONS, BudgetExceeded, Prices
from ecosim.profile.profile_sampler import Persona

__all__ = ["choose_sample", "check_steps", "check_outcomes", "agreement_report", "render_markdown", "check",
           "cohens_kappa", "CheckerClient", "checker_client_from_env", "SessionStepCheck", "StepCheck", "OutcomeCheck", "DESCRIPTIVE_LABEL"]

DESCRIPTIVE_LABEL = ("Descriptive only (pre-registration section 5): the checker tier reports agreement between the "
                     "crowd model and a stronger model. It cannot override the go/no-go.")
INVALID = "invalid"


# ----------------------------------------------------------------------------------------------------- sampling

def _outcome_key(rec: dict) -> tuple:
    o = rec["outcome"]
    return (o["end"], bool(o["first_step"]))


def _h(seed: int, session_id: str) -> str:
    return hashlib.sha256(f"{seed}|{session_id}".encode()).hexdigest()


def choose_sample(records, frac: float = 0.10, seed: int = 0) -> list[dict]:
    """A deterministic sample of about ``frac`` of the sessions, stratified by page version and outcome.

    Strata are ``(page_version, outcome.end, outcome.first_step)``. The target size is ``round(frac * N)``. Every
    non-empty stratum gets at least one session (so a rare ending such as ``error`` or ``step_cap`` on B is never
    absent); the rest of the target is shared out in proportion to stratum size by largest remainder. The minimum can
    push the total above the target, by at most the number of strata. Inside a stratum sessions are ranked by
    ``sha256(seed|session_id)`` and the first ``n_s`` taken, so the result depends only on the set of session ids and
    the seed, not on file order. The sample is returned in the input's order.
    """
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    recs = list(records)
    if len({r["session_id"] for r in recs}) != len(recs):
        raise ValueError("duplicate session ids")
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in recs:
        strata[(r["page_version"],) + _outcome_key(r)].append(r)
    target = round(frac * len(recs))
    take = {k: 1 for k in strata}
    spare = max(0, target - len(strata))
    if spare:
        quota = {k: spare * len(v) / len(recs) for k, v in strata.items()}
        extra = {k: min(len(strata[k]) - 1, int(q)) for k, q in quota.items()}
        left = spare - sum(extra.values())
        for k in sorted(strata, key=lambda k: (-(quota[k] - int(quota[k])), k)):
            if left <= 0:
                break
            if extra[k] < len(strata[k]) - 1:
                extra[k] += 1
                left -= 1
        for k in strata:
            take[k] += extra[k]
    chosen: set[str] = set()
    for k, members in strata.items():
        for r in sorted(members, key=lambda r: _h(seed, r["session_id"]))[:take[k]]:
            chosen.add(r["session_id"])
    return [r for r in recs if r["session_id"] in chosen]


def is_relabelled_copy(rec: dict) -> bool:
    """A never-exposed B session: the baseline session's own steps relabelled as version B, with no step of its own."""
    ff = rec.get("forked_from")
    return bool(rec.get("page_version") == "B" and ff and ff.get("step", -1) >= len(rec.get("steps") or []))


# ----------------------------------------------------------------------------------------------------- the client

class CheckerClient(Client):
    """``llm_client.Client`` plus fixed extra request-body fields (e.g. ``chat_template_kwargs`` to switch thinking
    off on Qwen4). Everything else, including retries, validation and metering, is the base class."""

    def __init__(self, *a, extra_body: dict | None = None, **kw):
        super().__init__(*a, **kw)
        self.extra_body = dict(extra_body or {})

    def _post(self, body: dict, *args, **kwargs):
        # pass the base client's other arguments through unchanged, so a signature change there can't break this
        return super()._post({**body, **self.extra_body}, *args, **kwargs)


# ----------------------------------------------------------------------------------------------------- results

@dataclass
class SessionStepCheck:
    session_id: str
    page_version: str
    steps: list = field(default_factory=list)     # one dict per compared step
    mismatch: dict | None = None                  # {"step", "reason", "expected", "got"}: replay left the log's path
    excluded: int = 0                             # steps the crowd model itself failed (no action to compare)
    copied_skipped: int = 0                       # replayed, not asked (forked prefix)
    stopped: bool = False                         # the budget ended this session early
    usage: Usage = field(default_factory=lambda: Usage(attempts=0))  # Usage() alone counts one call

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("session_id", "page_version", "steps", "mismatch", "excluded",
                                           "copied_skipped", "stopped")}
        d["usage"] = {"prompt_tokens": self.usage.prompt_tokens, "cached_tokens": self.usage.cached_tokens,
                      "completion_tokens": self.usage.completion_tokens, "calls": self.usage.attempts}
        return d


@dataclass
class StepCheck:
    sessions: list = field(default_factory=list)  # SessionStepCheck
    failed: list = field(default_factory=list)    # {"session_id", "error"}
    stopped: str | None = None                    # "budget"
    usd: float = 0.0
    wall_seconds: float = 0.0
    usage: Usage = field(default_factory=lambda: Usage(attempts=0))  # Usage() alone counts one call


@dataclass
class OutcomeCheck:
    rows: list = field(default_factory=list)      # {"session_id","page_version","crowd","checker"} (outcome dicts)
    failed: list = field(default_factory=list)
    stopped: str | None = None
    usd: float = 0.0
    wall_seconds: float = 0.0
    calls: int = 0
    steps: int = 0


# ----------------------------------------------------------------------------------------------------- shared env

class _Env:
    """One browser, and one served copy of the store per distinct edit (``None`` = the unedited page)."""

    def __init__(self, store, edits, browser_factory, apply_fn):
        from ecosim.world import variants
        from ecosim.world.browser import Browser
        self.store, self.edits = store, dict(edits or {})
        self._factory = browser_factory or Browser
        self._apply = apply_fn or variants.apply
        self._stack = AsyncExitStack()
        self.servers: dict = {}
        self.browser = None

    async def __aenter__(self):
        self.browser = await self._stack.enter_async_context(self._factory())
        return self

    async def __aexit__(self, *exc):
        for srv in self.servers.values():
            try:
                await asyncio.to_thread(srv.close)
            except Exception:
                pass
        await self._stack.aclose()

    def edit_for(self, rec: dict):
        name = rec.get("edit")
        if name is None:
            return None
        if name not in self.edits:
            raise KeyError(f"session {rec['session_id']} ran edit {name!r}; pass it in edits=")
        return self.edits[name]

    async def server(self, rec: dict):
        name = rec.get("edit")
        if name not in self.servers:
            self.servers[name] = await asyncio.to_thread(self._apply, self.store, self.edit_for(rec))
        return self.servers[name]


def _prices(meter) -> Prices:
    return meter.prices if meter is not None else Prices.from_env()


def _usage_dict(u: Usage) -> dict:
    return {"prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens, "completion_tokens": u.completion_tokens}


# ----------------------------------------------------------------------------------------------------- step mode

async def _click_metric(page, store, act: Action) -> str:
    """The metric type of an unexecuted checker click: purchase iff the target matches a facts purchase_intent entry."""
    from ecosim.world.page_reader import locate
    from ecosim.world.transitions import _purchase_kind
    node = await locate(page, act.target)
    try:
        kind = await _purchase_kind(page, node, store) if node is not None else None
    finally:
        if node is not None:
            await node.dispose()
    return CLICK_PURCHASE if kind is not None else CLICK_OTHER


async def _check_session(env: _Env, rec: dict, llm, *, meter, allocation, max_tokens, temperature, skip_copied,
                         stop: asyncio.Event) -> SessionStepCheck:
    # Shopper memory: the crowd's prompt carries a "what you've already looked at" block from a ``SeenTracker``
    # (``run_session``). The replay feeds its own tracker in the same order: every page read is observed before that
    # step's prompt is built or its action executed, copied (not asked) steps included. ``baseline.find_fork``
    # rebuilds the tracker the same way for a forked session; the one ``observe`` line is mirrored here, not shared.
    from ecosim.policy.llm_policy import stable_hash
    from ecosim.world.page_reader import read
    from ecosim.world.transitions import can_go_back, execute

    sc = SessionStepCheck(rec["session_id"], rec["page_version"])
    persona = Persona.from_dict(rec["persona"]) if rec.get("persona") else None
    first_new = rec["forked_from"]["step"] if (skip_copied and rec.get("forked_from")) else 0
    srv = await env.server(rec)
    page = await env.browser.open_page(srv.url.rstrip("/") + "/" + rec["entry_path"].lstrip("/"))
    history: list[HistoryItem] = []
    state = None
    seen = SeenTracker()
    try:
        for i, s in enumerate(rec["steps"]):
            obs = await read(page)
            seen.observe(obs)                            # as run_session: before the prompt, before the action
            if obs.obs_hash != s["obs_hash"]:
                sc.mismatch = {"step": i, "reason": "obs_hash differs on replay", "expected": s["obs_hash"],
                               "got": obs.obs_hash}
                break
            if s["action"] is None:                      # the crowd's own failed step: nothing to compare
                sc.excluded += 1
                break
            crowd = Action.from_dict(s["action"])
            if i < first_new:
                sc.copied_skipped += 1
            else:
                back = await can_go_back(page)
                messages = build_messages(obs, persona, history, state, variant=rec["variant"], seen=seen)
                schema = step_schema(obs, can_go_back=back)
                cact, ctype = None, INVALID
                try:
                    out, u = await asyncio.to_thread(
                        llm.complete, messages, schema, max_tokens=max_tokens, temperature=temperature,
                        seed=stable_hash(rec["seed"], i), meter=meter, allocation=allocation)
                    sc.usage = sc.usage + u
                    _, cact = parse_step(out)
                    validate(cact, obs, can_go_back=back)
                    ctype = (await _click_metric(page, env.store, cact)) if cact.type == CLICK \
                        else metric_type(cact, False)
                except (LLMError, StepOutputError, IllegalAction, StaleObservation) as e:
                    cact, ctype = None, INVALID
                    if isinstance(e, LLMError) and getattr(e, "usage", None) is not None:
                        sc.usage = sc.usage + e.usage   # an invalid reply was still generated and billed
                sc.steps.append({
                    "step": i, "crowd_type": s["metric_type"], "checker_type": ctype,
                    "type_match": ctype == s["metric_type"],
                    "exact_match": ctype == s["metric_type"] and cact is not None and cact.to_dict() == crowd.to_dict(),
                    "crowd_action": crowd.to_dict(), "checker_action": cact.to_dict() if cact is not None else None})
            if crowd.type == LEAVE:
                break
            try:
                res = await execute(page, crowd, obs, store=env.store)
            except (IllegalAction, StaleObservation) as e:
                sc.mismatch = {"step": i, "reason": f"the logged action is not possible on replay: {e}",
                               "expected": crowd.to_dict(), "got": None}
                break
            if res.info.error:
                sc.mismatch = {"step": i, "reason": f"the logged action failed on replay: {res.info.error}",
                               "expected": crowd.to_dict(), "got": None}
                break
            info = res.info
            history.append(HistoryItem(crowd, info.target_role, info.target_name, info.navigated,
                                       res.obs.title if info.navigated else None))
            state = MentalState.from_dict(s["state"])
    except BudgetExceeded:
        sc.stopped = True
        stop.set()
    finally:
        await page.close()
    return sc


async def check_steps(store, records, *, llm, edits=None, meter=None, allocation: str = "test2", concurrency: int = 24,
                      max_tokens: int = 700, temperature: float = 0.0, skip_copied: bool = True,
                      cold_start_seconds: float = 0.0, browser_factory=None, apply_fn=None) -> StepCheck:
    """Teacher-forced step agreement on ``records`` (usually ``choose_sample(...)``). See the module docstring.

    ``concurrency`` sessions run at once; keep it at 16 or more (pre-registration A2) or the GPU idles and the cost
    per step rises several-fold. ``temperature`` 0 makes the checker's answer its own best guess, not a sample."""
    recs = list(records)
    res = StepCheck()
    t0 = time.monotonic()
    prices = _prices(meter)
    stop = asyncio.Event()
    if meter is not None and cold_start_seconds:
        try:
            res.usd += meter.charge_gpu_seconds(allocation, cold_start_seconds, "checker cold start")
        except BudgetExceeded:
            res.stopped = "budget"
            return res
    todo = list(recs)

    async with _Env(store, edits, browser_factory, apply_fn) as env:
        async def worker():
            while todo and not stop.is_set():
                rec = todo.pop(0)
                try:
                    sc = await _check_session(env, rec, llm, meter=meter, allocation=allocation,
                                              max_tokens=max_tokens, temperature=temperature,
                                              skip_copied=skip_copied, stop=stop)
                except Exception as e:                   # one session's browser/page error loses only that session
                    res.failed.append({"session_id": rec["session_id"], "error": f"{type(e).__name__}: {e}"})
                    continue
                res.sessions.append(sc)
        await asyncio.gather(*[asyncio.create_task(worker()) for _ in range(max(1, min(concurrency, len(todo))))])
    if stop.is_set():
        res.stopped = "budget"
    for sc in res.sessions:
        res.usage = res.usage + sc.usage
    res.usd += prices.cost(res.usage)
    res.wall_seconds = time.monotonic() - t0
    return res


# ----------------------------------------------------------------------------------------------------- outcome mode

def _outcome_view(o: dict) -> dict:
    return {"end": o["end"], "first_step": bool(o["first_step"]), "add_to_cart": bool(o["add_to_cart"])}


async def check_outcomes(store, records, *, llm, model: str, prompt_commit: str, edits=None, meter=None,
                         allocation: str = "test2", concurrency: int = 24, crowd_id: str = "checker",
                         max_steps: int = 20, max_tokens: int = 700, temperature: float = 0.7,
                         cold_start_seconds: float = 0.0, browser_factory=None, apply_fn=None, changed_fn=None,
                         run_session=None) -> OutcomeCheck:
    """Free-running outcome agreement: re-run each sampled session with the checker (same persona, seed, page version,
    edit, variant, entry path) and compare ``end``, ``first_step`` and ``add_to_cart`` with the crowd's. A session cut
    short by the budget is dropped (no outcome to compare). Returns the pairs, not the rates: see ``agreement_report``."""
    from ecosim.policy.llm_policy import SessionConfig, run_session as _run
    from ecosim.simulation import orchestrator as orch

    run_session = run_session or _run
    changed_fn = changed_fn or orch.compute_changed_ids
    recs = list(records)
    res = OutcomeCheck()
    t0 = time.monotonic()
    prices = _prices(meter)
    stop = asyncio.Event()
    if meter is not None and cold_start_seconds:
        try:
            res.usd += meter.charge_gpu_seconds(allocation, cold_start_seconds, "checker cold start")
        except BudgetExceeded:
            res.stopped = "budget"
            return res
    todo = list(recs)
    changed_cache: dict = {}
    lock = asyncio.Lock()

    async with _Env(store, edits, browser_factory, apply_fn) as env:
        async def changed_for(rec):
            if rec.get("edit") is None:
                return None
            async with lock:
                if rec["edit"] not in changed_cache:
                    base = await env.server({"edit": None, "session_id": rec["session_id"]})
                    var = await env.server(rec)
                    changed_cache[rec["edit"]] = await changed_fn(store, env.edit_for(rec), base, var, env.browser)
                return changed_cache[rec["edit"]]

        async def worker():
            while todo and not stop.is_set():
                rec = todo.pop(0)
                try:
                    srv = await env.server(rec)
                    cfg = SessionConfig(
                        store=store, crowd_id=crowd_id, page_version=rec["page_version"], edit=env.edit_for(rec),
                        changed=await changed_for(rec), seed=rec["seed"], model=model, prompt_commit=prompt_commit,
                        entry_path=rec["entry_path"], variant=rec["variant"], max_steps=max_steps,
                        max_tokens=max_tokens, temperature=temperature, allocation=allocation)
                    persona = Persona.from_dict(rec["persona"]) if rec.get("persona") else None
                    out = await run_session(env.browser, llm, persona, cfg, base_url=srv.url, meter=meter)
                except BudgetExceeded:
                    stop.set()
                    return
                except Exception as e:                   # one session's browser/page error loses only that session
                    res.failed.append({"session_id": rec["session_id"], "error": f"{type(e).__name__}: {e}"})
                    continue
                res.rows.append({"session_id": rec["session_id"], "page_version": rec["page_version"],
                                 "crowd": _outcome_view(rec["outcome"]), "checker": _outcome_view(out["outcome"])})
                res.calls += out["usage"]["calls"]
                res.steps += len(out["steps"])
                res.usd += out["usage"]["usd"]
        await asyncio.gather(*[asyncio.create_task(worker()) for _ in range(max(1, min(concurrency, len(todo))))])
    if stop.is_set():
        res.stopped = "budget"
    res.wall_seconds = time.monotonic() - t0
    _ = prices
    return res


# ----------------------------------------------------------------------------------------------------- statistics

def cohens_kappa(a, b) -> float | None:
    """Cohen's kappa for two equal-length label sequences. ``None`` when undefined (no data, or chance agreement is 1,
    i.e. both raters used one and the same single label)."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("label sequences differ in length")
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in set(ca) | set(cb)) / (n * n)
    if pe >= 1 - 1e-12:
        return None
    return (po - pe) / (1 - pe)


def _boot_ci(groups: list, stat, *, seed: int, n_boot: int = 1000, level: float = 0.95):
    """Percentile bootstrap over whole sessions (``groups`` = a list of per-session lists). ``None`` if undefined."""
    if len(groups) < 2:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        v = stat([g for _ in groups for g in (groups[rng.randrange(len(groups))],)])
        if v is not None and math.isfinite(v):
            vals.append(v)
    if len(vals) < n_boot // 2:
        return None
    vals.sort()
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return (vals[int(lo * (len(vals) - 1))], vals[int(math.ceil(hi * (len(vals) - 1)))])


def _rate(groups: list, key: str):
    flat = [s[key] for g in groups for s in g]
    return sum(flat) / len(flat) if flat else None


def _step_block(sessions: list, seed: int) -> dict:
    groups = [sc.steps for sc in sessions if sc.steps]
    flat = [s for g in groups for s in g]
    n = len(flat)
    kap = lambda gs: cohens_kappa([s["crowd_type"] for g in gs for s in g], [s["checker_type"] for g in gs for s in g])
    by_type: dict = {}   # crowd type -> {"n", "type_match", "exact_match", "checker": {checker type: count}}
    for s in flat:
        b = by_type.setdefault(s["crowd_type"], {"n": 0, "type_match": 0, "exact_match": 0, "checker": {}})
        b["n"] += 1
        b["type_match"] += bool(s["type_match"])
        b["exact_match"] += bool(s["exact_match"])
        b["checker"][s["checker_type"]] = b["checker"].get(s["checker_type"], 0) + 1
    return {
        "by_crowd_type": dict(sorted(by_type.items())),
        "sessions": len(sessions), "sessions_with_steps": len(groups), "steps": n,
        "type_agreement": {"k": sum(s["type_match"] for s in flat), "n": n, "rate": _rate(groups, "type_match"),
                           "ci95": _boot_ci(groups, lambda gs: _rate(gs, "type_match"), seed=seed)},
        "exact_agreement": {"k": sum(s["exact_match"] for s in flat), "n": n, "rate": _rate(groups, "exact_match"),
                            "ci95": _boot_ci(groups, lambda gs: _rate(gs, "exact_match"), seed=seed + 1)},
        "kappa_metric_type": {"value": kap(groups), "ci95": _boot_ci(groups, kap, seed=seed + 2)},
        "checker_invalid": sum(s["checker_type"] == INVALID for s in flat),
        "excluded_crowd_failed_steps": sum(sc.excluded for sc in sessions),
        "copied_prefix_steps_not_asked": sum(sc.copied_skipped for sc in sessions),
        "replay_mismatches": [{"session_id": sc.session_id, **sc.mismatch} for sc in sessions if sc.mismatch],
    }


def _prop(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": wilson(k, n)}


def _outcome_block(rows: list) -> dict:
    n = len(rows)
    f = lambda key: sum(r["crowd"][key] == r["checker"][key] for r in rows)
    return {"sessions": n, "end": _prop(f("end"), n), "first_step": _prop(f("first_step"), n),
            "add_to_cart": _prop(f("add_to_cart"), n),
            "all_three": _prop(sum(r["crowd"] == r["checker"] for r in rows), n),
            "kappa_first_step": cohens_kappa([r["crowd"]["first_step"] for r in rows],
                                             [r["checker"]["first_step"] for r in rows])}


def agreement_report(step_check: StepCheck | None = None, outcome_check: OutcomeCheck | None = None, *,
                     checker_model: str, crowd_model: str | None = None, sample_info: dict | None = None,
                     seed: int = 0) -> dict:
    """Agreement and cost, overall and by page version. A plain dict (JSON-serialisable); labelled descriptive."""
    rep: dict = {"label": DESCRIPTIVE_LABEL, "checker_model": checker_model, "crowd_model": crowd_model,
                 "sample": sample_info or {}, "steps": None, "outcomes": None, "stopped": None}
    cost = {"usd": 0.0, "usd_per_step": None, "checker_calls": 0, "checked_steps": 0}
    if step_check is not None:
        sess = step_check.sessions
        rep["steps"] = {"all": _step_block(sess, seed)}
        for v in sorted({sc.page_version for sc in sess}):
            rep["steps"][v] = _step_block([sc for sc in sess if sc.page_version == v], seed)
        steps = sum(len(sc.steps) for sc in sess)
        cost["usd"] += step_check.usd
        cost["checker_calls"] += step_check.usage.attempts
        cost["checked_steps"] += steps
        cost["step_mode"] = {"usd": step_check.usd, "steps": steps, "wall_seconds": step_check.wall_seconds,
                             "usd_per_step": step_check.usd / steps if steps else None}
        rep["failed"] = step_check.failed
        rep["stopped"] = step_check.stopped
    if outcome_check is not None:
        rows = outcome_check.rows
        rep["outcomes"] = {"all": _outcome_block(rows)}
        for v in sorted({r["page_version"] for r in rows}):
            rep["outcomes"][v] = _outcome_block([r for r in rows if r["page_version"] == v])
        cost["usd"] += outcome_check.usd
        cost["checker_calls"] += outcome_check.calls
        cost["outcome_mode"] = {"usd": outcome_check.usd, "steps": outcome_check.steps,
                                "wall_seconds": outcome_check.wall_seconds,
                                "usd_per_step": outcome_check.usd / outcome_check.steps if outcome_check.steps else None}
        rep["stopped"] = rep["stopped"] or outcome_check.stopped
        rep.setdefault("failed", []).extend(outcome_check.failed)
    if cost["checked_steps"]:
        cost["usd_per_step"] = cost["usd"] / cost["checked_steps"]
    rep["cost"] = cost
    return rep


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _ci(ci) -> str:
    return "" if ci is None else f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def render_markdown(rep: dict) -> str:
    out = [f"# Checker tier: {rep['checker_model']} vs {rep.get('crowd_model') or 'crowd model'}", "",
           f"*{rep['label']}*", ""]
    if rep.get("stopped"):
        out += [f"**Incomplete: stopped by {rep['stopped']}.**", ""]
    if rep["steps"]:
        out += ["## Step agreement (teacher-forced)", "",
                "| Version | Sessions | Steps | Type agreement [95% CI] | Exact action [95% CI] | Kappa (metric type) | "
                "Invalid | Replay mismatches |", "|---|---|---|---|---|---|---|---|"]
        for v, b in rep["steps"].items():
            kv = b["kappa_metric_type"]["value"]
            out.append(f"| {v} | {b['sessions']} | {b['steps']} | {_pct(b['type_agreement']['rate'])}"
                       f"{_ci(b['type_agreement']['ci95'])} | {_pct(b['exact_agreement']['rate'])}"
                       f"{_ci(b['exact_agreement']['ci95'])} | {'n/a' if kv is None else f'{kv:.2f}'} | "
                       f"{b['checker_invalid']} | {len(b['replay_mismatches'])} |")
        out.append("")
        if rep["steps"].get("all", {}).get("by_crowd_type"):
            out += ["### By the crowd's action type (all versions)", "",
                    "| Crowd type | Steps | Share | Checker chose the same type | Exact action | Checker's types |",
                    "|---|---|---|---|---|---|"]
            tot = rep["steps"]["all"]["steps"] or 1
            for t, b in rep["steps"]["all"]["by_crowd_type"].items():
                chose = ", ".join(f"{k} {v}" for k, v in sorted(b["checker"].items(), key=lambda kv: (-kv[1], kv[0])))
                out.append(f"| {t} | {b['n']} | {_pct(b['n'] / tot)} | {b['type_match']} | {b['exact_match']} | {chose} |")
            out.append("")
    if rep["outcomes"]:
        out += ["## Outcome agreement (free-running)", "",
                "| Version | Sessions | End | first_step | add_to_cart | All three |", "|---|---|---|---|---|---|"]
        for v, b in rep["outcomes"].items():
            out.append(f"| {v} | {b['sessions']} | " + " | ".join(
                f"{_pct(b[k]['rate'])}{_ci(b[k]['ci95'])}" for k in ("end", "first_step", "add_to_cart", "all_three")) + " |")
        out.append("")
    if rep.get("failed"):
        out += [f"## Sessions that raised ({len(rep['failed'])}; the others finished)", ""]
        out += [f"- `{f['session_id']}`: {f['error']}" for f in rep["failed"][:10]] + [""]
    if rep.get("sample"):
        sm = rep["sample"]
        out += ["## Sample", "", "- " + ", ".join(f"{k}: {sm[k]}" for k in ("mode", "pool", "frac", "seed", "population",
                                                                          "sampled", "excluded_relabelled", "by_version")
                                                    if k in sm), ""]
    c = rep["cost"]
    out += ["## Cost", "", f"${c['usd']:.4f} over {c['checked_steps']} checked steps"
            + ("" if c["usd_per_step"] is None else f" (${c['usd_per_step']:.5f} per step)") + "."]
    if c.get("basis"):
        out += [f"Basis: {c['basis']}; allocation `{c.get('allocation')}`."]
    if c.get("gpu"):
        g, cs = c["gpu"], c.get("cold_start") or {"seconds": 0.0, "usd": 0.0}
        out += [f"GPU clock: {g['seconds']:.1f} s x ${g['usd_per_second']:.6f}/s = ${g['usd']:.4f}; cold start charged "
                f"up front: {cs['seconds']:.1f} s = ${cs['usd']:.4f}. The same calls at token prices: "
                f"${c['token_usd']:.4f} (not charged). GPU time after this run ended is not included."]
    out += [""]
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------- the contract

async def check(store, records, *, llm, frac: float = 0.10, mode: str = "steps", seed: int = 0, checker_model: str,
                crowd_model: str | None = None, prompt_commit: str = "unknown", edits=None, meter=None,
                allocation: str = "test2", pool: str | None = None, gpu_clock: bool = False,
                gpu_usd_per_second: float | None = None, cold_start_seconds: float = 0.0, **kw) -> dict:
    """The plan's ``check(logs, frac) -> agreement``: sample, run the chosen mode(s) and report.
    ``mode`` is ``"steps"``, ``"outcomes"`` or ``"both"``. Relabelled never-exposed B copies are removed from the
    population first. ``pool`` (a label for where the records came from) is written into the report with the seed,
    fraction and mode.

    ``gpu_clock=True`` (needs a ``meter``) holds the meter's GPU clock on ``allocation`` for the run, at
    ``gpu_usd_per_second`` (default: the meter's rate); see "Spend" in the module docstring. ``cold_start_seconds``
    is charged once, before any call, at the meter's GPU rate (use one rate for both: the command line does)."""
    if mode not in ("steps", "outcomes", "both"):
        raise ValueError("mode must be 'steps', 'outcomes' or 'both'")
    allr = list(records)
    recs = [r for r in allr if not is_relabelled_copy(r)]
    sample = choose_sample(recs, frac, seed)
    info = {"mode": mode, "pool": pool, "frac": frac, "seed": seed, "population": len(recs),
            "excluded_relabelled": len(allr) - len(recs), "sampled": len(sample),
            "by_version": dict(Counter(r["page_version"] for r in sample))}
    if gpu_clock and meter is None:
        raise ValueError("gpu_clock=True needs a meter")
    sc = oc = None
    cold_usd, over = 0.0, False
    with ExitStack() as stack:
        clock = stack.enter_context(meter.gpu_clock(allocation, gpu_usd_per_second)) if gpu_clock else None
        if meter is not None and cold_start_seconds:   # once, here: passing it to both modes would charge it twice
            try:
                cold_usd = meter.charge_gpu_seconds(allocation, cold_start_seconds, "checker cold start")
            except BudgetExceeded:
                over = True
        if over:                                       # nothing ran; the report says incomplete
            sc = StepCheck(stopped="budget") if mode in ("steps", "both") else None
            oc = OutcomeCheck(stopped="budget") if sc is None else None
        else:
            if mode in ("steps", "both"):
                sc = await check_steps(store, sample, llm=llm, edits=edits, meter=meter, allocation=allocation, **kw)
            if mode in ("outcomes", "both") and not (sc and sc.stopped):
                oc = await check_outcomes(store, sample, llm=llm, model=checker_model, prompt_commit=prompt_commit,
                                          edits=edits, meter=meter, allocation=allocation, **kw)
    rep = agreement_report(sc, oc, checker_model=checker_model, crowd_model=crowd_model, sample_info=info, seed=seed)
    c = rep["cost"]
    c["allocation"] = allocation
    c["cold_start"] = {"seconds": cold_start_seconds if cold_usd else 0.0, "usd": cold_usd}
    if clock is None:
        c["basis"] = "token prices (no GPU clock: understates a self-hosted GPU's bill)"
        c["usd"] += cold_usd
    else:   # the clock is closed: its totals are final, and they are what the ledger was charged
        c["basis"] = "GPU seconds x rate (the meter's GPU clock, plus the stated cold-start seconds)"
        c["token_usd"] = c["usd"]   # what the same calls would cost at token prices; not charged
        c["gpu"] = {"seconds": clock.seconds, "usd_per_second": clock.rate, "usd": clock.usd}
        c["usd"] = clock.usd + cold_usd
    c["usd_per_step"] = c["usd"] / c["checked_steps"] if c["checked_steps"] else None
    return rep


def checker_client_from_env(*, thinking: bool = False, **kw) -> CheckerClient:
    """A ``CheckerClient`` for the Qwen4 server (``ECOSIM_LLM_*`` environment). ``thinking=False`` asks for no
    reasoning via ``chat_template_kwargs.enable_thinking = false``. Verify on the first response that no reasoning
    came back and that the cost per step matches docs/checker.md: Qwen4's own docs name two spellings
    (``enable_thinking`` and ``reasoning_effort``), see that file."""
    extra = {} if thinking else {"chat_template_kwargs": {"enable_thinking": False}}
    return CheckerClient(extra_body=extra, **kw)


# ----------------------------------------------------------------------------------------------------- the CLI

POOLS = ("baseline", "determinism", "null-symmetry", "edits")


def gpu_rate_from_env() -> float | None:
    """``ECOSIM_GPU_USD_PER_SECOND`` as a float, or None if unset or empty."""
    import os
    raw = os.environ.get("ECOSIM_GPU_USD_PER_SECOND")
    return float(raw) if raw else None


def load_pool(directory, pool: str) -> tuple[list[dict], list[str]]:
    """The records of a finished Test 2 directory named by ``pool``: a comma list of ``baseline``, ``determinism``,
    ``null-symmetry``, ``edits`` (every ``edit-*.jsonl``) or ``all``, or paths to ``.jsonl`` files. Refuses a stage
    that has no ``.done.json`` (an incomplete stage is never sampled)."""
    from pathlib import Path
    from ecosim.simulation.episode_logger import read_jsonl
    d = Path(directory)
    files: list[Path] = []
    for item in [x.strip() for x in pool.split(",") if x.strip()]:
        if item == "all":
            names = list(POOLS)
        else:
            names = [item]
        for nm in names:
            if nm == "edits":
                files += sorted(d.glob("edit-*.jsonl"))
            elif nm in POOLS:
                files.append(d / f"{nm}.jsonl")
            else:
                files.append(Path(nm))
    out, used = [], []
    for f in dict.fromkeys(files):
        if f.parent == d and not f.with_suffix("").with_suffix(".done.json").exists():
            raise SystemExit(f"{f.name}: no {f.with_suffix('').name}.done.json (the stage did not finish); "
                             "refusing to sample it")
        out += list(read_jsonl(f))
        used.append(str(f))
    return out, used


def main(argv=None) -> int:
    import argparse
    import sys
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="python -m ecosim.evaluation.checker", description="Checker tier on a finished "
                                 "Test 2 run (descriptive only). Costs are GPU seconds x rate, charged to --allocation.")
    ap.add_argument("--dir", default="results/test2", help="the Test 2 output directory")
    ap.add_argument("--pool", default="baseline,edits", help="records to sample from: comma list of baseline, "
                    "determinism, null-symmetry, edits, all, or .jsonl paths (default baseline,edits)")
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--sample-seed", type=int, default=0, dest="seed")
    ap.add_argument("--mode", choices=("steps", "outcomes", "both"), default="steps")
    ap.add_argument("--checker-model", required=True)
    ap.add_argument("--crowd-model", default=None)
    ap.add_argument("--prompt-commit", default="unknown")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--allocation", required=True, choices=sorted(ALLOCATIONS),
                    help="the budget allocation to charge (no default: test2 for the pre-registered check, reserve "
                    "for a smoke test)")
    ap.add_argument("--gpu-usd-per-second", type=float, default=None,
                    help="the served GPU's price (H100: 0.001192); default $ECOSIM_GPU_USD_PER_SECOND. A real run "
                    "is refused without one of the two")
    ap.add_argument("--cold-start-seconds", type=float, default=0.0,
                    help="GPU seconds already spent before this command (cold start, warm-up); charged once")
    ap.add_argument("--out", default=None, help="report path stem (default <dir>/checker-<mode>)")
    ap.add_argument("--dry-run", action="store_true", help="choose and print the sample; no model calls")
    a = ap.parse_args(argv)
    recs, used = load_pool(a.dir, a.pool)
    pool_label = f"{a.pool} ({len(used)} files)"
    if a.dry_run:
        pop = [r for r in recs if not is_relabelled_copy(r)]
        smp = choose_sample(pop, a.fraction, a.seed)
        print(f"pool {pool_label}: {len(recs)} sessions, {len(recs) - len(pop)} relabelled never-exposed copies "
              f"excluded, {len(smp)} sampled (seed {a.seed}, fraction {a.fraction}, mode {a.mode})")
        return 0
    rate = a.gpu_usd_per_second if a.gpu_usd_per_second is not None else gpu_rate_from_env()
    if rate is None or not rate > 0:
        raise SystemExit("no GPU price: pass --gpu-usd-per-second or set ECOSIM_GPU_USD_PER_SECOND (H100: 0.001192). "
                         "The run is charged GPU seconds x this rate, so it is not guessed.")
    from dataclasses import replace
    from ecosim.infrastructure.spend import Meter
    from ecosim.world import variants
    from ecosim.world.store import load_store
    store = load_store(recs[0]["store"] if recs and recs[0].get("store") else "tamsin-hollow")
    names = sorted({r["edit"] for r in recs if r.get("edit")})
    edits = {n: variants.load_edit(store.root / "edits" / f"{n}.edit.js") for n in names}
    llm = checker_client_from_env()
    # One rate for the clock and for the cold-start charge (charge_gpu_seconds reads the per-hour price).
    meter = Meter(prices=replace(Prices.from_env(), gpu_usd_per_hour=rate * 3600.0))
    rep = asyncio.run(check(store, recs, llm=llm, frac=a.fraction, mode=a.mode, seed=a.seed,
                            checker_model=a.checker_model, crowd_model=a.crowd_model, prompt_commit=a.prompt_commit,
                            edits=edits, meter=meter, allocation=a.allocation, gpu_clock=True,
                            gpu_usd_per_second=rate, pool=pool_label, concurrency=a.concurrency,
                            cold_start_seconds=a.cold_start_seconds))
    stem = Path(a.out) if a.out else Path(a.dir) / f"checker-{a.mode}"
    stem.with_suffix(".json").write_text(json.dumps(rep, indent=2, default=str) + "\n")
    stem.with_suffix(".md").write_text(render_markdown(rep))
    c = rep["cost"]
    print(f"wrote {stem.with_suffix('.md')} and {stem.with_suffix('.json')}")
    print(f"charged to {a.allocation}: gpu clock {c['gpu']['seconds']:.1f} s + cold start "
          f"{c['cold_start']['seconds']:.1f} s at ${rate:.6f}/s = ${c['usd']:.4f}")
    return 0 if not rep.get("stopped") else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
