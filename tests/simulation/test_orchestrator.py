"""Tests for the crowd runner (micro-phase 3.1). A fake ``run_session`` and fake serving: no model, no browser."""

import asyncio
import functools
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from ecosim.infrastructure.spend import BudgetExceeded
from ecosim.profile.profile_sampler import sample
from ecosim.simulation import orchestrator as O
from ecosim.world.store import load_store

def sync(fn):
    """Run an async test with asyncio.run (the suite runs with -p no:asyncio)."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        return asyncio.run(fn(*a, **k))
    return wrapper


pytestmark = pytest.mark.filterwarnings("ignore:crowd .*in-flight:RuntimeWarning")

CHANGED = object()
EDIT = SimpleNamespace(name="vague-cta")


@dataclass(frozen=True)
class FakeConfig:  # stands in for llm_policy.SessionConfig (same field names as docs/session.md)
    store: Any
    crowd_id: str
    page_version: str
    edit: Any
    changed: Any
    seed: int
    model: str
    prompt_commit: str
    allocation: str = "test2"
    variant: str = "full"
    max_steps: int = 20


def _read(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        raise


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


class Env:
    """Fake serving + browser; counts opens and closes so leaks are visible."""

    def __init__(self):
        self.servers, self.browsers_open, self.browsers_closed = [], 0, 0

    def apply(self, store, edit):
        srv = SimpleNamespace(url=f"http://srv{len(self.servers)}", edit=edit, closed=False)
        srv.close = lambda s=srv: setattr(s, "closed", True)
        self.servers.append(srv)
        return srv

    async def changed(self, store, edit, base, var, browser):
        return CHANGED

    @asynccontextmanager
    async def browser(self):
        self.browsers_open += 1
        try:
            yield "BROWSER"
        finally:
            self.browsers_closed += 1


@pytest.fixture(autouse=True)
def _seams(monkeypatch):
    monkeypatch.setattr(O, "_logger", lambda: SimpleNamespace(append_jsonl=_append, read_jsonl=_read))
    monkeypatch.setattr(O, "_session_config_cls", lambda: FakeConfig)


@pytest.fixture(scope="module")
def store():
    return load_store("tamsin-hollow")


class Fake:
    """A fake run_session that measures concurrency and can misbehave on demand."""

    def __init__(self, delay=0.02, fail=None, budget_after=None):
        self.delay, self.fail, self.budget_after = delay, fail or {}, budget_after
        self.calls, self.cfgs, self.urls, self.attempts = [], [], [], {}
        self.running = self.max_running = self.started = 0
        self.area, self._t, self.span = 0.0, None, 0.0

    def _tick(self):
        now = time.monotonic()
        if self._t is not None:
            self.area += self.running * (now - self._t)
            self.span += now - self._t
        self._t = now

    async def __call__(self, browser, llm, persona, cfg, *, base_url, meter=None, resume_from=None):
        assert browser == "BROWSER"
        sid = f"{cfg.crowd_id}/{persona.persona_id}/{cfg.page_version}"
        self.attempts[sid] = n = self.attempts.get(sid, 0) + 1
        self.started += 1
        if self.budget_after is not None and self.started > self.budget_after:
            raise BudgetExceeded("test2", 1.0, 1.0, 0.1)
        self._tick()
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            await asyncio.sleep(self.delay)
            if (f := self.fail.get(sid)) is not None and n <= f[0]:
                raise f[1]
        finally:
            self._tick()
            self.running -= 1
        self.calls.append(sid)
        self.cfgs.append(cfg)
        self.urls.append(base_url)
        return {"session_id": sid, "page_version": cfg.page_version, "persona": {"persona_id": persona.persona_id},
                "seed": cfg.seed, "usage": {"usd": 0.01, "calls": 3}}

    @property
    def mean(self):
        return self.area / self.span


def crowd(store, personas, fake, env, out, **kw):
    kw.setdefault("versions", {"A": None, "B": EDIT})
    kw.setdefault("concurrency", 8)
    return O.run_crowd(store, kw.pop("versions"), personas, llm=None, crowd_id="c1", out_path=str(out), model="m",
                       prompt_commit="abc", run_session=fake, apply_fn=env.apply, changed_fn=env.changed,
                       browser_factory=env.browser, **kw)


def ids(path):
    return [r["session_id"] for r in _read(path)]


def test_pair_seed_is_stable_and_version_free():
    assert O.pair_seed("tamsin-hollow", 0, 0) == O.pair_seed("tamsin-hollow", 0, 0)
    assert O.pair_seed("tamsin-hollow", 0, 0) != O.pair_seed("tamsin-hollow", 1, 0)
    assert O.pair_seed("tamsin-hollow", 0, 0) != O.pair_seed("tamsin-hollow", 0, 1)
    assert O.pair_seed("tamsin-hollow", 0, 0) != O.pair_seed("other", 0, 0)
    assert 0 <= O.pair_seed("tamsin-hollow", 5, 7) < 2**31


def test_pair_seed_pinned():
    import hashlib
    d = hashlib.sha256(b"s\x003\x0042").digest()
    assert O.pair_seed("s", 3, 42) == int.from_bytes(d[:4], "big") & 0x7FFFFFFF


@sync
async def test_pairing_and_session_ids(store, tmp_path):
    ps, fake, env = sample(6, 1), Fake(), Env()
    out = tmp_path / "o.jsonl"
    res = await crowd(store, ps, fake, env, out, seed=5)
    assert sorted(res.completed) == sorted(f"c1/{p.persona_id}/{v}" for p in ps for v in "AB")
    seeds = {}
    for c, sid in zip(fake.cfgs, fake.calls):
        seeds.setdefault(sid.split("/")[1], {})[c.page_version] = c.seed
    for i, p in enumerate(ps):
        assert seeds[p.persona_id]["A"] == seeds[p.persona_id]["B"] == O.pair_seed("tamsin-hollow", i, 5)
    assert len({s["A"] for s in seeds.values()}) == 6
    a = [c for c in fake.cfgs if c.page_version == "A"][0]
    b = [c for c in fake.cfgs if c.page_version == "B"][0]
    assert (a.edit, a.changed) == (None, None) and (b.edit, b.changed) == (EDIT, CHANGED)
    # each version has its own server, applied once
    assert len(env.servers) == 2 and set(fake.urls) == {s.url for s in env.servers}
    assert res.complete_pairs == 6 and res.stopped is None and not res.failed
    assert res.usd == pytest.approx(0.12) and res.calls == 36
    assert len(ids(out)) == 12


@sync
async def test_interleaved_order(store, tmp_path):
    ps, fake, env = sample(5, 1), Fake(delay=0), Env()
    await crowd(store, ps, fake, env, tmp_path / "o.jsonl", concurrency=1)
    assert fake.calls == [f"c1/{p.persona_id}/{v}" for p in ps for v in "AB"]


@sync
async def test_concurrency_bound_and_saturation(store, tmp_path):
    ps, fake, env = sample(40, 2), Fake(delay=0.03), Env()
    with warnings_as_errors():
        res = await crowd(store, ps, fake, env, tmp_path / "o.jsonl", concurrency=20)
    assert fake.max_running == 20  # reached, never exceeded
    assert res.mean_in_flight >= 16
    assert len(res.completed) == 80
    assert res.mean_in_flight <= 20
    assert fake.mean >= 16  # the fake's own measurement agrees with the runner's tracker
    print(f"max={fake.max_running} fake_mean={fake.mean:.2f} runner_mean={res.mean_in_flight:.2f}")


@sync
async def test_small_bound_is_respected_and_warns(store, tmp_path):
    ps, fake, env = sample(10, 2), Fake(delay=0.01), Env()
    with pytest.warns(RuntimeWarning, match="in-flight"):
        res = await crowd(store, ps, fake, env, tmp_path / "o.jsonl", concurrency=4)
    assert fake.max_running <= 4 and res.mean_in_flight <= 4


class warnings_as_errors:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("error", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


@sync
async def test_resume_after_crash(store, tmp_path):
    ps, out = sample(10, 3), tmp_path / "o.jsonl"
    env1, fake1 = Env(), Fake(delay=0.02)
    task = asyncio.create_task(crowd(store, ps, fake1, env1, out, concurrency=4))
    while len(_read(out) if out.exists() else []) < 7:
        await asyncio.sleep(0.005)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    k = len(ids(out))
    assert 7 <= k < 20
    assert env1.browsers_closed == 1 and all(s.closed for s in env1.servers)  # nothing leaked on the crash path
    env2, fake2 = Env(), Fake(delay=0)
    res = await crowd(store, ps, fake2, env2, out, concurrency=4)
    assert len(res.skipped) == k and len(res.completed) == 20 - k
    assert sorted(ids(out)) == sorted(f"c1/{p.persona_id}/{v}" for p in ps for v in "AB")  # exactly one each
    assert not set(fake2.calls) & set(res.skipped)
    # a third run finds nothing to do and does not even start a browser
    env3 = Env()
    res3 = await crowd(store, ps, Fake(), env3, out)
    assert len(res3.skipped) == 20 and not res3.completed and env3.browsers_open == 0 and res3.complete_pairs == 10


@sync
async def test_budget_stop(store, tmp_path):
    ps, fake, env, out = sample(20, 4), Fake(delay=0.01, budget_after=9), Env(), tmp_path / "o.jsonl"
    res = await crowd(store, ps, fake, env, out, concurrency=4)
    assert res.stopped == "budget"
    assert fake.started <= 9 + 4  # after the first refusal, at most the sessions already running may follow
    assert res.not_started > 0 and len(res.completed) + res.not_started + len(res.failed) <= 40
    assert len(res.completed) == len(ids(out)) <= 9
    assert env.browsers_closed == 1 and all(s.closed for s in env.servers)
    # interleaving keeps pairs whole: at most one half-pair per slot in flight at the stop
    halves = len(res.completed) - 2 * res.complete_pairs
    assert 0 <= halves <= 4


@sync
async def test_budget_stop_with_many_slots_leaves_complete_pairs(store, tmp_path):
    ps, fake, env = sample(20, 4), Fake(delay=0.01, budget_after=12), Env()
    res = await crowd(store, ps, fake, env, tmp_path / "o.jsonl", concurrency=2)
    assert res.stopped == "budget" and res.complete_pairs >= 5


@sync
async def test_retry_once_then_report(store, tmp_path):
    ps, out = sample(3, 5), tmp_path / "o.jsonl"
    flaky = f"c1/{ps[0].persona_id}/A"
    dead = f"c1/{ps[1].persona_id}/B"
    boom = f"c1/{ps[2].persona_id}/A"
    fake = Fake(delay=0, fail={flaky: (1, RuntimeError("transient")), dead: (2, OSError("down")),
                               boom: (9, TypeError("bug"))})
    res = await crowd(store, ps, fake, Env(), out)
    assert flaky in res.completed and fake.attempts[flaky] == 2
    assert fake.attempts[dead] == 2 and dead not in res.completed and dead not in ids(out)
    assert fake.attempts[boom] == 1  # programming errors are not retried
    failed = {f["session_id"]: f for f in res.failed}
    assert set(failed) == {dead, boom} and failed[dead]["attempts"] == 2 and "OSError" in failed[dead]["error"]
    assert len(ids(out)) == 6 - 2
    assert res.complete_pairs == 1
    # restarting retries only what is missing
    res2 = await crowd(store, ps, Fake(delay=0), Env(), out)
    assert sorted(res2.completed) == sorted([dead, boom]) and len(ids(out)) == 6


@sync
async def test_baseline_only_needs_no_changed_ids(store, tmp_path):
    env = Env()
    res = await crowd(store, sample(2, 1), Fake(delay=0), env, tmp_path / "o.jsonl", versions={"A": None, "B": None})
    assert len(res.completed) == 4 and len(env.servers) == 2


@sync
async def test_edit_only_versions_get_a_private_baseline(store, tmp_path):
    env = Env()
    await crowd(store, sample(1, 1), Fake(delay=0), env, tmp_path / "o.jsonl", versions={"X": EDIT, "Y": EDIT})
    assert len(env.servers) == 3 and env.servers[2].closed  # the reference server is closed right after use


@sync
async def test_input_validation(store, tmp_path):
    ps = sample(2, 1)
    with pytest.raises(ValueError):
        await crowd(store, ps + ps, Fake(), Env(), tmp_path / "o.jsonl")
    with pytest.raises(ValueError):
        await crowd(store, ps, Fake(), Env(), tmp_path / "o.jsonl", versions={"A/1": None})
    with pytest.raises(ValueError):
        await crowd(store, ps, Fake(), Env(), tmp_path / "o.jsonl", concurrency=0)
