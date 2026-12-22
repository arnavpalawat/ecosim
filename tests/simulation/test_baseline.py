"""3.2 baseline reuse. Quick tests: cache identity. Slow tests: the real browser with a deterministic scripted LLM.

The scripted shopper's behaviour depends on its persona (three cohorts) and on what the page shows, so an edit changes
some sessions and not others. The equivalence test: ``compare_edit`` gives the same outcomes and action sequences as
running B from scratch with the same seeds.
"""
from __future__ import annotations

import asyncio
import copy
import functools
import json
import threading
import zlib

import pytest

from ecosim.infrastructure.llm_client import Usage
from ecosim.profile.profile_sampler import sample
from ecosim.simulation import baseline as BL
from ecosim.simulation import orchestrator as O
from ecosim.simulation.episode_logger import read_jsonl, validate_record
from ecosim.world import variants as V
from ecosim.world.store import load_store

STORE = load_store("tamsin-hollow")
STATE = {"stage": "explore", "beliefs": [], "doubts": [], "intention": "look around"}


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ quick: cache identity

def _write_baseline(tmp_path, **kw):
    path = tmp_path / "base.jsonl"
    ident = BL.identity(STORE, model=kw.get("model", "fake"), prompt_commit=kw.get("prompt_commit", "abc1234"),
                        seed=kw.get("seed", 3))
    BL.meta_path(path).write_text(json.dumps({**ident, "crowd_id": "bl"}))
    path.write_text("")
    return path


def _compare(path, **kw):
    edit = V.load_edit(STORE.root / "edits" / "vague-cta.edit.js")
    args = dict(llm=None, out_path=path.with_name("b.jsonl"), model="fake", prompt_commit="abc1234", allow_dirty=True)
    args.update(kw)
    return run(BL.compare_edit(STORE, edit, path, **args))


def test_identity_is_stable_and_names_what_matters():
    a = BL.identity(STORE, model="m", prompt_commit="c", seed=1)
    assert a == BL.identity(STORE, model="m", prompt_commit="c", seed=1)
    assert a["entry_page_hash"].startswith("pv-") and a["store"] == "tamsin-hollow"
    for kw in ({"model": "m2"}, {"prompt_commit": "c2"}, {"seed": 2}, {"variant": "no_persona"},
               {"session_kwargs": {"max_steps": 10}}):
        assert BL.identity(STORE, **{"model": "m", "prompt_commit": "c", "seed": 1, **kw}) != a


def test_a_matching_baseline_with_no_sessions_is_accepted(tmp_path):
    s = _compare(_write_baseline(tmp_path))
    assert s.baseline_sessions == 0 and s.calls_made == 0


@pytest.mark.parametrize("kw", [{"model": "other-model"}, {"prompt_commit": "zzzz999"}])
def test_a_different_model_or_prompt_is_refused(tmp_path, kw):
    with pytest.raises(BL.BaselineMismatch, match="cannot be reused"):
        _compare(_write_baseline(tmp_path), **kw)


def test_a_changed_store_is_refused(tmp_path, monkeypatch):
    path = _write_baseline(tmp_path)
    monkeypatch.setattr(BL._variants, "page_hash", lambda store, edit, p: "pv-changed")
    with pytest.raises(BL.BaselineMismatch, match="store_fingerprint|entry_page_hash"):
        _compare(path)


def test_a_file_without_identity_is_refused(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text("")
    with pytest.raises(BL.BaselineMismatch, match="not written by record_baseline"):
        _compare(p)
    with pytest.raises(BL.BaselineMismatch):
        run(BL.record_baseline(STORE, [], llm=None, crowd_id="c", out_path=_with_records(tmp_path),
                               model="m", prompt_commit="c", allow_dirty=True))


@pytest.fixture
def loose_logs(monkeypatch):
    """The minimal records below are not full session records, so read them without validation."""
    from types import SimpleNamespace

    def read(path):
        with open(path) as f:
            return [json.loads(x) for x in f if x.strip()]
    monkeypatch.setattr(O, "_logger", lambda: SimpleNamespace(read_jsonl=read))


def _error_rec(persona, crowd_id="bl"):
    """A minimal baseline record that ended in error: selected by compare_edit but never forked."""
    return {"schema_version": "1.0", "session_id": f"{crowd_id}/{persona.persona_id}/A", "page_version": "A",
            "store": STORE.slug,
            "model": "fake", "prompt_commit": "abc1234", "crowd_id": crowd_id, "persona": {"persona_id": persona.persona_id},
            "seed": 5, "variant": "full", "outcome": {"end": "error"}, "usage": {"calls": 1, "usd": 0.0}}


def test_n_pairs_takes_the_first_personas_in_sampled_order_not_file_order(tmp_path, loose_logs):
    import random
    ps = sample(8, 4)
    path = tmp_path / "base.jsonl"
    ident = BL.identity(STORE, model="fake", prompt_commit="abc1234", seed=3)
    BL.meta_path(path).write_text(json.dumps({**ident, "crowd_id": "bl", "persona_ids": [p.persona_id for p in ps]}))
    recs = [_error_rec(p) for p in ps]
    chosen = []
    for shuffle_seed in (1, 2, 3):                       # the file is written in completion order
        shuffled = recs[:]
        random.Random(shuffle_seed).shuffle(shuffled)
        path.write_text("".join(json.dumps(r) + "\n" for r in shuffled))
        chosen.append(_compare(path, n_pairs=3).baseline_errors)
    assert chosen[0] == chosen[1] == chosen[2] == [f"bl/{p.persona_id}/A" for p in ps[:3]]


def test_an_older_identity_file_falls_back_to_persona_id_order(tmp_path, loose_logs):
    ps = sample(5, 4)
    path = _write_baseline(tmp_path)
    path.write_text("".join(json.dumps(_error_rec(p)) + "\n" for p in reversed(ps)))
    assert _compare(path, n_pairs=2).baseline_errors == [f"bl/{p.persona_id}/A" for p in sorted(ps, key=lambda p: p.persona_id)[:2]]


def test_resuming_over_records_made_under_other_settings_is_refused(tmp_path, loose_logs):
    ps = sample(2, 4)
    path = tmp_path / "base.jsonl"
    ident = BL.identity(STORE, model="fake", prompt_commit="abc1234", seed=3)
    BL.meta_path(path).write_text(json.dumps({**ident, "crowd_id": "bl", "persona_ids": [p.persona_id for p in ps]}))
    ok = {**_error_rec(ps[0]), "outcome": {"end": "leave"}, "seed": 11, "variant": "full"}
    path.write_text(json.dumps(ok) + "\n")
    old = tmp_path / "b.jsonl"
    old.write_text(json.dumps({"schema_version": "1.0", "session_id": f"bl/{ps[0].persona_id}/B", "edit": "vague-cta", "model": "OTHER",
                               "prompt_commit": "abc1234", "seed": 11, "variant": "full"}) + "\n")
    with pytest.raises(O.ResumeMismatch, match="model"):
        _compare(path, out_path=old)


def _record(tmp_path, monkeypatch, ps, **kw):
    """``record_baseline`` with the crowd runner stubbed out: only the identity file is under test."""
    ran = []

    async def no_crowd(*a, **k):
        ran.append(k["crowd_id"])
    monkeypatch.setattr(BL._orch, "run_crowd", no_crowd)
    args = dict(llm=None, crowd_id="bl", out_path=tmp_path / "base.jsonl", model="fake", prompt_commit="abc1234",
                seed=3, allow_dirty=True)
    args.update(kw)
    run(BL.record_baseline(STORE, ps, **args))
    return ran


def test_extra_meta_round_trips_through_the_identity_file_and_a_resume(tmp_path, monkeypatch):
    ps = sample(2, 4)
    extra = {"goals_sha256": "sha256:aaa", "persona_seed": 7}
    assert _record(tmp_path, monkeypatch, ps, extra_meta=extra) == ["bl"]
    meta = json.loads(BL.meta_path(tmp_path / "base.jsonl").read_text())
    assert {k: meta[k] for k in extra} == extra
    assert {k: meta[k] for k in meta if k not in extra} == {
        **BL.identity(STORE, model="fake", prompt_commit="abc1234", seed=3), "crowd_id": "bl",
        "persona_ids": [p.persona_id for p in ps]}
    assert set(meta) - set(extra) == set(BL.OWN_META_KEYS)
    before = BL.meta_path(tmp_path / "base.jsonl").read_text()
    assert _record(tmp_path, monkeypatch, ps, extra_meta=dict(extra)) == ["bl"]         # the same stamp resumes
    assert BL.meta_path(tmp_path / "base.jsonl").read_text() == before
    (tmp_path / "base.jsonl").write_text("")
    assert _compare(tmp_path / "base.jsonl").baseline_sessions == 0                     # compare_edit ignores it


@pytest.mark.parametrize("key", ["model", "seed", "session", "crowd_id", "persona_ids", "store_fingerprint"])
def test_extra_meta_may_not_overwrite_the_baselines_own_fields(tmp_path, monkeypatch, key):
    with pytest.raises(ValueError, match=key):
        _record(tmp_path, monkeypatch, sample(2, 4), extra_meta={key: "x", "ok": 1})
    assert not BL.meta_path(tmp_path / "base.jsonl").exists()


@pytest.mark.parametrize("now, word", [({"goals_sha256": "sha256:bbb", "persona_seed": 7}, "goals_sha256"),
                                       ({"goals_sha256": "sha256:aaa"}, "persona_seed"),
                                       (None, "goals_sha256"),
                                       ({"goals_sha256": "sha256:aaa", "persona_seed": 7, "new": 1}, "new")])
def test_a_resume_with_changed_extra_meta_is_refused_before_any_session(tmp_path, monkeypatch, now, word):
    ps = sample(2, 4)
    _record(tmp_path, monkeypatch, ps, extra_meta={"goals_sha256": "sha256:aaa", "persona_seed": 7})
    before = BL.meta_path(tmp_path / "base.jsonl").read_text()
    with pytest.raises(BL.BaselineMismatch, match=word):
        ran = _record(tmp_path, monkeypatch, ps, extra_meta=now)
        assert not ran
    assert BL.meta_path(tmp_path / "base.jsonl").read_text() == before


def _with_records(tmp_path):
    p = tmp_path / "old.jsonl"
    p.write_text('{"x": 1}\n')
    return p


# ------------------------------------------------------------------ slow: the real thing

slow = pytest.mark.slow
pytest.importorskip("playwright")
from ecosim_fakes import LINE, Page, shopper  # noqa: E402


class CohortLLM:
    """Deterministic: a pure function of the page text and the persona block (never of call order or the seed).

    cohort 0 leaves on the collection page; cohort 1 leaves at the product page if the add-to-cart button reads
    'Continue'; cohort 2 always completes. A missing product link on the collection page also means leave.
    """

    def __init__(self):
        self.calls, self._lock = [], threading.Lock()

    def complete(self, messages, schema, *, max_tokens, temperature=0.0, name="response", meter=None,
                 allocation=None, est_prompt_tokens=None, seed=None):
        with self._lock:
            self.calls.append(seed)
        cohort = zlib.crc32(messages[2]["content"].split("\n\n")[0].encode()) % 3
        pg = Page(messages[1]["content"])
        pg.els = [(i, r, "Add to cart" if (r, n) == ("button", "Continue") else n, v, h) for i, r, n, v, h in pg.els]
        vague = any(n == "Continue" for _, r, n, _, _ in Page(messages[1]["content"]).els if r == "button")
        out = {"state": STATE, "action": {"type": "leave"}}
        if pg.path == "/collections/wall-art.html" and (
                cohort == 0 or pg.find("link", href="/products/dune-gradient-print.html")[0] is None):
            pass
        elif pg.path.startswith("/products/") and cohort == 1 and vague:
            pass
        else:
            out = shopper(pg)
            out = {"state": STATE, "action": out["action"]}
        return out, Usage(1000, 600, 100, 0.01, 1)


PERSONAS = sample(9, 0)
KW = dict(model="fake", prompt_commit="abc1234", allow_dirty=True)
REMOVE_LINK = V.parse_edit(
    '/* ecosim-edit\n{"name": "drop-link", "kind": "defect", "expected": "worse", "pages": ["/collections/*.html"],'
    ' "description": "test: removes the product link the scripted shopper uses"}\n*/\n'
    'var a = document.querySelector(\'a[href="/products/dune-gradient-print.html"]\'); if (a) a.remove();\n')


def _unsafe(store, edit):
    return V.apply(store, edit, allow_unsafe=True)


def _core(rec):
    """Everything about a session that must match, minus wall-clock fields."""
    steps = []
    for s in rec["steps"]:
        s = copy.deepcopy(s)
        s.pop("latency_ms")
        steps.append(s)
    return {"steps": steps, "outcome": rec["outcome"], "first_exposure_step": rec["first_exposure_step"],
            "seed": rec["seed"], "persona": rec["persona"], "edit": rec["edit"], "page_version": "B"}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("bl")
    path = d / "base.jsonl"
    llm = CohortLLM()
    res = run(BL.record_baseline(STORE, PERSONAS, llm=llm, crowd_id="bl", out_path=path, seed=3, concurrency=6, **KW))
    assert res.failed == [] and len(res.completed) == 9
    return path, list(read_jsonl(path)), len(llm.calls)


@slow
@pytest.mark.parametrize("edit_name", ["vague-cta", "drop-link"])
def test_compare_edit_equals_running_b_from_scratch(base, tmp_path, edit_name):
    path, a_recs, a_calls = base
    edit = V.load_edit(STORE.root / "edits" / "vague-cta.edit.js") if edit_name == "vague-cta" else REMOVE_LINK
    out = tmp_path / "b.jsonl"
    llm = CohortLLM()
    summ = run(BL.compare_edit(STORE, edit, path, llm=llm, out_path=out, concurrency=6, apply_fn=_unsafe, **KW))
    scratch = tmp_path / "scratch.jsonl"
    sllm = CohortLLM()
    run(O.run_crowd(STORE, {"B": edit}, PERSONAS, llm=sllm, crowd_id="bl", out_path=scratch, seed=3, concurrency=6,
                    apply_fn=_unsafe, **KW))
    fork = {r["persona"]["persona_id"]: r for r in read_jsonl(out)}
    full = {r["persona"]["persona_id"]: r for r in read_jsonl(scratch)}
    assert summ.failed == [] and len(fork) == len(full) == 9
    for pid in full:
        assert validate_record(fork[pid]) == []
        assert fork[pid]["session_id"] == full[pid]["session_id"]
        assert _core(fork[pid]) == _core(full[pid]), pid
        assert [s["action"] for s in fork[pid]["steps"]] == [s["action"] for s in full[pid]["steps"]]
    # the saving: forks made fewer calls than the full re-run, and the books balance
    # ``calls_full_rerun`` is the baseline's own call count (an estimate of a from-scratch B run); the real
    # from-scratch count is ``len(sllm.calls)``, which differs where the edit changed what the shopper does
    assert len(llm.calls) == summ.calls_made and summ.calls_full_rerun == a_calls
    assert summ.calls_made < len(sllm.calls) <= summ.calls_full_rerun or summ.calls_made < summ.calls_full_rerun
    assert summ.calls_saved > 0 and summ.never_exposed + summ.forked == 9
    print(f"\n{edit_name}: never={summ.never_exposed} exposed={summ.exposed} diverged={summ.diverged} "
          f"unflagged={summ.changed_unflagged} calls made {summ.calls_made}; from-scratch B {len(sllm.calls)}; "
          f"baseline {summ.calls_full_rerun}")
    if edit_name == "vague-cta":
        assert summ.never_exposed > 0 and summ.exposed > 0 and summ.changed_unflagged == 0
        for pid, r in fork.items():
            if r["forked_from"]["step"] == len(r["steps"]):      # never exposed: no calls, baseline record relabelled
                assert r["usage"]["calls"] == 0 and r["first_exposure_step"] is None
    else:
        assert summ.diverged > 0 and summ.changed_unflagged == 0


# ------------------------------------------------------------------ slow: find_fork end state, error steps, leaks

NOOP = V.parse_edit(
    '/* ecosim-edit\n{"name": "noop-about", "kind": "defect", "expected": "worse", "pages": ["/about.html"],'
    ' "description": "test: touches only a page nobody visits"}\n*/\n'
    'var h = document.querySelector("h1"); if (h) h.textContent += "";\n')
NO_CHANGE = V.ChangedIds(frozenset(), frozenset(), frozenset())


def _find(rec, edit=NOOP, changed=NO_CHANGE):
    async def go():
        with _unsafe(STORE, edit) as srv:
            async with __import__("ecosim.world.browser", fromlist=["x"]).Browser() as b:
                fork = await BL.find_fork(b, srv.url, STORE, edit, changed, rec, "/index.html")
                if fork is not None:
                    await fork.replay.page.close()
                assert not b._handles, "a page leaked"
                return fork
    return run(go())


@slow
def test_never_exposed_is_checked_against_the_end_state(base):
    _, a_recs, _ = base
    rec = next(r for r in a_recs if r["outcome"]["end"] == "checkout")
    assert _find(rec) is None                                        # matches to the end: really never exposed
    lied = copy.deepcopy(rec)
    lied["outcome"]["end"] = "step_cap"                              # B ends at checkout, the baseline did not
    f = _find(lied)
    assert f is not None and f.kind == "diverged" and f.step == len(rec["steps"]) - 1
    lied = copy.deepcopy(rec)
    lied["steps"][-1]["navigated"] = False                           # the last action navigated on B but not in A
    f = _find(lied)
    assert f is not None and f.kind == "diverged" and f.step == len(rec["steps"]) - 1 and len(f.history) == f.step
    # the fork carries what the shopper had in view on the replayed prefix (the first page at least)
    assert f.seen is not None and f.seen.seen_ids("/index.html")


@slow
def test_a_baseline_error_step_that_does_not_reproduce_is_forked_there_and_not_blamed_on_the_edit(base):
    _, a_recs, _ = base
    rec = copy.deepcopy(next(r for r in a_recs if len(r["steps"]) >= 4))
    rec["steps"][2]["error"] = "ElementNotInteractable: whatever"     # on replay the action simply works
    f = _find(rec)
    assert f.kind == "baseline_error_steps" and f.step == 2 and len(f.history) == 2


def _refuse_first(monkeypatch, action: dict) -> list:
    """Make the executor refuse the FIRST attempt at ``action`` on every page, the way a deterministic page refusal
    does (a blocked click): nothing happens on the page and the step reports an error. Returns the refusals made."""
    import dataclasses
    real, refused, calls = BL.execute, set(), []

    async def execute(page, act, obs, *, store=None):
        if act.to_dict() != action or id(page) in refused:
            return await real(page, act, obs, store=store)
        refused.add(id(page))
        calls.append(action)
        res = await real(page, BL.Action(type="read"), obs, store=store)      # nothing happens on the page
        return dataclasses.replace(res, info=dataclasses.replace(res.info, action=act, error="blocked: test"))
    monkeypatch.setattr(BL, "execute", execute)
    return calls


def _with_error_step(rec, k):
    """``rec`` as it would have been recorded had the executor refused step k's action and the shopper then tried
    the same thing again (successfully): the refused step is inserted before step k."""
    rec = copy.deepcopy(rec)
    bad = copy.deepcopy(rec["steps"][k])
    bad.update(error="blocked: test", navigated=False)
    rec["steps"].insert(k, bad)
    for n, st in enumerate(rec["steps"]):
        st["step"] = n
    return rec


@slow
def test_a_reproducible_baseline_error_step_is_replayed_and_the_shopper_stays_never_exposed(base, monkeypatch):
    """ONE rule: a baseline session with an error STEP stays in the pairs and its error step is replayed. When B's
    page refuses the same action, nothing is re-run."""
    _, a_recs, _ = base
    rec = next(r for r in a_recs if r["outcome"]["end"] == "checkout")
    action = rec["steps"][1]["action"]
    assert sum(1 for x in rec["steps"] if x["action"] == action) == 1
    calls = _refuse_first(monkeypatch, action)
    assert _find(_with_error_step(rec, 1)) is None and calls == [action]      # replayed, reproduced, never exposed


@slow
def test_a_rebuild_after_a_replayed_error_step_moves_the_fork_back_to_that_step(base, monkeypatch):
    """The clean rebuild (``fork.resume``) cannot pass an error step, so a fork that needs a rebuilt page later in
    the session is made at the error step instead, and counted as a baseline error step."""
    _, a_recs, _ = base
    rec = next(r for r in a_recs if r["outcome"]["end"] == "checkout")
    _refuse_first(monkeypatch, rec["steps"][1]["action"])
    lied = _with_error_step(rec, 1)
    lied["outcome"]["end"] = "step_cap"                               # the end-state check will want a rebuild
    f = _find(lied)
    assert f is not None and f.kind == "baseline_error_steps" and f.step == 1 and len(f.history) == 1
    assert f.seen is not None and f.seen.seen_ids("/index.html")


class NoCalls:
    def complete(self, *a, **k):
        raise AssertionError("a relabel-only edit must make no model call")


@slow
def test_a_relabel_only_edit_makes_zero_model_calls_even_with_baseline_error_steps(base, tmp_path, monkeypatch):
    """The rehearsal's finding: ``rename-classes`` re-ran 4 sessions (20 model calls) from their baseline error
    steps. Baseline error steps are replayed now, so a relabel-only edit costs nothing; a baseline session that
    ENDED in an error is still excluded (no B record) and reported."""
    path, a_recs, _ = base
    target = next(r for r in a_recs if r["outcome"]["end"] == "checkout")["steps"][1]["action"]
    recs, n_err_steps = [], 0
    for r in a_recs:
        ks = [k for k, x in enumerate(r["steps"]) if x["action"] == target]
        if ks:
            r, n_err_steps = _with_error_step(r, ks[0]), n_err_steps + 1
        recs.append(copy.deepcopy(r))
    assert n_err_steps >= 2
    ended = recs[0]["session_id"]
    recs[0]["outcome"] = {**recs[0]["outcome"], "end": "error"}       # one baseline session ENDED in an error
    new = tmp_path / "base.jsonl"
    new.write_text("".join(json.dumps(r) + "\n" for r in recs))
    BL.meta_path(new).write_text(BL.meta_path(path).read_text())
    monkeypatch.setattr(BL._orch._logger(), "read_jsonl",
                        lambda p: (json.loads(x) for x in open(p).read().splitlines() if x.strip()))

    _refuse_first(monkeypatch, target)       # on the replay too, as on the baseline recorded above

    edit = V.load_edit(STORE.root / "edits" / "rename-classes.edit.js")
    out = tmp_path / "b.jsonl"
    summ = run(BL.compare_edit(STORE, edit, new, llm=NoCalls(), out_path=out, concurrency=4, apply_fn=_unsafe, **KW))
    assert summ.failed == [] and summ.calls_made == 0 and summ.forked == 0 and summ.baseline_error_steps == 0
    assert summ.never_exposed == len(recs) - 1 and summ.baseline_errors == [ended]
    b = list(json.loads(x) for x in out.read_text().splitlines())
    assert len(b) == len(recs) - 1 and all(r["usage"]["calls"] == 0 for r in b)
    assert ended.rsplit("/", 1)[0] not in {r["session_id"].rsplit("/", 1)[0] for r in b}     # excluded: no B record
    assert sum(1 for r in b if any(x.get("error") for x in r["steps"])) == n_err_steps - (
        1 if any(x.get("error") for x in recs[0]["steps"]) else 0)


@slow
def test_the_replay_page_is_closed_if_anything_raises_before_run_session(base, tmp_path, monkeypatch):
    path, _, _ = base
    seen = []

    def factory():
        from ecosim.world.browser import Browser
        b = Browser()
        seen.append(b)
        return b

    def boom(d):
        raise ValueError("bad state")
    monkeypatch.setattr(BL.MentalState, "from_dict", staticmethod(boom))
    edit = V.load_edit(STORE.root / "edits" / "vague-cta.edit.js")
    summ = run(BL.compare_edit(STORE, edit, path, llm=CohortLLM(), out_path=tmp_path / "b.jsonl", concurrency=4,
                               apply_fn=_unsafe, browser_factory=factory, **KW))
    assert summ.failed and "bad state" in summ.failed[0]["error"]
    assert seen and not seen[0]._handles
