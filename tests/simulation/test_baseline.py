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
    args = dict(llm=None, out_path=path.with_name("b.jsonl"), model="fake", prompt_commit="abc1234")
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
                               model="m", prompt_commit="c"))


def _with_records(tmp_path):
    p = tmp_path / "old.jsonl"
    p.write_text('{"x": 1}\n')
    return p


# ------------------------------------------------------------------ slow: the real thing

slow = pytest.mark.slow
pytest.importorskip("playwright")
from tests.policy.test_llm_policy import LINE, Page, shopper  # noqa: E402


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
KW = dict(model="fake", prompt_commit="abc1234")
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
