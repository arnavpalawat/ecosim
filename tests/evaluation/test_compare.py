"""Quick tests for the one-command compare (fake backend: no browser, no model, no Modal)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from ecosim.evaluation import compare as C
from ecosim.evaluation import scorer, test2
from ecosim.infrastructure.spend import ALLOCATIONS, Meter
from ecosim.simulation import episode_logger


@pytest.fixture(autouse=True)
def plain_reader(monkeypatch):
    """The fake writes plain JSON lines; read them without the schema validator."""
    def read(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    monkeypatch.setattr(episode_logger, "read_jsonl", read)


def lines(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def idx(pid: str) -> int:
    return int(pid.rsplit("p", 1)[1])


def record(persona, version, edit, first, crowd, seed, exposed=True, end=None):
    pid = persona["persona_id"]
    steps = [{"step": k, "url": "/products/x.html", "section": f"s-{k}", "page_hash": "pv-x",
              "action": {"type": "scroll_to", "target": f"s-{k}"},
              "target": {"id": f"s-{k}", "role": "section", "text": f"Heading {k}"}} for k in range(3)]
    return {"schema_version": "1.0", "model": "fake-model", "prompt_commit": "abc1234",
            "session_id": f"{crowd}/{pid}/{version}", "crowd_id": crowd, "store": "fake-store",
            "page_version": version, "edit": edit, "seed": seed, "persona": persona, "steps": steps,
            "first_exposure_step": 1 if edit and exposed else None,
            "usage": {"calls": 3, "usd": 0.001, "prompt_tokens": 1, "cached_tokens": 0, "completion_tokens": 1},
            "outcome": {"end": end or ("checkout" if first else "leave"), "step": 2, "section": "s-2",
                        "first_step": first, "first_step_at": 1 if first else None, "add_to_cart": first,
                        "add_to_cart_at": 2 if first else None, "reached_checkout": first}}


def base_first(i: int) -> bool:
    return i % 2 == 0


# what each fake edit does to a shopper's first step (i = persona index)
EFFECTS = {"worse": lambda i: base_first(i) and i % 4 != 0,          # half of the takers stop
           "better": lambda i: base_first(i) or i % 4 == 1,          # half of the non-takers start
           "same": base_first,
           "flip": lambda i: (not base_first(i)) if i % 10 < 2 else base_first(i)}   # balanced noise


class Interrupted(Exception):
    pass


class Fake:
    """The backend's methods, on plain JSON files. ``edits``: {name: effect key}."""

    def __init__(self, edits=None, *, guard=None, changed=None, freeze=None, models=("fake-model",), meter=None,
                 session_usd=0.0, crash_on_compare=None, stop_on_compare=None, store_problems=(), hashes=None,
                 noise="flip", allocation=C.ADHOC):
        self.edit_map = dict(edits or {"worse": "worse"})
        self.guard, self.changed, self.freeze = guard or {}, changed or {}, freeze or {"state": "dev", "why": "test"}
        self.models, self.meter, self.session_usd, self.allocation = models, meter, session_usd, allocation
        self.crash_on_compare, self.stop_on_compare = crash_on_compare, stop_on_compare
        self._store_problems, self.hashes, self.noise = list(store_problems), hashes or {}, noise
        self.model, self.prompt_commit = "fake-model", "abc1234"
        self.calls, self.n_compare = [], 0

    def _charge(self, n):
        if self.meter is not None and self.session_usd and n:
            self.meter.charge_gpu_seconds(self.allocation, n * self.session_usd * 3600 / 4.29, "fake")

    def _append(self, path, recs):
        with open(path, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def load(self):
        self.calls.append(("load",))

    def edits(self):
        return {n: self.hashes.get(n, f"sha256:{n}") for n in self.edit_map}

    def goals(self):
        return ["I want a print for the hallway", "I need a warm throw"]

    def identity(self):
        return {"store": "fake-store", "store_fingerprint": "sha256:store", "goals_sha256": "sha256:goals"}

    def store_problems(self):
        self.calls.append(("store",))
        return self._store_problems

    async def edit_check(self, name):
        self.calls.append(("guard", name))
        return {"problems": self.guard.get(name, []), "changed": self.changed.get(name, 2)}

    def prompt_freeze(self, dev=False):
        self.calls.append(("freeze", dev))
        if isinstance(self.freeze, Exception):
            raise self.freeze
        return self.freeze

    def endpoint_models(self):
        self.calls.append(("endpoint",))
        return list(self.models)

    async def record_baseline(self, personas, out_path, crowd_id, stamp=None):
        self.calls.append(("baseline", len(personas)))
        mp = Path(str(out_path) + ".meta.json")
        if not mp.exists():
            mp.write_text(json.dumps({"crowd_id": crowd_id, "persona_ids": [p.persona_id for p in personas],
                                      **(stamp or {})}))
        done = {r["persona"]["persona_id"] for r in lines(out_path)}
        new = [record(p.to_dict(), "A", None, base_first(i), crowd_id, 100 + i)
               for i, p in enumerate(personas) if p.persona_id not in done]
        self._charge(len(new))
        self._append(out_path, new[::-1])                    # completion order is not sampled order
        return {"stopped": None, "failed": 0}

    async def rerun(self, personas, out_path, crowd_id, seed):
        self.calls.append(("rerun", crowd_id, len(personas), seed))
        done = {r["persona"]["persona_id"] for r in lines(out_path)}
        new = [record(p.to_dict(), "A", None, EFFECTS[self.noise](idx(p.persona_id)), crowd_id, 900 + i)
               for i, p in enumerate(personas) if p.persona_id not in done]
        self._charge(len(new))
        self._append(out_path, new)
        return {"stopped": None, "failed": 0}

    async def compare(self, edit, baseline_path, out_path, n_pairs):
        self.calls.append(("compare", edit, n_pairs))
        self.n_compare += 1
        if self.stop_on_compare and self.n_compare >= self.stop_on_compare:
            return {"stopped": "budget", "failed": 0}
        meta = json.loads(Path(str(baseline_path) + ".meta.json").read_text())
        by = {r["persona"]["persona_id"]: r for r in lines(baseline_path)}
        base = [by[i] for i in meta["persona_ids"] if i in by][:n_pairs]
        done = {r["persona"]["persona_id"] for r in lines(out_path)}
        new = [record(r["persona"], "B", edit, EFFECTS[self.edit_map[edit]](idx(r["persona"]["persona_id"])),
                      r["crowd_id"], r["seed"], exposed=idx(r["persona"]["persona_id"]) % 5 != 4)
               for r in base if r["persona"]["persona_id"] not in done]
        if self.crash_on_compare and self.n_compare >= self.crash_on_compare:
            self._append(out_path, new[:len(new) // 2])      # some sessions were written before the crash
            raise Interrupted("killed")
        self._charge(len(new))
        self._append(out_path, new)
        return {"stopped": None, "failed": 0, "calls_made": 3 * len(new), "usd_spent": 0.0,
                "never_exposed": sum(1 for r in new if r["first_exposure_step"] is None),
                "exposed": sum(1 for r in new if r["first_exposure_step"] is not None)}


@pytest.fixture
def store_dir(tmp_path):
    d = tmp_path / "store"
    d.mkdir()
    return str(d)


def cfg(tmp_path, store_dir, **kw):
    d = dict(store=store_dir, edits=("worse.edit.js",), out_dir=str(tmp_path / "out"), max_usd=5.0, pairs=300,
             n_boot=200, rung0_path=str(tmp_path / "no-rung0.json"))
    d.update(kw)
    return C.CompareConfig(**d)


def run(c, be, **kw):
    return asyncio.run(C.run_compare(c, be, log=lambda s: None, **kw))


def report(c):
    d = Path(c.out_dir)
    return (d / "report.md").read_text(), json.loads((d / "report.json").read_text())


def sessions(be):
    return [x for x in be.calls if x[0] in ("baseline", "compare", "rerun")]


# ------------------------------------------------------------------------------------------------- refusals

def test_refuses_a_url_store_before_touching_the_backend(tmp_path):
    for url in ("https://shop.example.com", "www.example.com/store", "http://127.0.0.1:8000"):
        be = Fake()
        out = run(cfg(tmp_path, url), be)
        assert out.status == "refused" and "URL" in out.message and "live store" in out.message
        assert be.calls == []
    log = test2.read_run_log(tmp_path / "out")
    assert [e["event"] for e in log] == ["start", "end"] * 3 and log[-1]["status"] == "refused"   # still logged
    assert not (tmp_path / "out" / "report.md").exists()


def test_refuses_an_edit_the_guard_rejects(tmp_path, store_dir):
    be = Fake(guard={"worse": ["/products/x.html: hidden text added (text): 'buy now'"]})
    out = run(cfg(tmp_path, store_dir), be)
    assert out.status == "refused" and "edit guard" in out.message and "hidden text added" in out.message
    assert sessions(be) == [] and ("endpoint",) not in be.calls


def test_refuses_an_edit_that_changes_nothing_the_reader_sees(tmp_path, store_dir):
    be = Fake(changed={"worse": 0})
    out = run(cfg(tmp_path, store_dir), be)
    assert out.status == "refused" and "does not change anything the page reader sees" in out.message
    assert sessions(be) == []


def test_refuses_a_store_that_does_not_validate(tmp_path, store_dir):
    out = run(cfg(tmp_path, store_dir), Fake(store_problems=["price mismatch on /products/x.html"]))
    assert out.status == "refused" and "does not validate" in out.message and "price mismatch" in out.message


def test_refuses_a_drifted_prompt_even_with_dev(tmp_path, store_dir):
    drift = test2.Test2Error("the prompt or its settings differ from the freeze; refusing to run. DRIFT since the "
                             "freeze: file ecosim/cognition/prompts.py: changed")
    for dev in (False, True):
        be = Fake(freeze=drift)
        out = run(cfg(tmp_path, store_dir, dev=dev), be)
        assert out.status == "refused" and "differ from the freeze" in out.message and "prompts.py" in out.message
        assert sessions(be) == [] and ("freeze", dev) in be.calls


def test_the_real_freeze_check_needs_dev_when_there_is_no_freeze_record(tmp_path):
    with pytest.raises(test2.Test2Error, match="not frozen"):
        C.check_prompt_freeze(False, root=tmp_path)
    assert C.check_prompt_freeze(True, root=tmp_path)["state"] == "dev"


def test_refuses_an_over_budget_plan_and_says_what_would_fit(tmp_path, store_dir):
    be = Fake()
    out = run(cfg(tmp_path, store_dir, max_usd=3.0), be)
    # 300 baseline + 250 edit sessions x 20 steps x $0.000304 = $3.34, plus $0.30 cold start and idle tail
    assert out.status == "refused" and "worst case" in out.message and "$3.64" in out.message
    assert "Raise --max-usd to at least $3.64" in out.message and "lower --pairs to about" in out.message
    assert sessions(be) == [] and ("endpoint",) not in be.calls
    assert run(cfg(tmp_path, store_dir, max_usd=3.65), Fake()).status == "complete"


def test_refuses_the_wrong_model_at_the_endpoint(tmp_path, store_dir):
    be = Fake(models=("some-other-model",))
    out = run(cfg(tmp_path, store_dir), be)
    assert out.status == "refused" and "not the expected model 'fake-model'" in out.message and sessions(be) == []


def test_unknown_allocation_is_refused_and_adhoc_leaves_the_registered_budget_alone(tmp_path, store_dir):
    with pytest.raises(C.CompareError, match="unknown allocation"):
        C.run_meter(cfg(tmp_path, store_dir, allocation="made-up"), ledger=tmp_path / "l.jsonl")
    m = C.run_meter(cfg(tmp_path, store_dir, max_usd=2.0), ledger=tmp_path / "l.jsonl")
    assert m.allocations[C.ADHOC] == pytest.approx(2.0) and C.ADHOC not in ALLOCATIONS
    assert {k: m.allocations[k] for k in ALLOCATIONS} == ALLOCATIONS
    # a pre-registered allocation is never raised above its own cap, and --max-usd binds below it
    assert C.run_meter(cfg(tmp_path, store_dir, max_usd=99.0, allocation="reserve"),
                       ledger=tmp_path / "l.jsonl").allocations["reserve"] == ALLOCATIONS["reserve"]
    assert C.run_meter(cfg(tmp_path, store_dir, max_usd=1.0, allocation="reserve"),
                       ledger=tmp_path / "l.jsonl").allocations["reserve"] == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------------- order, resume

def test_stage_order_checks_then_baseline_then_each_edit_pilot_first_then_noise(tmp_path, store_dir):
    be = Fake({"worse": "worse", "same": "same"})
    c = cfg(tmp_path, store_dir, edits=("a", "b"), noise_check=True, max_usd=8.0)
    out = run(c, be)
    assert out.status == "complete", out.message
    kinds = [x[0] for x in be.calls]
    assert kinds[:6] == ["load", "store", "freeze", "guard", "guard", "endpoint"]
    s = sessions(be)
    assert s[0] == ("baseline", 300)
    assert s[1] == ("compare", "worse", 100)                       # the blinded pilot: the first 100 shoppers
    assert s[2][:2] == ("compare", "worse") and 100 < s[2][2] <= 250   # then the rest, at the count the pilot set
    k = next(i for i, x in enumerate(s) if x[:2] == ("compare", "same"))
    assert s[k] == ("compare", "same", 100) and all(x[1] == "worse" for x in s[1:k])
    assert s[-1] == ("rerun", C.NOISE_CROWD, 100, 1)               # other seeds: seed + 1
    assert [r.stage for r in out.stages] == ["baseline", "edit:worse", "edit:same", "noise-check"]
    assert (Path(c.out_dir) / "report.md").exists() and (Path(c.out_dir) / "checks.json").exists()


def test_resume_after_an_interruption_continues_without_redrawing(tmp_path, store_dir):
    c = cfg(tmp_path, store_dir)
    d = Path(c.out_dir)
    with pytest.raises(Interrupted):
        run(c, Fake(crash_on_compare=1))
    base_bytes = (d / "baseline.jsonl").read_bytes()
    part = (d / "edit-worse.jsonl").read_bytes()
    assert (d / "baseline.done.json").exists() and not (d / "edit-worse.done.json").exists()
    assert 0 < len(lines(d / "edit-worse.jsonl")) < 100
    log = test2.read_run_log(d)
    assert log[-1]["event"] == "end" and log[-1]["status"] == "crashed"

    be = Fake()
    out = run(c, be)
    assert out.status == "complete"
    assert ("baseline", 300) not in be.calls                        # the finished stage was not touched
    assert (d / "baseline.jsonl").read_bytes() == base_bytes
    assert (d / "edit-worse.jsonl").read_bytes().startswith(part)   # the partial stage was continued, not redrawn
    ids = [r["session_id"] for r in lines(d / "edit-worse.jsonl")]
    assert len(ids) == len(set(ids))
    md, j = report(c)
    assert j["redrawn_stages"] == [] and len([e for e in j["invocations"] if e["event"] == "start"]) == 2
    assert "`crashed`" in md

    again = Fake()
    assert run(c, again).status == "complete" and sessions(again) == []     # a third run runs no session at all
    assert [r.status for r in run(c, Fake()).stages] == ["cached", "cached"]
    assert len([e for e in test2.read_run_log(d) if e["event"] == "start"]) == 4    # every invocation is logged


def test_resume_under_other_settings_is_refused(tmp_path, store_dir):
    c = cfg(tmp_path, store_dir)
    assert run(c, Fake()).status == "complete"
    out = run(cfg(tmp_path, store_dir, seed=7), Fake())
    assert out.status == "refused" and "other settings" in out.message and "seed" in out.message
    out = run(c, Fake(hashes={"worse": "sha256:edited-since"}))
    assert out.status == "refused" and "its file changed" in out.message
    be = Fake({"worse": "worse", "better": "better"})               # a NEW edit is a new stage; the old one stays
    out = run(cfg(tmp_path, store_dir, edits=("a", "b")), be)
    assert out.status == "complete" and [x[1] for x in sessions(be)] == ["better", "better"]


def test_a_deleted_stage_shows_as_redrawn(tmp_path, store_dir):
    c = cfg(tmp_path, store_dir)
    run(c, Fake())
    for f in Path(c.out_dir).glob("edit-worse.*"):
        f.unlink()
    run(c, Fake())
    md, j = report(c)
    assert [x["stage"] for x in j["redrawn_stages"]] == ["edit:worse"] and "RE-DRAWN STAGES" in md


# ------------------------------------------------------------------------------------------------- budget

def test_budget_stop_lands_before_the_stage_that_could_exceed_it(tmp_path, store_dir):
    c = cfg(tmp_path, store_dir, max_usd=4.0)
    meter = C.run_meter(c, ledger=tmp_path / "ledger.jsonl", clock=lambda: 0.0)
    be = Fake(meter=meter, session_usd=0.01)              # measured: $0.01 per session, 1.6x the plan's $0.00608
    out = run(c, be, meter=meter)
    assert out.status == "budget_stop" and "stopped before edit:worse" in out.message
    assert "Nothing of this stage ran" in out.message and "measured $0.01000" in out.message
    assert [x[0] for x in sessions(be)] == ["baseline"]   # the edit stage never started
    d = Path(c.out_dir)
    assert not (d / "edit-worse.jsonl").exists() and (d / "baseline.done.json").exists()
    assert C.run_spent(d) == pytest.approx(3.0) and meter.spent(C.ADHOC) == pytest.approx(3.0)
    md, j = report(c)
    assert j["status"] == "budget_stop" and j["edits"]["worse"]["verdict"]["key"] == "not_scored"
    assert C.VERDICT_TEXT["not_scored"] in md and j["cost"]["gpu_usd_total"] == pytest.approx(3.0)

    # more budget: the same directory continues; the cap is the NEW limit minus what the directory already spent
    c2 = cfg(tmp_path, store_dir, max_usd=6.0)
    m2 = C.run_meter(c2, ledger=tmp_path / "ledger.jsonl", clock=lambda: 0.0)
    assert m2.allocations[C.ADHOC] == pytest.approx(6.0)
    be2 = Fake(meter=m2, session_usd=0.01)
    assert run(c2, be2, meter=m2).status == "complete" and ("baseline", 300) not in be2.calls
    assert C.run_spent(d) <= 6.0


def test_a_budget_stop_inside_a_stage_leaves_it_incomplete_and_unscored(tmp_path, store_dir):
    c = cfg(tmp_path, store_dir)
    out = run(c, Fake(stop_on_compare=2))
    assert out.status == "incomplete" and "budget exhausted during edit worse" in out.message
    d = Path(c.out_dir)
    assert (d / "edit-worse.incomplete.json").exists() and not (d / "edit-worse.done.json").exists()
    md, j = report(c)
    assert j["edits"]["worse"]["scored"] is False and C.VERDICT_TEXT["not_scored"] in md


def test_the_meter_itself_caps_the_run_at_max_usd(tmp_path, store_dir):
    from ecosim.infrastructure.spend import BudgetExceeded
    m = C.run_meter(cfg(tmp_path, store_dir, max_usd=0.5), ledger=tmp_path / "l.jsonl", clock=lambda: 0.0)
    m.charge_gpu_seconds(C.ADHOC, 0.4 * 3600 / 4.29)
    with pytest.raises(BudgetExceeded):
        m.charge_gpu_seconds(C.ADHOC, 0.2 * 3600 / 4.29)


# ------------------------------------------------------------------------------------------------- the report

def hand_count(c, edit):
    """First-step counts straight from the session files, for the personas the edit's stage attempted."""
    d = Path(c.out_dir)
    ids = json.loads((d / f"edit-{edit}.done.json").read_text())["persona_ids"]
    a = {r["persona"]["persona_id"]: r for r in lines(d / "baseline.jsonl")}
    b = {r["persona"]["persona_id"]: r for r in lines(d / f"edit-{edit}.jsonl")}
    assert sorted(b) == sorted(ids)
    fa = sum(a[i]["outcome"]["first_step"] for i in ids)
    fb = sum(b[i]["outcome"]["first_step"] for i in ids)
    return len(ids), fa, fb


def test_verdict_words_for_a_clear_negative_a_clear_positive_and_a_null(tmp_path, store_dir):
    be = Fake({"worse": "worse", "better": "better", "same": "same"})
    c = cfg(tmp_path, store_dir, edits=("a", "b", "c"), max_usd=9.0)
    assert run(c, be).status == "complete"
    md, j = report(c)
    want = {"worse": ("less", "LESS often"), "better": ("more", "MORE often"), "same": ("none", "No detectable")}
    for name, (key, words) in want.items():
        e = j["edits"][name]
        assert e["verdict"]["key"] == key and words in e["verdict"]["text"], name
        assert e["verdict"]["text"] == C.verdict_text(key) and f"**{e['verdict']['text']}**" in md
        assert e["verdict"]["text"].startswith(("Simulated shoppers", "No detectable difference"))
        n, fa, fb = hand_count(c, name)
        fs = e["first_step"]
        assert fs["n"] == n and fs["rate_a"] == pytest.approx(fa / n) and fs["rate_b"] == pytest.approx(fb / n)
        assert fs["diff"] == pytest.approx((fb - fa) / n)
        assert e["verdict"]["holm_family"] == 3
        x = e["exposure"]
        assert x["b_exposed"] + x["b_never_exposed"] == n and x["b_never_exposed"] == sum(
            1 for r in lines(Path(c.out_dir) / f"edit-{name}.jsonl") if r["first_exposure_step"] is None)
        assert e["exposed_only"]["n"] == x["b_exposed"]
    assert "That is not evidence that the two pages perform the same." in md
    assert "SECONDARY, descriptive only" in md and "secondary outcome, not adjusted" in md
    assert j["edits"]["same"]["first_step"]["diff"] == 0 and j["edits"]["worse"]["first_step"]["ci"][1] < 0
    assert "Left from it" in md and "`Heading 2`" in md                # the funnel by section, where shoppers left
    assert j["sections"]["A"][0]["sessions_reached"] == 300 and j["funnel"]["B:worse"]["sessions"] == hand_count(c, "worse")[0]


def test_report_carries_the_label_and_the_limits_block_verbatim(tmp_path, store_dir):
    c = cfg(tmp_path, store_dir)
    run(c, Fake())
    md, j = report(c)
    assert C.LABEL == "mock store, simulated shoppers, no human data" == scorer.MOCK_LABEL
    assert f"**{C.LABEL}**" in md and md.rstrip().endswith(C.LABEL + ".") and j["label"] == C.LABEL
    block = ("- The simulator has not been validated against real visitors.\n"
             "- A simulated difference is a hypothesis to test with real traffic, not a prediction.\n")
    assert C.NOT_SHOWN.startswith(block) and "## What this does not show\n\n" + C.NOT_SHOWN in md
    assert j["not_shown"] == C.NOT_SHOWN
    assert C.RUNG0_MISSING in md and "have not been run" in C.RUNG0_MISSING and j["rung0"]["present"] is False
    assert C.NOISE_SKIPPED in md and "recommended" in C.NOISE_SKIPPED and j["noise_check"]["state"] == "not_run"
    assert C.DEV_LABEL in md and j["dev"] is True and "NOT frozen (dev)" in md
    for word in ("fake-model", "abc1234", "sha256:worse", "sha256:goals", "run_log.jsonl", "Seeds: persona sample 0"):
        assert word in md, word
    assert j["provenance"]["seeds"] == {**j["provenance"]["seeds"], "persona_sample": 0, "noise_check": 1}


def test_report_states_the_rung0_verdict_when_that_report_exists(tmp_path, store_dir):
    r0 = tmp_path / "rung0.json"
    r0.write_text(json.dumps({"overall": "NO-GO"}))
    c = cfg(tmp_path, store_dir, rung0_path=str(r0))
    run(c, Fake())
    md, j = report(c)
    assert "state the overall verdict `NO-GO`" in md and j["rung0"]["overall"] == "NO-GO"
    assert C.RUNG0_MISSING not in md
    r0.write_text("not json")
    assert C.rung0_statement(c)["text"] == C.RUNG0_UNREADABLE


def test_noise_check_reports_the_identical_page_difference(tmp_path, store_dir):
    c = cfg(tmp_path, store_dir, noise_check=True)
    assert run(c, Fake(noise="flip")).status == "complete"
    md, j = report(c)
    n = j["noise_check"]
    d = Path(c.out_dir)
    a = {r["persona"]["persona_id"]: r["outcome"]["first_step"] for r in lines(d / "baseline.jsonl")}
    b = {r["persona"]["persona_id"]: r["outcome"]["first_step"] for r in lines(d / "noise-check.jsonl")}
    assert n["state"] == "done" and n["first_step"]["n"] == len(b) == 100
    changed = sum(1 for k in b if a[k] != b[k])
    assert changed == 20 and n["first_step"]["discordance"] == pytest.approx(changed / 100)
    assert n["first_step"]["diff"] == pytest.approx(sum(b[k] - a[k] for k in b) / 100) and n["differs"] is False
    assert C.NOISE_EXPLAIN in md and "Against the noise check" in md and "20.0% of the 100 shoppers changed" in md
    assert C.NOISE_SKIPPED not in md and C.NOISE_DIFFERS not in md

    c2 = cfg(tmp_path, store_dir, noise_check=True, out_dir=str(tmp_path / "out2"))
    run(c2, Fake(noise="worse"))                       # the identical page differs from itself in one direction
    md2, j2 = report(c2)
    assert j2["noise_check"]["differs"] is True and md2.count(C.NOISE_DIFFERS) == 2


def test_sample_capped_by_pairs_is_complete_and_says_underpowered(tmp_path, store_dir):
    c = cfg(tmp_path, store_dir, pairs=40)
    assert run(c, Fake()).status == "complete"
    md, j = report(c)
    s = j["edits"]["worse"]["sample"]
    assert s["n_pairs"] == 40 and s["capped_by_pairs"] is True and "underpowered" in s["note"] and "underpowered" in md


# ------------------------------------------------------------------------------------------------- wording guard

CLAIMS = ["Customers will buy more with this edit.", "Your visitors would convert better.",
          "This edit will increase conversion.", "The simulator predicts a 4-point lift.",
          "Real shoppers are going to leave.", "Sales will rise.", "This proves the edit works.",
          "people are likely to add to cart"]


@pytest.mark.parametrize("claim", CLAIMS)
def test_a_claim_about_real_people_is_refused(claim):
    with pytest.raises(C.ClaimRefused):
        C.assert_conservative("# Report\n\n" + claim + "\n")


def test_no_fixed_sentence_makes_a_claim_and_every_verdict_is_about_simulated_shoppers():
    fixed = [C.NOT_SHOWN, C.NOISE_SKIPPED, C.NOISE_EXPLAIN, C.NOISE_DIFFERS, C.NOISE_INCOMPLETE, C.RUNG0_MISSING,
             C.RUNG0_UNREADABLE, C.RUNG0_PRESENT, C.DEV_LABEL, C.SECONDARY_NOTE, C.EXPOSED_NOTE, C.LABEL]
    for key in C.VERDICT_TEXT:
        for outcome in C.OUTCOME_PHRASE:
            t = C.verdict_text(key, outcome)
            fixed.append(t)
            assert "simulated" in t.lower() or key == "not_scored"
            assert "customer" not in t.lower() and " will " not in t
    C.assert_conservative("\n".join(fixed))
    # the only verdicts that exist
    assert set(C.VERDICT_TEXT) == {"more", "less", "none", "unusable", "not_scored"}
    assert C.verdict_key(0.2, 0.001, True) == "more" and C.verdict_key(-0.2, 0.001, True) == "less"
    assert C.verdict_key(0.2, 0.2, False) == "none" and C.verdict_key(0.0, 0.001, True) == "none"
    assert C.verdict_key(None, None, False) == "none"


def test_a_claim_cannot_reach_a_written_report_through_the_data(tmp_path, store_dir, monkeypatch):
    c = cfg(tmp_path, store_dir)
    run(c, Fake())                                      # data-derived strings are quoted, not prose: allowed
    md, _ = report(c)
    assert "`worse`" in md
    # if a claim ever got into the prose, the report is not written at all
    monkeypatch.setitem(C.VERDICT_TEXT, "less", "Customers will buy less with this edit ({phrase}).")
    c2 = cfg(tmp_path, store_dir, out_dir=str(tmp_path / "out2"))
    with pytest.raises(C.ClaimRefused):
        run(c2, Fake())
    assert not (Path(c2.out_dir) / "report.md").exists()


# ------------------------------------------------------------------------------------------------- plan, serving

def test_plan_numbers_for_the_default_one_edit_run(tmp_path, store_dir):
    be = Fake()
    out = run(cfg(tmp_path, store_dir, max_usd=10.0), be)
    p = out.plan
    by = {r.stage: r for r in p.rows}
    w = C.worst_step_usd(cfg(tmp_path, store_dir))
    assert w == pytest.approx(0.000304) and by["baseline"].sessions == 300 and by["edit:worse"].sessions == 250
    assert by["baseline"].usd_worst == pytest.approx(300 * 20 * w)
    assert by["edit:worse"].usd_worst == pytest.approx(250 * 20 * w)            # worst case: no reuse saving
    assert by["edit:worse"].usd_expected == pytest.approx(250 * 20 * 0.00027 * 0.5)
    assert p.overhead_usd == pytest.approx(251 * 4.29 / 3600) and p.calls == 11000
    assert p.worst == pytest.approx(11000 * w + p.overhead_usd) and p.fits and "FITS" in p.render()
    assert p.minutes == pytest.approx(11000 / 268 + 251 / 60)
    assert "outside the pre-registered $20.00 budget" in p.budget_note


def test_serve_commands_come_from_the_serving_doc_and_are_only_printed(capsys, monkeypatch):
    import ecosim_compare
    doc = (Path(__file__).resolve().parents[2] / "docs" / "serving.md").read_text()
    for model, s in C.SERVING.items():
        text = C.serve_commands(model)
        assert f"modal app stop -y {s['app']}" in text and "python -m modal deploy scripts/modal_vllm.py" in text
        assert s["app"] in doc and s["usd_per_second"] in doc and model in doc
        assert C.stop_command(model).startswith(f"modal app stop -y {s['app']}")
    assert "not in docs/serving.md" in C.serve_commands("mystery-model")
    assert "modal app stop -y <app>" in C.stop_command("mystery-model")
    monkeypatch.setenv("ECOSIM_LLM_MODEL", "Qwen/Qwen3-8B-FP8")
    monkeypatch.setattr(C, "run_compare", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
    assert ecosim_compare.main(["--print-serve-commands"]) == 0
    assert "modal app stop -y ecosim-vllm-8b" in capsys.readouterr().out
    src = (Path(ecosim_compare.__file__).read_text() + Path(C.__file__).read_text())
    assert "subprocess" not in src.replace("import subprocess", "") or "modal" not in src.split("subprocess.run")[-1][:200]


def test_cli_refuses_a_url_store_and_prints_the_stop_command(tmp_path, capsys, monkeypatch):
    import ecosim_compare
    monkeypatch.setenv("ECOSIM_SPEND_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv("ECOSIM_LLM_MODEL", "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8")
    rc = ecosim_compare.main(["--store", "https://shop.example.com", "--edit", "x.edit.js", "--out",
                              str(tmp_path / "o"), "--max-usd", "1"])
    err = capsys.readouterr().err
    assert rc == 2 and "refusing to run" in err and "URL" in err and "modal app stop -y ecosim-vllm" in err
