"""What the full-scale dress rehearsal of the Test 2 runner found (2026-12-22), pinned with the fake backend of
``test_test2.py`` (no browser, no model, no Modal). One section per finding; the reader, executor and baseline
findings are tested next to their code (``tests/world``, ``tests/simulation/test_baseline.py``)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from ecosim.evaluation import scorer, stopping, test2
from test_test2 import Fake, cfg, lines, outdir, plain_reader, real_meter, record, run  # noqa: F401  (fixture)


def report(tmp_path):
    d = outdir(tmp_path)
    return (d / "report.md").read_text(), json.loads((d / "report.json").read_text())


def events(tmp_path, kind=None):
    ev = test2.read_run_log(outdir(tmp_path))
    return [e for e in ev if kind is None or e["event"] == kind]


# ------------------------------------------------------------------ 2. baseline errors: truthful exposure accounting

class Forks(Fake):
    """``compare`` as the real one reports it: copies carry ``forked_from.step == len(steps)`` and no model call;
    ``reran`` personas were re-run from a baseline error step although they never saw the change."""

    def __init__(self, reran=(), **kw):
        super().__init__(**kw)
        self.reran = set(reran)

    async def compare(self, edit, baseline_path, out_path, n_pairs):
        before = {r["persona"]["persona_id"] for r in lines(out_path)}
        s = await super().compare(edit, baseline_path, out_path, n_pairs)
        recs = lines(out_path)
        new = [r for r in recs if r["persona"]["persona_id"] not in before]
        counts = {"never_exposed": 0, "exposed": 0, "baseline_error_steps": 0}
        for r in new:
            pid = r["persona"]["persona_id"]
            rerun = pid in self.reran
            seen = r["first_exposure_step"] is not None
            r["forked_from"] = {"session_id": f"{r['crowd_id']}/{pid}/A", "step": 1 if (seen or rerun) else 3}
            r["usage"]["calls"] = 2 if (seen or rerun) else 0
            counts["exposed" if seen else "baseline_error_steps" if rerun else "never_exposed"] += 1
        Path(out_path).write_text("".join(json.dumps(r) + "\n" for r in recs))
        return {**s, **counts, "calls_made": sum(r["usage"]["calls"] for r in new)}


def test_the_exposure_table_counts_reruns_from_a_baseline_error_step_and_excluded_baseline_errors(tmp_path):
    reran = {"s20261222-p00010", "s20261222-p00011"}
    out = run(cfg(tmp_path), Forks(reran=reran, baseline_error_idx={3, 4, 5}))
    assert out.status == "complete", out.message
    md, j = report(tmp_path)
    x = j["exposure"]["rename-classes"]
    # 103 personas attempted: 3 whose baseline ENDED in an error (excluded, no B session), 100 with a B session
    assert x["sessions"] == 100 and x["baseline_errors"] == 3
    # 2 of the 100 were re-run although nobody saw the change: they are NOT counted as never exposed any more
    assert x["never_exposed"] == 98 and x["forked"] == 2 and x["baseline_error_steps"] == 2 and x["exposed"] == 0
    assert x["calls"] == 4
    assert "| rename-classes | 100 | 98 | 0 | 0 | 0 | 2 | 3 | 4 |" in md and "n/a (resumed)" not in md
    assert "Re-run from a baseline error step" in md and "Baseline ended in an error (excluded)" in md
    done = json.loads((outdir(tmp_path) / "edit-rename-classes.done.json").read_text())
    assert done["baseline_error_steps"] == 2 and done["baseline_errors"] == 3 and len(done["persona_ids"]) == 103


def test_a_relabel_only_edit_reports_zero_model_calls_and_every_session_as_a_copy(tmp_path):
    run(cfg(tmp_path), Forks())
    md, j = report(tmp_path)
    x = j["exposure"]["rename-classes"]
    assert x == {**x, "sessions": 100, "never_exposed": 100, "forked": 0, "calls": 0, "baseline_error_steps": 0}
    assert "| rename-classes | 100 | 100 | 0 | 0 | 0 | 0 | 0 | 0 |" in md


def test_the_fork_split_survives_a_stage_stopped_and_resumed(tmp_path):
    """The stage's counts are carried by its incomplete marker into the resume, so the split is not 'n/a'."""
    c = cfg(tmp_path)
    assert run(c, Forks(stop_after=3)).status == "incomplete"      # a budget stop inside hide-price's second draw
    inc = json.loads((outdir(tmp_path) / "edit-hide-price.incomplete.json").read_text())
    assert inc["exposed"] == 100 and inc["never_exposed"] == 0     # the pilot, done before the stop
    assert run(c, Forks()).status == "complete"
    _md, j = report(tmp_path)
    x = j["exposure"]["hide-price"]
    assert x["exposed"] == x["sessions"] > 100 and x["never_exposed"] == 0


# ------------------------------------------------------------------ 3. every invocation writes the report

def test_a_partial_stages_run_writes_the_report(tmp_path):
    c = cfg(tmp_path)
    out = run(c, Fake(), only=["baseline"])
    md, j = report(tmp_path)
    assert out.status == "partial" and out.report_md and j["status"] == "partial" and "**partial**" in md
    run(c, Fake(), only=["4a"])
    out = run(c, Fake(), only=["4b"])                              # the rehearsal's case: --stages 4b wrote nothing
    md, j = report(tmp_path)
    assert out.status == "partial" and out.report_md == str(outdir(tmp_path) / "report.md")
    assert j["scorer"]["results"]["mechanical"]["passed"] and "edit:hide-price" in j["stages"]
    assert j["stages"]["edit:paraphrase-copy"] is None             # 4c has not run


def test_the_headline_is_incomplete_while_any_stage_is_incomplete_even_for_a_report_only_run(tmp_path):
    c = cfg(tmp_path)
    assert run(c, Fake(stop_after=3)).status == "incomplete"       # hide-price is left incomplete
    be = Fake()
    out = run(c, be, only=["report"])
    md, j = report(tmp_path)
    assert be.calls == [] and out.status == "incomplete" and j["status"] == "incomplete"
    assert "**incomplete**: incomplete stage(s): edit:hide-price (budget exhausted during edit hide-price)" in md
    assert "partial" not in out.message
    # an earlier group re-requested alone: still incomplete, not "partial"
    assert run(c, Fake(), only=["baseline", "4a"]).status == "incomplete"
    assert run(c, Fake()).status == "complete"                     # finishing the stage clears it


def test_a_report_only_run_keeps_a_failed_4a_in_the_headline(tmp_path):
    c = cfg(tmp_path)
    assert run(c, Fake(null_mode="drift")).status == "stopped_4a"
    out = run(c, Fake(), only=["report"])
    assert out.status == "stopped_4a" and "4a did not pass" in out.message


# ------------------------------------------------------------------ 4. failed, never started, completed

class Breaker(Fake):
    """The crowd runner's failure breaker: the first ``fail`` personas of a batch fail, then the run stops, so the
    ``unstarted`` after them never start. Everything else completes."""

    def __init__(self, fail=6, unstarted=9, where="compare", **kw):
        super().__init__(**kw)
        self.n_fail, self.n_unstarted, self.where = fail, unstarted, where

    def _split(self, ids):
        return ids[:self.n_fail], ids[self.n_fail:self.n_fail + self.n_unstarted]

    async def record_baseline(self, personas, out_path, crowd_id, stamp=None):
        if self.where != "baseline":
            return await super().record_baseline(personas, out_path, crowd_id, stamp)
        failed, unstarted = self._split([p.persona_id for p in personas])
        self.fail_ids = set(failed) | set(unstarted)
        await super().record_baseline(personas, out_path, crowd_id, stamp)
        return {"stopped": "failures", "failed": len(failed),
                "failures": [{"session_id": f"{crowd_id}/{i}/A", "error": "Boom: x", "attempts": 2} for i in failed[:5]]}

    async def compare(self, edit, baseline_path, out_path, n_pairs):
        if self.where != "compare":
            return await super().compare(edit, baseline_path, out_path, n_pairs)
        meta = json.loads(Path(str(baseline_path) + ".meta.json").read_text())
        failed, unstarted = self._split(meta["persona_ids"][:n_pairs])
        self.edit_fail_ids = set(failed) | set(unstarted)
        s = await super().compare(edit, baseline_path, out_path, n_pairs)
        return {**s, "stopped": "failures", "failed": len(failed),
                "failures": [{"session_id": f"c/{i}/B", "error": "Boom: x", "attempts": 2} for i in failed[:5]]}


def test_an_edit_stopped_by_the_breaker_reports_failed_never_started_and_completed_separately(tmp_path):
    out = run(cfg(tmp_path), Breaker(fail=6, unstarted=9))
    assert out.status == "incomplete"
    assert "6 sessions failed (not written), 9 never started (the run stopped after repeated failures), 85 completed" \
        in out.message
    assert "15 sessions failed" not in out.message
    inc = json.loads((outdir(tmp_path) / f"edit-{test2.MECHANICAL}.incomplete.json").read_text())
    assert (inc["failed"], inc["never_started"], inc["completed"]) == (6, 9, 85) and inc["stopped_by"] == "failures"
    order = json.loads((outdir(tmp_path) / "baseline.jsonl.meta.json").read_text())["persona_ids"]
    assert inc["failed_ids"] == order[:5]                          # the runner names its first five failures
    assert inc["missing_ids"] == order[:15]
    md, _ = report(tmp_path)
    assert "6 sessions failed (not written), 9 never started" in md


def test_a_baseline_stopped_by_the_breaker_reports_the_three_counts(tmp_path):
    out = run(cfg(tmp_path), Breaker(fail=6, unstarted=9, where="baseline"))
    assert out.status == "incomplete"
    assert "6 of 300 sessions failed (not written), 9 never started (the run stopped after repeated failures), " \
           "285 completed" in out.message
    inc = json.loads((outdir(tmp_path) / "baseline.incomplete.json").read_text())
    assert (inc["failed"], inc["never_started"], inc["completed"], inc["sessions"]) == (6, 9, 285, 285)


# ------------------------------------------------------------------ 5. reduced sizes

class Live(Fake):
    """A fake with the real backend's size check (``LiveBackend.check_config``)."""

    def check_config(self, c):
        return test2.check_sizes(c)


def test_the_real_backend_has_the_size_check_and_the_plain_fake_does_not():
    be = test2.LiveBackend(None, None, model="m", prompt_commit="c")
    with pytest.raises(test2.Test2Error, match=r"mechanical_pairs=10 \(minimum 100\)"):
        be.check_config(test2.Test2Config(mechanical_pairs=10))
    assert be.check_config(test2.Test2Config()) == {}
    assert not hasattr(Fake(), "check_config")


def test_sizes_below_the_registered_minimums_are_refused_up_front_naming_each_minimum(tmp_path):
    be = Live()
    with pytest.raises(test2.Test2Error) as e:
        run(cfg(tmp_path, n_baseline=120, mechanical_pairs=10, null_pairs=100), be)
    msg = str(e.value)
    assert "n_baseline=120 (minimum 500)" in msg and "mechanical_pairs=10 (minimum 100)" in msg
    assert "null_pairs=100 (minimum 300)" in msg and "--dev" in msg and "determinism" not in msg
    assert be.calls == [] and not (outdir(tmp_path) / "run_log.jsonl").exists()      # before anything is written
    assert test2.check_sizes(test2.Test2Config()) == {}                              # the registered sizes pass


def test_sizes_that_cannot_work_are_refused_even_in_dev():
    with pytest.raises(test2.Test2Error, match="more than the baseline crowd"):
        test2.check_sizes(test2.Test2Config(n_baseline=40, null_pairs=40, determinism_pairs=50, mechanical_pairs=10,
                                            pilot_pairs=10, dev=True))
    with pytest.raises(test2.Test2Error, match="at least 1"):
        test2.check_sizes(test2.Test2Config(mechanical_pairs=0, dev=True))


def test_a_dev_run_scales_the_minimums_with_the_configured_sizes_and_says_so(tmp_path):
    """The rehearsal's case: ``mechanical_pairs=10`` finished its stage and was then scored 'incomplete (10 of
    100)'. In a dev run the minimums follow the configured sizes, and the report is labelled."""
    c = cfg(tmp_path, n_baseline=60, determinism_pairs=10, null_pairs=40, mechanical_pairs=10, pilot_pairs=10, dev=True)
    assert c.bounds("defect") == (10, 25) and c.bounds("neutral") == (10, 30) and c.neutral_cap == 30
    out = run(c, Live())
    assert out.status == "complete", out.message
    md, j = report(tmp_path)
    r = j["scorer"]["results"]
    assert r["mechanical"]["required_n"] == 10 and not r["mechanical"]["incomplete"] and r["mechanical"]["passed"]
    assert "incomplete (10 of 100" not in md
    assert r["aa"]["requested"] == 40 and r["aa"]["required"] == 36 and r["determinism"]["required"] == 9
    for e in test2.DEFECTS + test2.NEUTRAL:
        d = json.loads((outdir(tmp_path) / f"edit-{e}.done.json").read_text())
        lo, hi = (10, 25) if e in test2.DEFECTS else (10, 30)
        assert d["sample_size"]["minimum"] == lo and d["sample_size"]["cap"] == hi and lo <= d["n_pairs"] <= hi
        fam = r["defects" if e in test2.DEFECTS else "invariance"]["results"][e]
        assert not fam["incomplete"] and fam["required_n"] == d["target"]
    assert j["reduced_sizes"]["mechanical_pairs"] == {"configured": 10, "registered": 100}
    assert set(j["reduced_sizes"]) == set(test2.REGISTERED_SIZES)
    assert "REDUCED SIZES (development run" in md and "`mechanical_pairs` 10 (registered 100)" in md
    assert "mechanical check 10 pairs, defects 10 to 25 pairs, neutral edits 10 to 30" in md
    st = events(tmp_path, "start")[0]
    assert st["reduced_sizes"]["pilot_pairs"]["configured"] == 10 and st["args"]["mechanical_pairs"] == 10


def test_registered_sizes_use_the_registered_bounds_and_the_report_has_no_reduced_label(tmp_path):
    c = test2.Test2Config()
    assert c.bounds("defect") == scorer.DEFECT_BOUNDS and c.bounds("neutral") == scorer.INVARIANCE_BOUNDS
    assert (c.defect_cap, c.neutral_cap) == (250, 300)
    run(cfg(tmp_path, n_baseline=500), Fake())
    md, j = report(tmp_path)
    assert "REDUCED SIZES" not in md and j["reduced_sizes"] == {}
    assert j["scorer"]["results"]["mechanical"]["required_n"] == 100
    d = json.loads((outdir(tmp_path) / "edit-hide-price.done.json").read_text())
    assert (d["sample_size"]["minimum"], d["sample_size"]["cap"]) == scorer.DEFECT_BOUNDS


def test_the_scorer_and_pilot_flow_take_scaled_bounds_only_when_given():
    pairs = [(1, 1)] * 10                                          # no discordance: the formula wants 95 / 2 pairs
    reg = scorer.pilot_sample_size(pairs, "defect")
    assert (reg.minimum, reg.cap, reg.n, reg.clamped) == (100, 250, 100, "minimum")
    ss = scorer.pilot_sample_size(pairs, "defect", (10, 25))
    assert (ss.minimum, ss.cap, ss.n, ss.clamped, ss.inflated_n) == (10, 25, 25, "cap", reg.inflated_n)
    inv = scorer.pilot_sample_size(pairs, "invariance", (10, 30))
    assert (inv.minimum, inv.cap, inv.n, inv.clamped) == (10, 30, 10, "minimum")
    assert scorer.pilot_sample_size([(0, 1), (1, 0)] * 5, "invariance", (10, 30)).n == 30
    got = stopping.run_pilot_then_fixed(lambda n: pairs[:n], kind="neutral", pilot=10, bounds=(10, 30))
    assert got.target == 10 and got.n == 10 and not got.short
    assert stopping.run_pilot_then_fixed(lambda n: [(1, 1)] * n, kind="neutral", pilot=100).target == 100


def test_the_cli_takes_the_sizes_and_defaults_to_the_registered_ones(tmp_path, monkeypatch, capsys):
    import ecosim_test2
    seen = []
    monkeypatch.setattr(test2, "plan_test2", lambda c, **k: seen.append(c) or test2.Plan(c, [], 15, 0.0003, 0.0003, 1.0))
    assert ecosim_test2.main(["plan", "--remaining", "1"]) == 0
    assert {k: getattr(seen[0], k) for k in test2.REGISTERED_SIZES} == test2.REGISTERED_SIZES
    assert ecosim_test2.main(["plan", "--remaining", "1", "--mechanical-pairs", "10", "--n-baseline", "60"]) == 0
    assert seen[1].mechanical_pairs == 10 and seen[1].n_baseline == 60 and seen[1].pilot_pairs == 100


# ------------------------------------------------------------------ 6. stage spend from the run log's balances

class Killed(Fake):
    """Charges ``usd`` of GPU time to the ledger during the baseline, then the process dies (``BaseException``)
    or the stage stops short (a failed session), before or after part of the work."""

    def __init__(self, meter, usd, die=True, **kw):
        super().__init__(meter=meter, baseline_gpu_usd=usd, **kw)
        self.die = die

    async def record_baseline(self, personas, out_path, crowd_id, stamp=None):
        self.fail_ids = {p.persona_id for p in personas[150:]}     # half the crowd is on disk when it dies
        await super().record_baseline(personas, out_path, crowd_id, stamp)
        if self.die:
            raise SystemExit("killed")
        return {"stopped": None, "failed": len(self.fail_ids)}


def test_a_killed_invocations_gpu_time_is_in_the_stage_spend_and_the_cost_per_session(tmp_path):
    """The rehearsal's case: the spend file showed $0.104 against $0.161 in the ledger, so the cost per session,
    which every later budget check uses, came out a third low. Balances are logged at stage start, so nothing is
    kept in the dying process."""
    m, c = real_meter(tmp_path), cfg(tmp_path)

    class HardKill(Killed):          # SIGKILL: not even the interrupted stage's end line is written
        async def record_baseline(self, personas, out_path, crowd_id, stamp=None):
            try:
                await super().record_baseline(personas, out_path, crowd_id, stamp)
            except SystemExit:
                import os
                os.rename(outdir(tmp_path) / "run_log.jsonl", outdir(tmp_path) / "run_log.keep")
                raise

    with pytest.raises(SystemExit):
        run(c, HardKill(m, 0.057), meter=m, only=["baseline"])
    d = outdir(tmp_path)
    log_lines = (d / "run_log.keep").read_text().splitlines()      # what was on disk at the moment of the kill
    (d / "run_log.jsonl").write_text("\n".join(log_lines) + "\n")
    (d / "run_log.keep").unlink()
    assert [json.loads(x)["event"] for x in log_lines] == ["start", "stage_start"]
    out = run(c, Fake(meter=m, baseline_gpu_usd=0.104), meter=m, only=["baseline"])    # the resume finishes it
    assert out.status == "partial"
    done = json.loads((d / "baseline.done.json").read_text())
    assert done["gpu_usd"] == pytest.approx(0.161, rel=1e-6) == pytest.approx(m.spent(test2.ALLOCATION), rel=1e-6)
    assert done["usd_per_session"] == pytest.approx(0.161 / 300, rel=1e-6)             # not 0.104 / 300
    assert json.loads((d / "baseline.spend.json").read_text())["gpu_usd"] == pytest.approx(0.161, rel=1e-6)
    ev = events(tmp_path)
    assert [e["event"] for e in ev] == ["start", "stage_start", "start", "stage_start", "stage_end", "end"]
    assert ev[3]["resumed"] is True and ev[1]["resumed"] is False
    assert ev[1]["balance"]["spent"] == 0 and ev[4]["balance"]["spent"] == pytest.approx(0.161, rel=1e-6)
    md, j = report(tmp_path)
    assert j["stage_gpu_usd"]["baseline"] == pytest.approx(0.161, rel=1e-6) and "| baseline | complete | 300 |" in md
    assert "no end logged (killed or crashed)" in md


def test_an_interrupt_logs_the_stage_end_and_a_stopped_stage_keeps_its_spend(tmp_path):
    m, c = real_meter(tmp_path), cfg(tmp_path)
    with pytest.raises(SystemExit):
        run(c, Killed(m, 0.02), meter=m, only=["baseline"])
    ev = events(tmp_path)
    assert [e["event"] for e in ev] == ["start", "stage_start", "stage_end"] and ev[2]["status"] == "interrupted"
    assert run(c, Killed(m, 0.03, die=False), meter=m, only=["baseline"]).status == "incomplete"   # a failed session
    run(c, Fake(meter=m, baseline_gpu_usd=0.05), meter=m, only=["baseline"])
    done = json.loads((outdir(tmp_path) / "baseline.done.json").read_text())
    assert done["gpu_usd"] == pytest.approx(0.10, rel=1e-6)


def test_stage_spend_reads_only_the_log():
    b = lambda x: {"spent": x, "remaining": 11.5 - x}
    ev = [{"event": "start", "invocation": 1, "balance_before": b(1.0)},
          {"event": "stage_start", "invocation": 1, "stage": "baseline", "balance": b(1.0)},
          # killed: no stage_end, no end. Someone spent nothing in between; invocation 2 starts at 1.4
          {"event": "start", "invocation": 2, "balance_before": b(1.4)},
          {"event": "stage_start", "invocation": 2, "stage": "baseline", "balance": b(1.4)},
          {"event": "stage_end", "invocation": 2, "stage": "baseline", "balance": b(1.9)},
          {"event": "stage_start", "invocation": 2, "stage": "determinism", "balance": b(1.9)},
          {"event": "stage_end", "invocation": 2, "stage": "determinism", "balance": b(2.0)},
          {"event": "end", "invocation": 2, "balance_after": b(2.0)}]
    assert test2.stage_spend(ev, "baseline") == pytest.approx(0.9)      # 0.4 before the kill + 0.5 after
    assert test2.stage_spend(ev, "determinism") == pytest.approx(0.1)
    assert test2.stage_spend(ev, "null-symmetry") is None               # never started
    assert test2.stage_spend(ev[:2], "baseline") == 0.0                 # still open, nothing logged after it yet
    assert test2.stage_intervals(ev, "baseline") == [(b(1.0), b(1.4)), (b(1.4), b(1.9))]
    assert test2.stage_intervals(ev[:2], "baseline") == [(b(1.0), None)]


def test_stage_spend_asks_the_ledger_for_each_logged_interval_when_there_is_a_meter():
    """With a meter the dollars are the ledger's own rows between the logged snapshot times (``spent_between``)."""
    snap = lambda spent, t: {"spent": spent, "remaining": 11.5 - spent, "t": t}
    ev = [{"event": "stage_start", "invocation": 1, "stage": "baseline", "balance": snap(1.0, 100.0)},
          {"event": "start", "invocation": 2, "balance_before": snap(1.4, 200.0)},          # invocation 1 was killed
          {"event": "stage_start", "invocation": 2, "stage": "baseline", "balance": snap(1.4, 201.0)},
          {"event": "stage_end", "invocation": 2, "stage": "baseline", "balance": snap(1.9, 300.0)},
          {"event": "stage_start", "invocation": 3, "stage": "determinism", "balance": snap(1.9, 400.0)}]
    asked = []

    class Ledger:
        def spent_between(self, alloc, t0, t1=None):
            asked.append((alloc, t0, t1))
            return {(100.0, 200.0): 0.4, (201.0, 300.0): 0.5, (400.0, None): 0.07}[(t0, t1)]
    assert test2.stage_spend(ev, "baseline", Ledger(), "test2") == pytest.approx(0.9)
    assert asked == [("test2", 100.0, 200.0), ("test2", 201.0, 300.0)]
    assert test2.stage_spend(ev, "determinism", Ledger(), "test2") == pytest.approx(0.07)   # open: counted up to now
    assert test2.stage_spend(ev, "determinism") is not None and test2.stage_spend(ev, "determinism") == 0.0
    no_ledger = [{"event": "stage_start", "invocation": 1, "stage": "baseline", "balance": None}]
    assert test2.stage_spend(no_ledger, "baseline") is None


def test_an_older_output_directory_falls_back_to_its_spend_file(tmp_path):
    r = test2._Run(cfg(tmp_path), Fake(), remaining_fn=lambda: 11.5, log=lambda s: None)
    assert r.stage_gpu_usd("baseline") is None
    r.spend_file("baseline").write_text(json.dumps({"stage": "baseline", "gpu_usd": 0.25}))
    assert r.stage_gpu_usd("baseline") == 0.25


# ------------------------------------------------------------------ 7. the plan's reuse columns, the measured reuse

def test_plan_prints_three_reuse_columns_and_says_which_fit():
    plan = test2.plan_test2(test2.Test2Config())
    by = {rc["reuse"]: rc for rc in plan.reuse_cases}
    assert [rc["reuse"] for rc in plan.reuse_cases] == [0.5, 0.8, 1.0]
    assert by[0.5]["worst"] == pytest.approx(7.866, abs=1e-3) and by[0.8]["worst"] == pytest.approx(10.26, abs=1e-3)
    assert by[1.0]["worst"] == pytest.approx(11.856, abs=1e-3)
    assert (by[0.5]["fits"], by[0.8]["fits"], by[1.0]["fits"]) == (True, True, False)
    assert by[0.8]["left"] == pytest.approx(11.5 - by[0.8]["worst"])
    for rc in plan.reuse_cases:
        assert sum(rc["stage_usd"]) == pytest.approx(rc["worst"]) and len(rc["stage_usd"]) == len(plan.stages)
    txt = plan.render()
    head = next(x for x in txt.splitlines() if "reuse 0.5" in x and "reuse 0.8" in x and "reuse 1.0" in x)
    assert head.split() == ["stage", "worst", "pairs", "reuse", "0.5", "reuse", "0.8", "reuse", "1.0"]
    fits = next(x for x in txt.splitlines() if x.startswith("fits the allocation"))
    assert fits.split()[3:] == ["FITS", "FITS", "DOES", "NOT", "FIT"]
    total = next(x for x in txt.splitlines() if x.startswith("TOTAL ") and "10.26" in x)
    assert total.split() == ["TOTAL", "7.87", "10.26", "11.86"]
    assert "uses the reuse it MEASURES" in txt and "0.8 before any edit stage has run" in txt
    twenty = [v for k, v in plan.sensitivity.items() if "AND reuse 0.8" in k][0]
    assert twenty[0] == pytest.approx(13.68, abs=5e-3) and twenty[1] is False


class Costly(Fake):
    """Every stage charges the ledger: a from-scratch session costs ``per`` dollars, an edited one ``per`` times the
    edit's reuse."""

    def __init__(self, meter, per=0.001, reuse=None, **kw):
        super().__init__(meter=meter, **kw)
        self.per, self.reuse_by_edit = per, reuse or {}

    def _charge(self, usd):
        if usd > 0:
            self.meter.charge_gpu_seconds(test2.ALLOCATION, usd * 3600 / self.meter.prices.gpu_usd_per_hour, "fake")

    async def record_baseline(self, personas, out_path, crowd_id, stamp=None):
        self._charge(self.per * len(personas))
        return await super().record_baseline(personas, out_path, crowd_id, stamp)

    async def rerun(self, personas, out_path, crowd_id, seed):
        self._charge(self.per * len(personas))
        return await super().rerun(personas, out_path, crowd_id, seed)

    async def compare(self, edit, baseline_path, out_path, n_pairs):
        before = len(lines(out_path))
        s = await super().compare(edit, baseline_path, out_path, n_pairs)
        self._charge(self.per * self.reuse_by_edit.get(edit, 0.5) * (len(lines(out_path)) - before))
        return s


def test_the_budget_check_uses_the_highest_reuse_measured_so_far_and_0_8_before_any_edit(tmp_path):
    m = real_meter(tmp_path)
    be = Costly(m, reuse={test2.MECHANICAL: 0.3, "hide-price": 0.84, "vague-cta": 0.64})
    c = cfg(tmp_path)
    r = test2._Run(c, be, remaining_fn=lambda: 11.5, log=lambda s: None, meter=m)
    assert r.reuse() == (test2.FALLBACK_REUSE, "reuse 0.8 (no edit stage has been measured here yet)")
    assert run(c, be, meter=m, only=["baseline", "4a"]).status == "partial"
    assert r.reuse()[0] == 0.8                                      # the baseline is measured, no edit is
    assert r.measured()[0] == pytest.approx(0.001, rel=1e-6)
    assert run(c, be, meter=m, only=["4b"]).status == "partial"
    assert r.stage_reuse(f"edit:{test2.MECHANICAL}") == pytest.approx(0.3, rel=1e-6)
    assert r.stage_reuse("edit:hide-price") == pytest.approx(0.84, rel=1e-6)
    factor, why = r.reuse()
    assert factor == pytest.approx(0.84, rel=1e-6) and "measured (the highest of 4 finished edit stage(s): hide-price)" in why
    d = json.loads((outdir(tmp_path) / "edit-vague-cta.done.json").read_text())
    assert d["reuse_measured"] == pytest.approx(0.64, rel=1e-6)
    md, _ = report(tmp_path)
    assert "| 0.84 |" in md and "| 0.30 |" in md and "Measured reuse" in md


def test_a_run_that_fits_at_0_5_but_not_at_the_measured_reuse_asks_for_an_amendment(tmp_path):
    """900 neutral pairs at $0.004 a session: $1.80 at the planned 0.5, $3.02 at the measured 0.84. $2.50 is left."""
    m = real_meter(tmp_path)
    c = cfg(tmp_path)
    be = Costly(m, per=0.004, reuse={e: 0.84 for e in (test2.MECHANICAL,) + test2.DEFECTS})
    assert run(c, be, meter=m, only=["baseline", "4a", "4b"]).status == "partial"
    left = m.totals()[test2.ALLOCATION]["remaining"]
    be._charge(left - 2.50)                                        # other spending on the allocation, between runs
    out = run(c, be, meter=m, only=["4c"])
    assert out.status == "needs_amendment" and not [x for x in be.calls if x[1] in test2.NEUTRAL]
    assert "reuse 0.84, measured" in out.message and "$3.02 for it and every unfinished stage" in out.message
    assert "does not fit the $2.50 left" in out.message
    # the spending between the runs belongs to no stage
    _md, j = report(tmp_path)
    assert sum(v for v in j["stage_gpu_usd"].values() if v) == pytest.approx(11.5 - left, rel=1e-6)
