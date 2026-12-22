"""Quick tests for the Test 2 runner with a fake backend (no browser, no model, no Modal)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from freeze_fixture import build_tree

from ecosim.evaluation import scorer, test2
from ecosim.simulation import episode_logger

EDITS = (test2.MECHANICAL,) + test2.DEFECTS + test2.NEUTRAL


@pytest.fixture(autouse=True)
def plain_reader(monkeypatch):
    """The fake writes plain JSON lines; read them without the schema validator."""
    def read(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    monkeypatch.setattr(episode_logger, "read_jsonl", read)


def base_first(i: int) -> bool:
    return i % 2 == 0


def b_first(edit: str, i: int) -> bool:
    b = base_first(i)
    if edit == test2.MECHANICAL:
        return False
    drop = {"hide-price": 3, "vague-cta": 4, "pricing-below-fold": 5}.get(edit)
    return b and not (drop and i % drop == 0) if drop else b       # neutral edits: identical


def record(persona, i, version, edit, first, crowd, seed, usd=0.0, end=None, exposed=True, atc=None):
    """``persona`` is a real persona dict (``Persona.to_dict()``)."""
    pid = persona["persona_id"]
    st = [{"step": k, "action": {"type": "click", "target": f"e{k}"}, "page_hash": f"pv-{edit or 'base'}",
           "target": {"id": f"e{k}", "role": "link", "text": "price" if k == 0 else "x"}} for k in range(3)]
    return {"schema_version": "1.0", "model": "fake-model", "prompt_commit": "abc1234", "session_id": f"{crowd}/{pid}/{version}", "crowd_id": crowd, "store": "t",
            "page_version": version, "edit": edit, "seed": seed, "first_exposure_step": 1 if edit and exposed else None,
            "persona": persona,
            "steps": st, "usage": {"calls": 3, "usd": usd, "prompt_tokens": 1, "cached_tokens": 0,
                                   "completion_tokens": 1},
            "outcome": {"end": end or ("checkout" if first else "leave"), "step": 3, "section": None,
                        "first_step": first, "first_step_at": 1 if first else None,
                        "add_to_cart": first if atc is None else atc,
                        "add_to_cart_at": 2 if first else None, "reached_checkout": first}}


def lines(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def idx(pid: str) -> int:
    return int(pid.rsplit("p", 1)[1])


class Fake:
    """Same methods as LiveBackend. ``stop_after``: the n-th compare call (1-based) reports a budget stop.
    The baseline file is written in REVERSED order (completion order is not sampled order), and ``compare`` selects
    by the meta's ``persona_ids`` like the real ``compare_edit``. ``fail_ids``: personas whose sessions are never
    written (a failed session); ``baseline_error_idx``: persona indices whose baseline session ended in error."""

    def __init__(self, null_mode="ok", stop_after=None, session_usd=0.0, baseline_error_every=0, fail_ids=(),
                 baseline_error_idx=(), meter=None, baseline_gpu_usd=0.0, hashes=None, edit_fail_ids=()):
        self.calls, self.null_mode, self.stop_after, self.session_usd = [], null_mode, stop_after, session_usd
        self.err_every = baseline_error_every
        self.n_compare = 0
        self.fail_ids, self.err_idx = set(fail_ids), set(baseline_error_idx)
        self.edit_fail_ids = set(edit_fail_ids)
        self.meter, self.baseline_gpu_usd = meter, baseline_gpu_usd
        self.rerun_personas = {}
        self._hashes = hashes
        if hashes is not None:
            self.served_hashes = lambda: self._hashes

    def _append(self, path, recs):
        with open(path, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    async def record_baseline(self, personas, out_path, crowd_id, stamp=None):
        self.calls.append(("baseline", len(personas)))
        mp = Path(str(out_path) + ".meta.json")
        if not mp.exists():
            mp.write_text(json.dumps({"crowd_id": crowd_id, "persona_ids": [p.persona_id for p in personas],
                                      **(stamp or {})}))
        if self.meter is not None and self.baseline_gpu_usd:
            self.meter.charge_gpu_seconds(test2.ALLOCATION, self.baseline_gpu_usd * 3600 / 4.29, "fake baseline")
        done = {r["persona"]["persona_id"] for r in lines(out_path)}
        new = [record(p.to_dict(), i, "A", None, base_first(i), crowd_id, 100 + i, self.session_usd,
                      end="error" if (self.err_every and i % self.err_every == 1) or i in self.err_idx else None)
               for i, p in enumerate(personas) if p.persona_id not in done and p.persona_id not in self.fail_ids]
        self._append(out_path, new[::-1])
        return {"stopped": None, "failed": len(self.fail_ids)}

    async def rerun(self, personas, out_path, crowd_id, seed):
        self.calls.append(("rerun", crowd_id, len(personas), seed))
        self.rerun_personas[crowd_id] = [p.to_dict() for p in personas]
        recs = []
        for i, p in enumerate(personas):
            if p.persona_id in self.fail_ids:
                continue
            f = base_first(i)
            if crowd_id == test2.NULL_CROWD:
                if self.null_mode == "ok":
                    f = True if i % 10 == 1 else False if i % 10 == 2 else f
                else:                                       # one-directional drift: fails the symmetry check
                    f = False if i % 10 in (0, 2, 4, 6, 8) else f
            recs.append(record(p.to_dict(), i, "A", None, f, crowd_id, 100 + i if seed == 0 else 900 + i))
        self._append(out_path, recs)
        return {"stopped": None, "failed": 0}

    async def compare(self, edit, baseline_path, out_path, n_pairs):
        self.calls.append(("compare", edit, n_pairs))
        self.n_compare += 1
        if self.stop_after and self.n_compare >= self.stop_after:
            return {"stopped": "budget", "failed": 0}
        meta = json.loads(Path(str(baseline_path) + ".meta.json").read_text())
        by = {r["persona"]["persona_id"]: r for r in lines(baseline_path)}
        base = [by[i] for i in meta["persona_ids"] if i in by][:n_pairs]          # sampled order, like compare_edit
        done = {r["persona"]["persona_id"] for r in lines(out_path)}
        new = []
        for r in base:
            pid = r["persona"]["persona_id"]
            if pid in done or r["outcome"]["end"] == "error" or pid in self.edit_fail_ids:
                continue
            i = idx(pid)
            never = edit == "rename-classes"
            new.append(record(r["persona"], i, "B", edit, b_first(edit, i), r["crowd_id"], r["seed"],
                              exposed=not never, atc=False if edit == test2.MECHANICAL else None))
        self._append(out_path, new)
        return {"stopped": None, "failed": 0, "calls_made": 3 * len(new), "usd_spent": 0.0,
                "never_exposed": sum(1 for r in new if r["first_exposure_step"] is None),
                "exposed": sum(1 for r in new if r["first_exposure_step"] is not None)}


def cfg(tmp_path, **kw):
    d = dict(model="fake-model", prompt_commit="abc1234", out_dir=str(tmp_path / "t2"), n_baseline=300, n_boot=200)
    d.update(kw)
    return test2.Test2Config(**d)


def run(c, be, **kw):
    return asyncio.run(test2.run_test2(c, be, log=lambda s: None, **kw))


def meter(remaining):
    return SimpleNamespace(totals=lambda: {test2.ALLOCATION: {"remaining": remaining}})


# ------------------------------------------------------------------------------------------------- the plan

def test_plan_arithmetic_at_the_caps():
    plan = test2.plan_test2(test2.Test2Config())
    by = {s.stage: s for s in plan.stages}
    assert by["baseline"].sessions == 500 and by["baseline"].calls == 500 * 15
    assert by["baseline"].usd_planning == pytest.approx(500 * 15 * 0.0003)
    assert by["edit:hide-price"].sessions == 250 and by["edit:hide-price"].calls == 250 * 15 * 0.5
    assert by["edit:rename-classes"].sessions == 300 and by["edit:remove-add-to-cart"].sessions == 100
    assert plan.total_calls == pytest.approx(25875)
    assert plan.total_planning == pytest.approx(7.7625)
    assert plan.total_gpu == pytest.approx(25875 * 0.00027) and plan.worst == max(
        plan.total_planning, plan.total_meter, plan.total_gpu)
    assert "GPU" in plan.render()
    assert plan.fits and "FITS" in plan.render()
    assert not test2.plan_test2(test2.Test2Config(), remaining=7.0).fits
    assert plan.sensitivity["sensitivity: no reuse, every edit from scratch (reuse factor 1.0)"][1] is False
    smoke = [v for k, v in plan.sensitivity.items() if "10 calls in flight" in k][0]
    assert smoke[0] == pytest.approx(25875 * 0.00064) and smoke[1] is False
    assert test2.plan_test2(test2.Test2Config(steps_per_session=30)).total_planning == pytest.approx(7.7625 * 2)


def test_fallback_is_a_suggestion_in_the_registered_order():
    c = test2.Test2Config()
    s = test2.fallback_suggestion(c, steps=15, usd_per_session_step=0.0003, remaining=7.5)
    assert "300 -> 200" in s and "needs a section 9 amendment" in s and "250 -> 200" not in s
    s = test2.fallback_suggestion(c, steps=15, usd_per_session_step=0.0003, remaining=6.5)
    assert "250 -> 200" in s
    assert "ask the human" in test2.fallback_suggestion(c, steps=15, usd_per_session_step=0.0003, remaining=0.5)


def test_goal_list_is_a_data_file_valid_for_500_personas():
    goals = test2.load_goals()
    assert 8 <= len(goals) <= 12 and all(g["goal"].startswith(("I", "A ")) for g in goals)
    ps = test2.sample(500, test2.PERSONA_SEED, goals)
    assert len(ps) == 500 and {p.goal for p in ps} == {g["goal"] for g in goals}
    assert (Path(__file__).resolve().parents[2] / "stores" / test2.STORE_SLUG / "goals.json").exists()


def test_load_goals_rejects_a_malformed_file(tmp_path):
    from ecosim.world import store as S
    fake = SimpleNamespace(root=tmp_path)
    (tmp_path / "goals.json").write_text('[{"goal": "x", "price_hint": -3}, {"nope": 1}]')
    with pytest.raises(S.FactsError, match="price_hint"):
        S.load_goals(fake)
    (tmp_path / "goals.json").write_text("[]")
    with pytest.raises(S.FactsError, match="non-empty"):
        S.load_goals(fake)


# ------------------------------------------------------------------------------------------------- the run

def test_full_run_order_report_and_same_personas(tmp_path):
    be = Fake()
    out = run(cfg(tmp_path), be)
    assert out.status == "complete", out.message
    kinds = [c[0] for c in be.calls]
    assert kinds[:3] == ["baseline", "rerun", "rerun"]
    assert be.calls[1][1:] == (test2.DETERMINISM_CROWD, 50, test2.SESSION_SEED)
    assert be.calls[2][1:] == (test2.NULL_CROWD, 300, test2.NULL_SEED)        # fresh seeds
    edits_in_order = []
    for c in be.calls[3:]:
        assert c[0] == "compare"
        if c[1] not in edits_in_order:
            edits_in_order.append(c[1])
    assert edits_in_order == list(EDITS)                                       # 4b mechanical, defects, then 4c
    d = Path(cfg(tmp_path).out_dir)
    order = json.loads((d / "baseline.jsonl.meta.json").read_text())["persona_ids"]    # the SAMPLED order
    assert [r["persona"]["persona_id"] for r in lines(d / "baseline.jsonl")] != order        # file order differs
    for e in EDITS:
        ids = [r["persona"]["persona_id"] for r in lines(d / f"edit-{e}.jsonl")]
        done = json.loads((d / f"edit-{e}.done.json").read_text())
        assert sorted(ids) == sorted(done["persona_ids"]) and done["persona_ids"] == order[:len(done["persona_ids"])]
        assert len(ids) >= 100 or e == test2.MECHANICAL
    assert len(lines(d / f"edit-{test2.MECHANICAL}.jsonl")) == 100             # fixed 100 pairs
    md = (d / "report.md").read_text()
    assert scorer.MOCK_LABEL in md and "abc1234" in md and "fake-model" in md and "Run status" in md
    j = json.loads((d / "report.json").read_text())
    assert j["status"] == "complete" and j["provenance"]["model"] == "fake-model"
    assert j["provenance"]["prompt_commit"] == "abc1234" and j["provenance"]["page_hashes_seen"]["A"]
    assert j["scorer"]["results"]["go"]["criteria"]
    go = {c["number"]: c["passed"] for c in j["scorer"]["results"]["go"]["criteria"]}
    assert go[1] and go[2] and go[3] and go[4]                                  # neutral edits: pipeline check pass
    assert "pipeline check" in md


def test_pilot_then_fixed_counts_come_from_the_blinded_pilot(tmp_path):
    out = run(cfg(tmp_path), Fake())
    d = Path(cfg(tmp_path).out_dir)
    s = json.loads((d / "edit-hide-price.done.json").read_text())
    assert s["pilot_pairs"] == 100 and s["target"] == s["sample_size"]["n"] >= 100 and s["n_pairs"] == s["target"]
    n = json.loads((d / "edit-rename-classes.done.json").read_text())
    assert n["target"] == 100                                                    # no discordance: the minimum


def test_stop_when_null_symmetry_fails(tmp_path):
    be = Fake(null_mode="drift")
    out = run(cfg(tmp_path), be)
    assert out.status == "stopped_4a" and "Phase 4 stops" in out.message
    assert not [c for c in be.calls if c[0] == "compare"]
    d = Path(cfg(tmp_path).out_dir)
    assert not list(d.glob("edit-*"))
    assert "stopped_4a" in (d / "report.md").read_text() and scorer.MOCK_LABEL in (d / "report.md").read_text()
    again = Fake(null_mode="drift")
    out2 = run(cfg(tmp_path), again)                                             # resume: still stopped, nothing re-run
    assert out2.status == "stopped_4a" and again.calls == []


def test_resume_never_reruns_a_finished_stage(tmp_path):
    first = Fake(stop_after=3)             # budget stop in the 3rd compare call, i.e. inside hide-price's pilot
    out = run(cfg(tmp_path), first)
    assert out.status == "incomplete" and "hide-price" in out.message
    d = Path(cfg(tmp_path).out_dir)
    assert (d / "baseline.done.json").exists() and (d / f"edit-{test2.MECHANICAL}.done.json").exists()
    assert not (d / "edit-hide-price.done.json").exists()
    second = Fake()
    out2 = run(cfg(tmp_path), second)
    assert out2.status == "complete"
    assert [c[0] for c in second.calls if c[0] != "compare"] == []               # baseline and 4a were not re-run
    assert test2.MECHANICAL not in {c[1] for c in second.calls if c[0] == "compare"}
    assert second.calls[0][:2] == ("compare", "hide-price")
    third = Fake()
    assert run(cfg(tmp_path), third).status == "complete" and third.calls == []


def test_budget_stop_writes_a_partial_report_and_does_not_score_the_incomplete_stage(tmp_path):
    be = Fake(stop_after=3)
    out = run(cfg(tmp_path), be)
    d = Path(cfg(tmp_path).out_dir)
    md = (d / "report.md").read_text()
    assert out.status == "incomplete" and "incomplete" in md and "budget exhausted" in md
    assert scorer.MOCK_LABEL in md
    j = json.loads((d / "report.json").read_text())
    assert j["status"] == "incomplete" and "defects" not in j["scorer"]["results"]
    assert j["scorer"]["results"]["go"]["all_pass"] is False
    crit = {c["number"]: c for c in j["scorer"]["results"]["go"]["criteria"]}
    assert crit[3]["reason"] == "not run"


def test_a_stage_that_does_not_fit_asks_for_an_amendment(tmp_path):
    be = Fake()
    out = run(cfg(tmp_path, n_baseline=500), be, meter=meter(1.0))
    assert out.status == "needs_amendment" and be.calls == []
    assert "does not fit" in out.message and "amendment" in out.message
    assert (Path(cfg(tmp_path).out_dir) / "report.md").exists()


def real_meter(tmp_path):
    from ecosim.infrastructure.spend import Meter
    return Meter(ledger=tmp_path / "ledger.jsonl")


def test_projection_uses_the_ledgers_gpu_dollars_not_the_records_token_usd_and_is_cumulative(tmp_path):
    m = real_meter(tmp_path)
    # the records say $0 per session (token usd); the ledger saw $3.00 of GPU time during the baseline: $0.01 each
    be = Fake(session_usd=0.0, meter=m, baseline_gpu_usd=3.0)
    out = run(cfg(tmp_path), be, meter=m)
    assert [c[0] for c in be.calls] == ["baseline"]
    assert out.status == "needs_amendment" and "measured $0.01000 per session" in out.message
    # the stage alone (50 sessions, $0.50) would fit the $8.50 left, but it plus every later stage does not: 350
    # from-scratch sessions ($3.50) and 1,750 edited ones at reuse 0.8 ($14.00; no edit stage has run, so the fallback)
    assert "$0.50 for the stage" in out.message and "$17.50 for it and every unfinished stage" in out.message
    assert "reuse 0.8 (no edit stage has been measured here yet)" in out.message
    d = json.loads((Path(cfg(tmp_path).out_dir) / "baseline.done.json").read_text())
    assert d["gpu_usd"] == pytest.approx(3.0, rel=1e-6) and d["usd_per_session"] == pytest.approx(0.01, rel=1e-6)


def test_without_a_ledger_the_projection_falls_back_to_the_planning_figure_not_token_usd(tmp_path):
    be = Fake(session_usd=0.05)
    out = run(cfg(tmp_path), be, meter=meter(11.5))
    assert out.status == "complete" and out.message == "every stage finished"


def test_stages_subset_needs_its_prerequisites(tmp_path):
    with pytest.raises(test2.Test2Error, match="must finish"):
        run(cfg(tmp_path), Fake(), only=["4a"])
    be = Fake()
    out = run(cfg(tmp_path), be, only=["baseline", "4a"])
    assert out.status == "partial" and {c[0] for c in be.calls} == {"baseline", "rerun"}
    with pytest.raises(test2.Test2Error, match="unknown"):
        run(cfg(tmp_path), Fake(), only=["nope"])


def test_baseline_errors_are_reported_and_cutoff_applies(tmp_path):
    be = Fake(baseline_error_every=5)      # 20% of the baseline sessions errored: unusable (A4)
    out = run(cfg(tmp_path), be)
    d = Path(cfg(tmp_path).out_dir)
    md = (d / "report.md").read_text()
    assert out.status == "stopped_4a" and "unusable" in md


# ------------------------------------------------------------------------------------------ review fixes (A6)

def outdir(tmp_path):
    return Path(cfg(tmp_path).out_dir)


def test_mechanical_check_is_scored_on_add_to_cart_and_the_report_says_so(tmp_path):
    out = run(cfg(tmp_path), Fake())
    d = outdir(tmp_path)
    j = json.loads((d / "report.json").read_text())
    m = j["scorer"]["results"]["mechanical"]
    assert m["outcome"] == "add_to_cart" and m["effect"]["outcome"] == "add_to_cart" and m["passed"]
    md = (d / "report.md").read_text()
    assert "Outcome used: **add_to_cart**" in md and "removes only that button" in md
    done = json.loads((d / f"edit-{test2.MECHANICAL}.done.json").read_text())
    assert done["scored_outcome"] == "add_to_cart" and done["n_pairs"] == 100


def test_every_stage_records_its_exact_persona_ids_and_the_commit(tmp_path):
    out = run(cfg(tmp_path), Fake())
    d = outdir(tmp_path)
    order = json.loads((d / "baseline.jsonl.meta.json").read_text())["persona_ids"]
    for st, n in (("determinism", 50), ("null-symmetry", 300)):
        x = json.loads((d / f"{st}.done.json").read_text())
        assert x["persona_ids"] == order[:n] and x["commit"] == test2._git("rev-parse", "HEAD")
    x = json.loads((d / "edit-hide-price.done.json").read_text())
    assert x["persona_ids"] == order[:len(x["persona_ids"])] and len(x["persona_ids"]) >= x["n_pairs"]


def test_extra_b_records_on_disk_are_an_error_not_silently_scored(tmp_path):
    run(cfg(tmp_path), Fake())
    d = outdir(tmp_path)
    p = d / "edit-hide-price.jsonl"
    last = lines(p)[-1]
    extra = dict(last, session_id=last["session_id"] + "-x",
                 persona=dict(last["persona"], persona_id="s20261222-p00299"))
    assert extra["persona"]["persona_id"] not in json.loads((d / "edit-hide-price.done.json").read_text())["persona_ids"]
    with open(p, "a") as f:
        f.write(json.dumps(extra) + "\n")
    with pytest.raises(scorer.ExtraRecords, match="did not attempt"):
        run(cfg(tmp_path), Fake(), only=["report"])


def test_a_failed_session_makes_the_baseline_incomplete_and_a_rerun_retries_it(tmp_path):
    first = Fake(fail_ids={"s20261222-p00007"})
    out = run(cfg(tmp_path), first)
    d = outdir(tmp_path)
    assert out.status == "incomplete" and "1 of 300 sessions failed" in out.message
    assert not (d / "baseline.done.json").exists()
    inc = json.loads((d / "baseline.incomplete.json").read_text())
    assert inc["failed"] == 1 and inc["failed_ids"] == ["s20261222-p00007"] and inc["sessions"] == 299
    assert [c[0] for c in first.calls] == ["baseline"]                          # nothing after it ran
    second = Fake()
    out2 = run(cfg(tmp_path), second)
    assert out2.status == "complete" and second.calls[0] == ("baseline", 300)  # retried
    assert (d / "baseline.done.json").exists() and not (d / "baseline.incomplete.json").exists()


def test_a_failed_edit_session_is_not_skipped_over_and_the_stage_is_incomplete(tmp_path):
    be = Fake(edit_fail_ids={"s20261222-p00030"})
    out = run(cfg(tmp_path), be)
    d = outdir(tmp_path)
    assert out.status == "incomplete" and "1 sessions failed" in out.message
    assert (d / "baseline.done.json").exists() and (d / "null-symmetry.done.json").exists()
    assert not (d / f"edit-{test2.MECHANICAL}.done.json").exists()
    inc = json.loads((d / f"edit-{test2.MECHANICAL}.incomplete.json").read_text())
    assert inc["failed_ids"] == ["s20261222-p00030"] and inc["pairs_so_far"] < 100
    assert not list(d.glob("edit-hide-price*"))                                  # later stages did not run
    again = Fake()
    out2 = run(cfg(tmp_path), again)
    assert out2.status == "complete" and again.calls[0][:2] == ("compare", test2.MECHANICAL)
    assert not (d / f"edit-{test2.MECHANICAL}.incomplete.json").exists()


def test_a_failed_4a_session_makes_4a_incomplete(tmp_path):
    # persona 7 fails in the re-runs but not in compare; the baseline would fail too, so fail only the re-run
    class F(Fake):
        async def rerun(self, personas, out_path, crowd_id, seed):
            self.fail_ids = {"s20261222-p00007"}
            try:
                return await super().rerun(personas, out_path, crowd_id, seed)
            finally:
                self.fail_ids = set()
    out = run(cfg(tmp_path), F())
    d = outdir(tmp_path)
    assert out.status == "incomplete" and not (d / "determinism.done.json").exists()
    assert json.loads((d / "determinism.incomplete.json").read_text())["failed"] == 1


def test_baseline_errors_count_toward_the_5_percent_cutoff_of_an_edit_comparison(tmp_path):
    # 6 baseline errors among the first 100 personas: 2% of the 300 null pairs (4a passes), but 6 of the 106
    # personas an edit attempted (5.7%): unusable, although every B session that was run is fine
    be = Fake(baseline_error_idx=set(range(6)))
    out = run(cfg(tmp_path), be)
    assert out.status == "complete", out.message
    j = json.loads((outdir(tmp_path) / "report.json").read_text())
    r = j["scorer"]["results"]["invariance"]["results"]["paraphrase-copy"]      # no discordance: the 100-pair minimum
    assert r["pairing"]["baseline_errors_never_forked"] == 6 and r["classification"] == "unusable"
    done = json.loads((outdir(tmp_path) / "edit-paraphrase-copy.done.json").read_text())
    assert done["baseline_errors"] == 6 and len(done["persona_ids"]) == 106


def test_rerun_personas_are_the_baselines_own_not_a_fresh_sample(tmp_path):
    be = Fake()
    run(cfg(tmp_path), be)
    d = outdir(tmp_path)
    base = {r["persona"]["persona_id"]: r["persona"] for r in lines(d / "baseline.jsonl")}
    order = json.loads((d / "baseline.jsonl.meta.json").read_text())["persona_ids"]
    assert be.rerun_personas[test2.NULL_CROWD] == [base[i] for i in order[:300]]
    assert be.rerun_personas[test2.DETERMINISM_CROWD] == [base[i] for i in order[:50]]


def test_the_baseline_meta_stores_the_goals_hash_and_seed_and_a_changed_goals_file_is_refused(tmp_path, monkeypatch):
    run(cfg(tmp_path), Fake(), only=["baseline"])
    d = outdir(tmp_path)
    meta = json.loads((d / "baseline.jsonl.meta.json").read_text())
    assert meta["goals_sha256"] == test2.goals_sha256() and meta["persona_seed"] == test2.PERSONA_SEED
    monkeypatch.setattr(test2, "goals_sha256", lambda: "sha256:changed")
    be = Fake()
    with pytest.raises(test2.Test2Error, match="goals file changed"):
        run(cfg(tmp_path), be, only=["4a"])
    assert be.calls == []


def test_the_live_backend_stamps_the_baseline_through_extra_meta_and_refuses_a_changed_stamp(tmp_path, monkeypatch):
    """The real backend down to ``baseline.record_baseline`` (crowd runner stubbed: no browser, no model)."""
    from ecosim.profile.profile_sampler import sample
    from ecosim.simulation import baseline, orchestrator
    from ecosim.world.store import load_store

    async def no_crowd(*a, **k):
        return SimpleNamespace(stopped=None, failed=[], completed=[], skipped=[], usd=0.0, calls=0,
                               mean_in_flight=0.0, wall_seconds=0.0)
    monkeypatch.setattr(orchestrator, "run_crowd", no_crowd)
    monkeypatch.setattr(orchestrator, "check_run_args", lambda *a, **k: None)
    be = test2.LiveBackend(load_store(test2.STORE_SLUG), None, model="fake-model", prompt_commit="abc1234")
    ps, path = sample(3, test2.PERSONA_SEED, test2.load_goals()), tmp_path / "baseline.jsonl"
    stamp = {"goals_sha256": test2.goals_sha256(), "persona_seed": test2.PERSONA_SEED}
    assert asyncio.run(be.record_baseline(ps, path, "c", stamp=stamp))["failed"] == 0
    meta = json.loads(baseline.meta_path(path).read_text())
    assert meta["goals_sha256"] == stamp["goals_sha256"] and meta["persona_seed"] == test2.PERSONA_SEED
    assert meta["persona_ids"] == [p.persona_id for p in ps] and meta["seed"] == test2.SESSION_SEED
    asyncio.run(be.record_baseline(ps, path, "c", stamp=stamp))                          # same stamp: resumes
    with pytest.raises(baseline.BaselineMismatch, match="goals_sha256"):
        asyncio.run(be.record_baseline(ps, path, "c", stamp={**stamp, "goals_sha256": "sha256:changed"}))


def test_a_baseline_without_the_goals_stamp_is_refused(tmp_path):
    run(cfg(tmp_path), Fake(), only=["baseline"])
    mp = outdir(tmp_path) / "baseline.jsonl.meta.json"
    m = json.loads(mp.read_text())
    del m["goals_sha256"]
    mp.write_text(json.dumps(m))
    with pytest.raises(test2.Test2Error, match="no goals hash"):
        run(cfg(tmp_path), Fake(), only=["4a"])


def test_provenance_records_the_goals_hash_and_manifest_regardless_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run(cfg(tmp_path), Fake())
    j = json.loads((outdir(tmp_path) / "report.json").read_text())["provenance"]
    assert j["goals_sha256"] == j["goals_sha256_in_baseline_meta"] == test2.goals_sha256()
    assert j["manifest_baseline_page_hashes"] and j["manifest_edit_page_hashes"]["hide-price"]["page_hashes"]


def test_dirty_ignores_results_and_data(monkeypatch):
    seen = []
    monkeypatch.setattr(test2, "_git", lambda *a: seen.append(a) or "")
    assert test2._dirty_code() is False
    assert ":(exclude)results" in seen[0] and ":(exclude)data" in seen[0]
    monkeypatch.setattr(test2, "_git", lambda *a: " M ecosim/x.py")
    assert test2._dirty_code() is True


def test_the_run_log_is_append_only_and_the_report_lists_every_invocation(tmp_path):
    m = real_meter(tmp_path)
    run(cfg(tmp_path), Fake(), meter=m, only=["baseline"])
    run(cfg(tmp_path), Fake(), meter=m, only=["baseline", "4a", "report"])
    d = outdir(tmp_path)
    every = [json.loads(x) for x in (d / "run_log.jsonl").read_text().splitlines()]
    ev = [e for e in every if e["event"] in ("start", "end")]          # one of each per invocation; stage lines apart
    assert {e["event"] for e in every} == {"start", "end", "stage_start", "stage_end"}
    assert [e["event"] for e in ev] == ["start", "end", "start", "end"] and [e["invocation"] for e in ev] == [1, 1, 2, 2]
    st = ev[2]
    assert st["commit"] and st["dirty_code"] in (True, False) and st["args"]["only"] == "baseline,4a,report"
    assert st["balance_before"]["remaining"] == pytest.approx(11.5) and ev[3]["balance_after"]["spent"] is not None
    md = (d / "run_log.jsonl").read_text()
    again = run(cfg(tmp_path), Fake(), meter=m)
    assert (d / "run_log.jsonl").read_text().startswith(md)                    # only ever appended to
    rep = (d / "report.md").read_text()
    assert "Invocations" in rep and rep.count("| 1 |") >= 1 and "| 3 |" in rep


def test_deleted_and_redrawn_stage_files_are_flagged_from_the_log(tmp_path):
    run(cfg(tmp_path), Fake())
    d = outdir(tmp_path)
    assert "RE-DRAWN" not in (d / "report.md").read_text()
    for f in d.glob("edit-vague-cta.*"):
        f.unlink()                                                             # the stage is deleted and re-drawn
    run(cfg(tmp_path), Fake())
    rep = (d / "report.md").read_text()
    assert "RE-DRAWN STAGES" in rep and "`edit:vague-cta`" in rep
    assert json.loads((d / "report.json").read_text())["redrawn_stages"][0]["stage"] == "edit:vague-cta"


def test_the_runner_refuses_to_run_when_a_served_page_hash_differs_from_the_manifest(tmp_path):
    m = json.loads((Path(test2.REPO) / "stores" / test2.STORE_SLUG / "edits" / "manifest.json").read_text())
    good = {"baseline": dict(m["baseline_page_hashes"]),
            "edits": {e["name"]: {"edit_sha256": e["edit_sha256"], "page_hashes": dict(e["page_hashes"])}
                      for e in m["edits"]}}
    assert run(cfg(tmp_path), Fake(hashes=good), only=["baseline"]).status == "partial"
    bad = json.loads(json.dumps(good))
    path = next(iter(bad["baseline"]))
    bad["baseline"][path] = "pv-0000000000000000"
    be = Fake(hashes=bad)
    with pytest.raises(test2.Test2Error, match="differ from edits/manifest.json"):
        run(cfg(tmp_path, out_dir=str(tmp_path / "other")), be)
    assert be.calls == []
    bad2 = json.loads(json.dumps(good))
    bad2["edits"]["hide-price"]["edit_sha256"] = "sha256:other"
    with pytest.raises(test2.Test2Error, match="hide-price"):
        run(cfg(tmp_path, out_dir=str(tmp_path / "o2")), Fake(hashes=bad2))


def test_the_report_funnel_exposure_and_low_exposure_label(tmp_path):
    run(cfg(tmp_path), Fake())
    d = outdir(tmp_path)
    md = (d / "report.md").read_text()
    assert "| A | 300 |" in md and f"| {test2.DETERMINISM_CROWD} (A) | 50 |" in md
    assert f"| {test2.NULL_CROWD} (A) | 300 |" in md
    assert "Exposure by edit" in md and "| rename-classes | 100 | 100 |" in md
    assert "- `rename-classes`: **low exposure: mostly unchanged sessions" in md
    assert "Paired add-to-cart rate" in md and "SECONDARY, exposed-only effect" in md
    assert "Known limits (pre-registration section 7)" in md and "sensible**, not **realistic**" in md


def test_plan_shows_both_reuse_factors_and_what_is_left_for_the_checker():
    plan = test2.plan_test2(test2.Test2Config())
    by = {rc["reuse"]: rc for rc in plan.reuse_cases}
    assert set(by) == {0.5, 0.8, 1.0} and by[1.0]["worst"] > by[0.8]["worst"] > by[0.5]["worst"]
    assert by[0.5]["left"] == pytest.approx(11.5 - by[0.5]["worst"])
    txt = plan.render()
    assert "reuse 0.5" in txt and "reuse 1" in txt and "left for the checker" in txt
    small = test2.plan_test2(test2.Test2Config(), remaining=by[1.0]["worst"] - 0.5).render()
    assert "DOES NOT FIT" in small and "nothing is left for the checker" in small


# ------------------------------------------------------------------------------------------------- the prompt freeze

def frozen_root(tmp_path, freeze=True):
    """A miniature repo holding every file the freeze tool hashes, and (optionally) a freeze record of it."""
    fp = test2._freeze_tool()
    root = build_tree(fp, tmp_path / "repo")
    if freeze:
        c = fp.compute(root)
        (root / fp.FROZEN_PATH).write_text(json.dumps({"commit": "f" * 40, "content_hash": fp.content_hash(c), **c}))
    return root


def test_a_matching_freeze_is_accepted_and_reported_with_or_without_dev(tmp_path):
    root = frozen_root(tmp_path)
    for dev in (False, True):                                                  # --dev does not turn a frozen run dev
        got = test2.check_prompt_freeze(dev, root=root)
        assert got["state"] == "frozen" and got["commit"] == "f" * 40 and len(got["content_hash"]) == 64


@pytest.mark.parametrize("dev", [False, True])
@pytest.mark.parametrize("rel, change, named", [
    ("ecosim/cognition/prompts.py", lambda s: s + "drift\n", "file ecosim/cognition/prompts.py: changed"),
    ("stores/tamsin-hollow/goals.json", lambda s: s + "drift\n", "stores/tamsin-hollow/goals.json"),
    ("ecosim/simulation/baseline.py", lambda s: s.replace("0.7", "0.9"), "_DEFAULT_SESSION: changed"),
    ("ecosim/evaluation/opera_replay.py", lambda s: s.replace('return "call_step"', "return 4"), "call_step: changed"),
    ("ecosim/evaluation/opera_replay.py", lambda s: s.replace('"control"', '"replay"'), "PROMPT_VARIANT: changed"),
    ("ecosim/evaluation/opera_replay.py", lambda s: s.replace("def call_step", "def ask"), "symbol call_step not found"),
    ("ecosim/evaluation/test2.py", lambda s: s.replace("PERSONA_SEED = 1", "PERSONA_SEED = 2"), "PERSONA_SEED: changed")])
def test_a_drifted_prompt_is_refused_naming_what_drifted_even_with_dev(tmp_path, dev, rel, change, named):
    root = frozen_root(tmp_path)
    before = (root / rel).read_text()
    assert change(before) != before
    (root / rel).write_text(change(before))
    with pytest.raises(test2.Test2Error, match="differ from the freeze") as e:
        test2.check_prompt_freeze(dev, root=root)
    assert named in str(e.value)


def test_no_freeze_record_is_refused_unless_dev(tmp_path):
    root = frozen_root(tmp_path, freeze=False)
    with pytest.raises(test2.Test2Error, match="not frozen.*--dev"):
        test2.check_prompt_freeze(False, root=root)
    assert test2.check_prompt_freeze(True, root=root)["state"] == "dev"


def test_an_unreadable_freeze_record_is_refused_not_treated_as_missing(tmp_path):
    root = frozen_root(tmp_path)
    (root / "docs" / "frozen_prompt.json").write_text("{not json")
    with pytest.raises(test2.Test2Error, match="cannot verify"):
        test2.check_prompt_freeze(True, root=root)


def test_the_live_backend_runs_the_freeze_check_and_the_fake_has_none(monkeypatch):
    seen = []
    monkeypatch.setattr(test2, "check_prompt_freeze", lambda dev=False: seen.append(dev) or {"state": "frozen"})
    be = test2.LiveBackend(None, None, model="m", prompt_commit="c")
    assert be.prompt_freeze(True) == {"state": "frozen"} and seen == [True]
    assert not hasattr(Fake(), "prompt_freeze")


def with_freeze(be, result):
    """Give a fake the real backend's start-up check; ``result`` is what it returns, or the error it raises."""
    be.freeze_calls = []

    def prompt_freeze(dev=False):
        be.freeze_calls.append(dev)
        if isinstance(result, Exception):
            raise result
        if result["state"] == "dev" and not dev:
            raise test2.Test2Error("not frozen")
        return result
    be.prompt_freeze = prompt_freeze
    return be


def test_a_failed_freeze_check_stops_the_run_before_any_session_or_log_line(tmp_path):
    be = with_freeze(Fake(), test2.Test2Error("the prompt or its settings differ from the freeze; prompts.py"))
    with pytest.raises(test2.Test2Error, match="prompts.py"):
        run(cfg(tmp_path), be)
    assert be.calls == [] and not (outdir(tmp_path) / "run_log.jsonl").exists()
    be = with_freeze(Fake(), {"state": "dev", "why": "no record"})              # no record, and no --dev
    with pytest.raises(test2.Test2Error, match="not frozen"):
        run(cfg(tmp_path), be)
    assert be.calls == [] and be.freeze_calls == [False]


def test_a_frozen_run_logs_the_freeze_and_is_not_dev(tmp_path):
    be = with_freeze(Fake(), {"state": "frozen", "commit": "f" * 40, "content_hash": "ab" * 32})
    out = run(cfg(tmp_path), be)
    d = outdir(tmp_path)
    st = test2.read_run_log(d)[0]
    assert out.status == "complete" and st["dev"] is False and st["prompt_freeze"]["content_hash"] == "ab" * 32
    j = json.loads((d / "report.json").read_text())
    assert j["dev"] is False and j["dev_stages"] == [] and "dev" not in json.loads((d / "baseline.done.json").read_text())
    md = (d / "report.md").read_text()
    assert test2.DEV_LABEL not in md and "frozen `abababababababab`" in md
    run(cfg(tmp_path), be, only=["report"])                                     # a report-only run makes no model call
    assert len(be.freeze_calls) == 1


def all_pass(monkeypatch):
    monkeypatch.setattr(scorer, "go_no_go", lambda r, **k: scorer.GoReport(
        criteria=[scorer.Criterion(i, f"c{i}", True, "ok") for i in range(1, 6)], overall="all five criteria pass",
        all_pass=True))


def test_a_dev_run_is_labelled_in_the_log_the_markers_and_the_report_and_can_never_be_a_go(tmp_path, monkeypatch):
    all_pass(monkeypatch)                                                       # every criterion passes on the numbers
    run(cfg(tmp_path), Fake())
    j = json.loads((outdir(tmp_path) / "report.json").read_text())
    assert j["scorer"]["results"]["go"]["all_pass"] is True                     # the control: a non-dev run can pass
    assert "Overall: all five criteria pass" in (outdir(tmp_path) / "report.md").read_text()

    c = cfg(tmp_path / "dev", dev=True)
    msgs = []
    be = with_freeze(Fake(), {"state": "dev", "why": "no docs/frozen_prompt.json"})
    out = asyncio.run(test2.run_test2(c, be, log=msgs.append))
    d = Path(c.out_dir)
    assert out.status == "complete" and be.freeze_calls == [True] and any(test2.DEV_LABEL in m for m in msgs)
    st = test2.read_run_log(d)[0]
    assert st["dev"] is True and st["prompt_freeze"]["state"] == "dev" and st["args"]["dev"] is True
    stages = [s for s, *_ in test2._stage_list(c)]
    assert all(json.loads((d / (s.replace(":", "-") + ".done.json")).read_text())["dev"] is True for s in stages)
    assert not list(d.glob("*.incomplete.json"))
    j = json.loads((d / "report.json").read_text())
    go = j["scorer"]["results"]["go"]
    assert j["dev"] is True and j["dev_stages"] == stages and j["provenance"]["dev_stages"] == stages
    assert go["all_pass"] is False and "all five criteria pass" not in go["overall"] and "DEV RUN" in go["overall"]
    md = (d / "report.md").read_text()
    assert test2.DEV_LABEL in md and "all five criteria pass" not in md and "DEV (not frozen)" in md
    assert "No go call can be made from a dev run" in md


def test_one_dev_stage_taints_a_report_finished_by_a_frozen_run_even_when_the_dev_stage_was_cut_short(
        tmp_path, monkeypatch):
    all_pass(monkeypatch)
    dev = with_freeze(Fake(fail_ids={"s20261222-p00007"}), {"state": "dev", "why": "no record"})
    out = run(cfg(tmp_path, dev=True), dev)
    d = outdir(tmp_path)
    inc = json.loads((d / "baseline.incomplete.json").read_text())
    assert out.status == "incomplete" and inc["dev"] is True and inc["failed"] == 1
    assert test2.DEV_LABEL in (d / "report.md").read_text()
    frozen = with_freeze(Fake(), {"state": "frozen", "commit": "f" * 40, "content_hash": "ab" * 32})
    out = run(cfg(tmp_path), frozen)                                            # the freeze arrives; the run resumes
    assert out.status == "complete"
    assert json.loads((d / "baseline.done.json").read_text())["dev"] is True    # sticky: part of it ran unfrozen
    assert "dev" not in json.loads((d / "determinism.done.json").read_text())
    j = json.loads((d / "report.json").read_text())
    assert j["dev_stages"] == ["baseline"] and j["scorer"]["results"]["go"]["all_pass"] is False
    assert [e["dev"] for e in test2.read_run_log(d) if e["event"] == "start"] == [True, False]
    assert "all five criteria pass" not in (d / "report.md").read_text()


def test_a_dev_stage_is_marked_before_its_first_session_so_a_killed_one_stays_marked(tmp_path):
    class Killed(Fake):
        async def record_baseline(self, personas, out_path, crowd_id, stamp=None):
            assert json.loads((outdir(tmp_path) / "baseline.incomplete.json").read_text())["dev"] is True
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run(cfg(tmp_path, dev=True), with_freeze(Killed(), {"state": "dev", "why": "no record"}))
    assert json.loads((outdir(tmp_path) / "baseline.incomplete.json").read_text())["dev"] is True
    run(cfg(tmp_path), with_freeze(Fake(), {"state": "frozen", "commit": "f" * 40, "content_hash": "ab" * 32}),
        only=["baseline"])
    assert json.loads((outdir(tmp_path) / "baseline.done.json").read_text())["dev"] is True


def test_the_cli_passes_dev_through_and_a_refusal_exits_2(tmp_path, monkeypatch, capsys):
    import ecosim_test2
    from ecosim.infrastructure import llm_client, spend
    from ecosim.world import store as store_mod
    monkeypatch.setattr(llm_client.Config, "from_env", classmethod(lambda cls: SimpleNamespace(model="m")))
    monkeypatch.setattr(llm_client, "Client", lambda c: None)
    monkeypatch.setattr(spend, "Meter", lambda: None)
    monkeypatch.setattr(store_mod, "load_store", lambda slug: None)
    seen = []

    async def fake_run(c, backend, **kw):
        seen.append(c.dev)
        assert isinstance(backend, test2.LiveBackend)
        if not c.dev:
            raise test2.Test2Error("docs/frozen_prompt.json not found: the prompt is not frozen")
        return test2.Test2Outcome("partial", "ok", [])
    monkeypatch.setattr(test2, "run_test2", fake_run)
    base = ["run", "--prompt-commit", "abc1234", "--out-dir", str(tmp_path / "o")]
    assert ecosim_test2.main(base) == 2 and "refusing to run" in capsys.readouterr().err
    assert ecosim_test2.main(base + ["--dev"]) == 0 and seen == [False, True]
