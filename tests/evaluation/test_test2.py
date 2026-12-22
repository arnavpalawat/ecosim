"""Quick tests for the Test 2 runner with a fake backend (no browser, no model, no Modal)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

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


def record(persona, i, version, edit, first, crowd, seed, usd=0.0, end=None):
    st = [{"step": k, "action": {"type": "click", "target": f"e{k}"}, "page_hash": f"pv-{edit or 'base'}",
           "target": {"id": f"e{k}", "role": "link", "text": "price" if k == 0 else "x"}} for k in range(3)]
    return {"schema_version": "1.0", "model": "fake-model", "prompt_commit": "abc1234", "session_id": f"{crowd}/{persona}/{version}", "crowd_id": crowd, "store": "t",
            "page_version": version, "edit": edit, "seed": seed, "first_exposure_step": 1 if edit else None,
            "persona": {"persona_id": persona, "price_sensitivity": (i % 10) / 10, "income_band": "50-75k"},
            "steps": st, "usage": {"calls": 3, "usd": usd, "prompt_tokens": 1, "cached_tokens": 0,
                                   "completion_tokens": 1},
            "outcome": {"end": end or ("checkout" if first else "leave"), "step": 3, "section": None,
                        "first_step": first, "first_step_at": 1 if first else None, "add_to_cart": first,
                        "add_to_cart_at": 2 if first else None, "reached_checkout": first}}


def lines(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


class Fake:
    """Same methods as LiveBackend. ``stop_after``: the n-th compare call (1-based) reports a budget stop."""

    def __init__(self, null_mode="ok", stop_after=None, session_usd=0.0, baseline_error_every=0):
        self.calls, self.null_mode, self.stop_after, self.session_usd = [], null_mode, stop_after, session_usd
        self.err_every = baseline_error_every
        self.n_compare = 0

    def _append(self, path, recs):
        with open(path, "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    async def record_baseline(self, personas, out_path, crowd_id):
        self.calls.append(("baseline", len(personas)))
        done = {r["persona"]["persona_id"] for r in lines(out_path)}
        self._append(out_path, [record(p.persona_id, i, "A", None, base_first(i), crowd_id, 100 + i, self.session_usd,
                                       end="error" if self.err_every and i % self.err_every == 1 else None)
                                for i, p in enumerate(personas) if p.persona_id not in done])
        return {"stopped": None, "failed": 0}

    async def rerun(self, personas, out_path, crowd_id, seed):
        self.calls.append(("rerun", crowd_id, len(personas), seed))
        recs = []
        for i, p in enumerate(personas):
            f = base_first(i)
            if crowd_id == test2.NULL_CROWD:
                if self.null_mode == "ok":
                    f = True if i % 10 == 1 else False if i % 10 == 2 else f
                else:                                       # one-directional drift: fails the symmetry check
                    f = False if i % 10 in (0, 2, 4, 6, 8) else f
            recs.append(record(p.persona_id, i, "A", None, f, crowd_id, 100 + i if seed == 0 else 900 + i))
        self._append(out_path, recs)
        return {"stopped": None, "failed": 0}

    async def compare(self, edit, baseline_path, out_path, n_pairs):
        self.calls.append(("compare", edit, n_pairs))
        self.n_compare += 1
        if self.stop_after and self.n_compare >= self.stop_after:
            return {"stopped": "budget", "failed": 0}
        base = [r for r in lines(baseline_path)][:n_pairs]
        done = {r["persona"]["persona_id"] for r in lines(out_path)}
        new = []
        for i, r in enumerate(base):
            pid = r["persona"]["persona_id"]
            if pid in done or r["outcome"]["end"] == "error":
                continue
            idx = int(pid.rsplit("p", 1)[1])
            new.append(record(pid, idx, "B", edit, b_first(edit, idx), r["crowd_id"], r["seed"]))
        self._append(out_path, new)
        return {"stopped": None, "failed": 0, "calls_made": 3 * len(new), "usd_spent": 0.0,
                "never_exposed": 0, "exposed": len(new)}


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
    order = [r["persona"]["persona_id"] for r in lines(d / "baseline.jsonl")]
    for e in EDITS:
        ids = [r["persona"]["persona_id"] for r in lines(d / f"edit-{e}.jsonl")]
        assert ids == order[:len(ids)] and len(ids) >= 100 or e == test2.MECHANICAL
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


def test_projection_switches_to_the_measured_cost_once_the_baseline_exists(tmp_path):
    be = Fake(session_usd=0.05)            # $0.05 per baseline session: 50 re-run sessions = $2.50 ... 300 = $15
    out = run(cfg(tmp_path), be, meter=meter(6.0))
    kinds = [c[0] for c in be.calls]
    assert kinds == ["baseline", "rerun"]                    # determinism fits ($2.50), null-symmetry ($15) does not
    assert out.status == "needs_amendment" and "measured $0.05000 per session" in out.message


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
