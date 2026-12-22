"""Quick tests for the rung-0 report generator (micro-phase 4.5). No browser, no model.

The fixture inputs come from the real writers: Test 2's ``report.json`` is written by ``test2.run_test2`` with the fake
backend of ``test_test2.py``; Test 1's score comes from ``opera_replay.score_replay`` on synthetic rows; the checker's
report from ``checker.agreement_report``; the ledger from ``spend.Meter``. Cases then edit copies of those files."""
from __future__ import annotations

import asyncio
import copy
import importlib.util
import inspect
import json
import re
from pathlib import Path

import pytest

import ecosim_report
from ecosim.evaluation import baselines as B
from ecosim.evaluation import checker as C
from ecosim.evaluation import opera_replay as OR
from ecosim.evaluation import report as R
from ecosim.evaluation import test2
from ecosim.infrastructure.llm_client import Usage
from ecosim.infrastructure.spend import ALLOCATIONS, Meter
from ecosim.simulation import episode_logger

REPO = Path(__file__).resolve().parents[2]
PREREG = (REPO / "docs" / "PREREGISTRATION.md").read_text()
COMMIT = "abc1234"
USERS = 12

_spec = importlib.util.spec_from_file_location("_t2_fakes", Path(__file__).with_name("test_test2.py"))
T2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T2)


def norm(s: str) -> str:
    return " ".join(s.split())


# ------------------------------------------------------------------------------------------------ real inputs

def _synthetic():
    entries = []
    for u in range(USERS):
        for c in B.CLASSES:
            for k in range(2):
                tags = ["uniform"] if k == 0 else ["rare"] if c in OR.RARE_TYPES else ["uniform"]
                entries.append({"key": f"SESSION-secret-{u}:{len(entries)}", "session_id": f"SESSION-secret-{u}",
                                "index": len(entries), "user_id": f"USER-secret-{u}", "true": c, "prev": None,
                                "tags": tags})
    return entries


def _rows(entries, pred, commit=None):
    out = []
    for e in entries:
        r = B.blank_row(e)
        r["pred"], r["latency_s"], r["usd"], r["prompt_commit"] = pred(e), 1.0, 0.001, commit
        out.append(r)
    return out


def _meta(usd_per_step):
    m = {"gpu_usd_per_second": 0.001, "steps": 1000, "mean_in_flight": 30.0, "gpu_type": "H100"}
    m["wall_seconds"] = m["inference_seconds"] = usd_per_step * 1000 / 0.001
    return m


def make_test1(kind="pass") -> dict:
    """``score_replay``'s own output. 'pass': two usable models, a pick, the persona kept. 'no_usable': both models
    are the always-scroll baseline. 'no_b4': B4 not run. 'persona_no': B4 equals the pick."""
    es = _synthetic()
    good = lambda e: e["true"]
    scroll = lambda e: "scroll_to"
    b = _rows(es, scroll)
    pred = scroll if kind == "no_usable" else good
    models = {"fake-model": _rows(es, pred, COMMIT), "big-model": _rows(es, pred, COMMIT)}
    base = {"B1": b, "B3": b}
    if kind not in ("no_b4", "no_usable"):
        base["B4"] = _rows(es, good if kind == "persona_no" else scroll, COMMIT)
    kw = {}
    if "b4" in inspect.signature(OR.score_replay).parameters and "B4" in base:
        # the Test 1 lane's newer scorer applies rule 5 only when told B4 is the pick's own no-persona run
        kw["b4"] = {"model": "fake-model", "meta": {**_meta(0.001), "model": "fake-model", "variant": "no_persona"}}
    sc = OR.score_replay(models, base, n_boot=100, n_perm=2000,
                         meta_by_model={"fake-model": _meta(0.001), "big-model": _meta(0.002)}, **kw)
    sc.setdefault("dev", False)        # written by the Test 1 lane's newer score_replay; absent on older trees
    return json.loads(json.dumps(sc, default=str))


def make_checker() -> dict:
    step = lambda a, b: {"crowd_type": a, "checker_type": b, "type_match": a == b, "exact_match": a == b}
    s = [C.SessionStepCheck(f"SESSION-secret-c{i}", "A", steps=[step("click_other", "click_other"),
                                                                 step("leave", "leave" if i else "read")])
         for i in range(6)]
    sc = C.StepCheck(sessions=s, usd=0.02, usage=Usage(10, 0, 5, 0, 12))
    return C.agreement_report(sc, checker_model="checker-model", crowd_model="fake-model",
                              sample_info={"mode": "steps", "pool": "baseline,edits", "frac": 0.1, "seed": 0,
                                           "population": 60, "sampled": 6})


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """One real Test 2 run (fake backend, real runner, scorer and ledger) plus the other real outputs."""
    tmp = tmp_path_factory.mktemp("report")
    mp = pytest.MonkeyPatch()

    def read(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    mp.setattr(episode_logger, "read_jsonl", read)
    try:
        ledger = tmp / "ledger.jsonl"
        m = Meter(ledger=ledger)
        out = T2.run(T2.cfg(tmp, n_baseline=500), T2.Fake(meter=m, baseline_gpu_usd=0.5), meter=m)
        assert out.status == "complete", out.message
        stop = T2.run(T2.cfg(tmp / "stop", n_baseline=500), T2.Fake(null_mode="drift"))
        assert stop.status == "stopped_4a"
    finally:
        mp.undo()
    return {"t2": json.loads(Path(out.report_json).read_text()),
            "t2_stopped": json.loads(Path(stop.report_json).read_text()),
            "t1": make_test1(), "checker": make_checker(), "ledger": ledger}


def build(tmp_path, real, *, t1="real", t2="real", checker="real", ledger=True, frozen=None, sidecars=None, **kw):
    """Write (possibly edited) inputs to files and build the report. Pass None to leave an input out."""
    d = tmp_path / "in"
    (d / "test1").mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, val, rel in (("t1", t1, "test1/report.json"), ("t2", t2, "t2.json"), ("checker", checker, "ck.json")):
        val = copy.deepcopy(real[name]) if isinstance(val, str) else val
        if val is not None:
            (d / rel).write_text(json.dumps(val))
            paths[name] = d / rel
    for m, sc in (sidecars or {}).items():
        (d / "test1" / f"{m}-full.meta.json").write_text(json.dumps(sc))
    fz = None
    if frozen is not None:
        fz = d / "frozen_prompt.json"
        fz.write_text(json.dumps(frozen))
    kw.setdefault("expected_test_users", USERS)
    return R.build_report(test1_path=paths.get("t1"), test2_path=paths.get("t2"),
                          checker_paths=[paths["checker"]] if "checker" in paths else [],
                          ledger_path=real["ledger"] if ledger else None, frozen_prompt_path=fz,
                          commit="feedbee", now="2026-12-22T00:00:00+00:00", **kw)


def states(rep):
    return {l["id"]: l["state"] for l in rep["test1"]["lines"] + rep["test2"]["lines"]}


def fail_criterion(t2: dict, k: int) -> dict:
    """The scorer's own verdict for criterion ``k`` set to not passed (its numbers stay)."""
    t2 = copy.deepcopy(t2)
    go = t2["scorer"]["results"]["go"]
    for c in go["criteria"]:
        if c["number"] == k:
            c["passed"] = False
    go["all_pass"] = False
    return t2


# ------------------------------------------------------------------------------------------------ the verdict

def test_everything_passes_is_go(tmp_path, real):
    rep = build(tmp_path, real)
    assert rep["overall"] == R.GO and rep["incomplete_reasons"] == [] and rep["criteria_not_met"] == []
    assert set(states(rep).values()) == {R.MET} and len(states(rep)) == 10
    assert rep["test1"]["pick"] == "fake-model" and rep["test2"]["model"] == "fake-model"
    assert rep["next"]["row"] == "G1" and rep["next"]["addenda"] == []
    md = R.render_markdown(rep)
    assert "**Overall: GO**" in md and md.index("## 1. Verdict") < md.index("## 2.") < md.index("## 3. Deviations") \
        < md.index("## 4. Cost") < md.index("## 5. What happens next")
    assert R.SECTION_4_HUMAN in md
    # the number and its interval, from the scorers
    l = {x["id"]: x["number"] for x in rep["test1"]["lines"] + rep["test2"]["lines"]}
    assert "macro recall 100.0% [" in l["T1.1"] and "Holm rejects" in l["T1.1"]
    assert re.search(r"hide-price: first-step rate, B minus A -\d+\.\d points \[-?\d", l["T2.3"])
    assert "exact binomial p = " in l["T2.1"] and "Determinism" in l["T2.1"] and "[" in l["T2.5"]


@pytest.mark.parametrize("k,row", [(1, "F1"), (2, "F1"), (3, "F2"), (4, "F2"), (5, "F3")])
def test_each_test2_criterion_failing_is_no_go_and_named(tmp_path, real, k, row):
    rep = build(tmp_path, real, t2=fail_criterion(real["t2"], k))
    assert rep["overall"] == R.NO_GO and rep["criteria_not_met"] == [f"T2.{k}"]
    assert states(rep)[f"T2.{k}"] == R.NOT_MET and rep["next"]["row"] == row
    md = R.render_markdown(rep)
    assert "**Overall: NO-GO**" in md and f"Criteria NOT MET: T2.{k}." in md and "**Overall: GO**" not in md
    assert [a["id"] for a in rep["next"]["addenda"]] == ["other_eligible"]      # rule 4: another eligible model


def test_failures_in_two_groups_select_the_stop_row(tmp_path, real):
    rep = build(tmp_path, real, t2=fail_criterion(fail_criterion(real["t2"], 2), 3))
    assert rep["overall"] == R.NO_GO and rep["next"]["row"] == "S1"


def test_no_usable_model_is_no_go_by_rule_1(tmp_path, real):
    t1 = make_test1("no_usable")
    rep = build(tmp_path, real, t1=t1, t2=None, checker=None)          # the pre-registered stop: Test 2 does not run
    s = states(rep)
    assert rep["overall"] == R.NO_GO and rep["criteria_not_met"] == ["T1.1"] and rep["next"]["row"] == "S0"
    assert s["T1.1"] == R.NOT_MET and s["T1.4"] == R.NOT_RUN and s["T2.1"] == R.NOT_RUN
    rep = build(tmp_path, real, t1=t1)                                  # Test 2 was run anyway and met all five
    assert rep["overall"] == R.NO_GO and rep["next"]["row"] == "S2" and rep["consistency_notes"]
    rep = build(tmp_path, real, t1=t1, t2=fail_criterion(real["t2"], 4))
    assert rep["next"]["row"] == "S1"


def test_4a_failing_is_the_preregistered_stop_not_incomplete(tmp_path, real):
    rep = build(tmp_path, real, t2=real["t2_stopped"], checker=None, ledger=True)
    s = states(rep)
    assert s["T2.1"] == R.NOT_MET and s["T2.2"] == s["T2.3"] == s["T2.4"] == R.NOT_RUN
    assert rep["overall"] == R.NO_GO and rep["next"]["row"] == "F1", rep["incomplete_reasons"]
    assert "Phase 4 stopped there" in R.render_markdown(rep)


def test_persona_check_not_met_is_reported_and_does_not_gate(tmp_path, real):
    rep = build(tmp_path, real, t1=make_test1("persona_no"))
    assert states(rep)["T1.5"] == R.NOT_MET and rep["overall"] == R.GO
    assert [a["id"] for a in rep["next"]["addenda"]] == ["persona_not_kept"]
    assert R.ADDENDA["persona_not_kept"] in R.render_markdown(rep)


@pytest.mark.parametrize("missing", ["t1", "t2", "checker", "ledger"])
def test_a_missing_input_is_incomplete_never_go(tmp_path, real, missing):
    kw = {missing: None} if missing != "ledger" else {"ledger": False}
    rep = build(tmp_path, real, **kw)
    assert rep["overall"] == R.INCOMPLETE and rep["incomplete_reasons"] and rep["next"]["row"] == "N0"
    md = R.render_markdown(rep)
    assert "**Overall: INCOMPLETE**" in md and "### Why incomplete" in md and "**Overall: GO**" not in md


def test_nothing_at_all_still_writes_an_incomplete_report(tmp_path, real):
    rep = build(tmp_path, real, t1=None, t2=None, checker=None, ledger=False)
    assert rep["overall"] == R.INCOMPLETE and set(states(rep).values()) == {R.NOT_RUN}
    md, js = R.write_report(rep, tmp_path / "out" / "rung0-report.md")
    assert json.loads(Path(js).read_text())["overall"] == R.INCOMPLETE and "A6" in Path(md).read_text()


def _edit(d, fn):
    d = copy.deepcopy(d)
    fn(d)
    return d


def test_dev_labels_are_incomplete(tmp_path, real):
    rep = build(tmp_path, real, t1=_edit(real["t1"], lambda d: d.update(dev=True)))
    assert rep["overall"] == R.INCOMPLETE and any("development run" in x for x in rep["incomplete_reasons"])
    assert rep["deviations"]["dev_runs"]
    no_flag = _edit(real["t1"], lambda d: d.pop("dev"))
    assert build(tmp_path, real, t1=no_flag)["overall"] == R.INCOMPLETE          # cannot be told from a dev run
    def as_written(d):                # what test2.write_report writes for a run with a dev stage
        d.update(dev=True, dev_stages=["baseline"])
        d["provenance"]["dev_stages"] = ["baseline"]
        d["stages"]["baseline"]["dev"] = True
        d["scorer"]["results"]["go"]["all_pass"] = False
    rep = build(tmp_path, real, t2=_edit(real["t2"], as_written))
    assert rep["overall"] == R.INCOMPLETE and any("`baseline`" in x for x in rep["deviations"]["dev_runs"])
    assert "`baseline` ran in a development run" in R.render_markdown(rep).split("### Development runs")[1]
    for fn in (lambda d: d["provenance"].update(dev=True), lambda d: d["stages"]["baseline"].update(dev=True),
               lambda d: next(e for e in d["invocations"] if e["event"] == "start")["args"].update(dev=True)):
        rep = build(tmp_path, real, t2=_edit(real["t2"], fn))
        assert rep["overall"] == R.INCOMPLETE and rep["deviations"]["dev_runs"]
    rep = build(tmp_path, real, sidecars={"fake-model": {"dev": True, "served_models": []}})
    assert rep["overall"] == R.INCOMPLETE


def test_incomplete_redrawn_and_partial_stages_are_incomplete(tmp_path, real):
    red = {"stage": "edit:vague-cta", "time": "t", "records_before": 100, "records_after": 0, "was_done": True,
           "is_done": False}
    cases = {
        "re-drawn": lambda d: d["redrawn_stages"].append(red),
        "status": lambda d: d.update(status="partial"),
        "incomplete stage": lambda d: d["incomplete_stages"].update({"edit:hide-price": {"why": "budget"}}),
        "incomplete edit": lambda d: d["scorer"]["results"]["defects"]["results"]["vague-cta"].update(incomplete=True),
        "unusable edit": lambda d: d["scorer"]["results"]["invariance"]["results"]["reorder-footer"].update(
            classification="unusable"),
        "4a short": lambda d: d["scorer"]["results"]["aa"].update(incomplete=True),
    }
    for name, fn in cases.items():
        rep = build(tmp_path, real, t2=_edit(real["t2"], fn))
        assert rep["overall"] == R.INCOMPLETE, name
    rep = build(tmp_path, real, t2=_edit(real["t2"], cases["re-drawn"]))
    assert "edit:vague-cta" in R.render_markdown(rep).split("### Re-drawn stages")[1]
    # an incomplete component is NOT RUN even where the scorer's 2-of-3 count is already met
    rep = build(tmp_path, real, t2=_edit(real["t2"], cases["incomplete edit"]))
    assert states(rep)["T2.3"] == R.NOT_RUN
    # Test 1: one model only, rule 4 not applied, B4 not run, the wrong user set, a stopped checker
    one = _edit(real["t1"], lambda d: d.update(models=d["models"][:1]))
    assert build(tmp_path, real, t1=one)["overall"] == R.INCOMPLETE
    rep = build(tmp_path, real, t1=make_test1("no_b4"))
    assert rep["overall"] == R.INCOMPLETE and states(rep)["T1.5"] == R.NOT_RUN and states(rep)["T1.4"] == R.MET
    nocost = _edit(real["t1"], lambda d: d["decision"].update(pick=None, cost_problems={"fake-model": "no sidecar"}))
    rep = build(tmp_path, real, t1=nocost)
    assert rep["overall"] == R.INCOMPLETE and states(rep)["T1.4"] == R.NOT_RUN
    assert build(tmp_path, real, expected_test_users=44)["overall"] == R.INCOMPLETE
    stopped = _edit(real["checker"], lambda d: d.update(stopped="budget"))
    assert build(tmp_path, real, checker=stopped)["overall"] == R.INCOMPLETE


# ------------------------------------------------------------------------------------------------ refusals

def test_mismatched_model_is_refused_unless_the_sidecar_shows_it_is_the_pick(tmp_path, real):
    other = _edit(real["t2"], lambda d: (d["provenance"].update(model="Org/Served-Name"),
                                         d["scorer"].update(models=["Org/Served-Name"])))
    with pytest.raises(R.ReportRefused, match="not Test 1's pick"):
        build(tmp_path, real, t2=other)
    with pytest.raises(R.ReportRefused, match="not Test 1's pick"):
        build(tmp_path / "b", real, t2=other, sidecars={"fake-model": {"served_models": ["Org/Another"]}})
    rep = build(tmp_path / "c", real, t2=other, sidecars={"fake-model": {"served_models": ["Org/Served-Name"],
                                                                        "runs": [{}, {}]}})
    assert rep["overall"] == R.GO and any("restarts 1" in x for x in rep["deviations"]["flags"]["test1"])


def test_mismatched_prompt_commits_are_refused(tmp_path, real):
    t1 = _edit(real["t1"], lambda d: d.update(prompt_commits=["def5678"]))
    with pytest.raises(R.ReportRefused, match="did not use the same prompt"):
        build(tmp_path, real, t1=t1)
    with pytest.raises(R.ReportRefused, match="different prompt commits"):
        build(tmp_path, real, t1=_edit(real["t1"], lambda d: d.update(prompt_commits=["abc1234", "def5678"])))
    with pytest.raises(R.ReportRefused, match="prompt commits"):
        build(tmp_path, real, t2=_edit(real["t2"], lambda d: d["scorer"].update(prompt_commits=["abc1234", "x"])))
    with pytest.raises(R.ReportRefused, match="configured"):
        build(tmp_path, real, t2=_edit(real["t2"], lambda d: d["provenance"].update(records_match_config=False)))
    # a longer hash of the same commit is the same commit
    rep = build(tmp_path, real, t1=_edit(real["t1"], lambda d: d.update(prompt_commits=["abc1234" + "0" * 33])))
    assert rep["overall"] == R.GO


def test_frozen_prompt_record_must_match(tmp_path, real):
    ok = build(tmp_path, real, frozen={"commit": "abc1234" + "f" * 33, "content_hash": "c" * 64})
    assert ok["overall"] == R.GO and ok["inputs"]["frozen_prompt"]["content_hash"] == "c" * 64
    with pytest.raises(R.ReportRefused, match="not the frozen prompt"):
        build(tmp_path, real, frozen={"commit": "9" * 40})
    with pytest.raises(R.ReportRefused, match="not the frozen prompt"):
        build(tmp_path, real, t1=None, frozen={"commit": "9" * 40})               # one test alone is checked too
    with pytest.raises(R.ReportRefused, match="names no commit"):
        build(tmp_path, real, frozen={})


def test_inputs_that_contradict_themselves_or_the_preregistration_are_refused(tmp_path, real):
    bad = {
        "overall contradicts": lambda d: d["scorer"]["results"]["go"].update(all_pass=False),
        "four criteria": lambda d: d["scorer"]["results"]["go"]["criteria"].pop(),
        "passed but missing": lambda d: d["scorer"]["results"].pop("mechanical"),
        "wrong label": lambda d: d.update(label="something else"),
    }
    for name, fn in bad.items():
        with pytest.raises(R.ReportRefused):
            build(tmp_path, real, t2=_edit(real["t2"], fn))
    with pytest.raises(R.ReportRefused, match="pre-registered value"):
        build(tmp_path, real, t1=_edit(real["t1"], lambda d: d["decision"].update(margin=0.05)))
    with pytest.raises(R.ReportRefused, match="OPeRA label"):
        build(tmp_path, real, t1=_edit(real["t1"], lambda d: d.update(label="x")))


def test_cli_refusal_writes_nothing_and_a_good_run_writes_both_files(tmp_path, real, capsys):
    d = tmp_path / "in"
    d.mkdir()
    (d / "t1.json").write_text(json.dumps(_edit(real["t1"], lambda x: x.update(prompt_commits=["def5678"]))))
    (d / "t2.json").write_text(json.dumps(real["t2"]))
    out = tmp_path / "out" / "rung0-report.md"
    args = ["--test1", str(d / "t1.json"), "--test2", str(d / "t2.json"), "--checker", "--ledger",
            str(real["ledger"]), "--frozen-prompt", str(d / "none.json"), "--out", str(out)]
    assert ecosim_report.main(args) == 2 and not out.exists() and "REFUSED" in capsys.readouterr().err
    (d / "t1.json").write_text(json.dumps(real["t1"]))
    assert ecosim_report.main(args) == 0 and out.exists() and out.with_suffix(".json").exists()
    assert "Overall: INCOMPLETE" in capsys.readouterr().out          # 12 synthetic users, not 44; no checker


# ------------------------------------------------------------------------------------------------ fixed wording

def test_labels_and_limits_are_verbatim_from_the_preregistration_and_in_every_report(tmp_path, real):
    pre = norm(PREREG)
    plan = norm((REPO / "docs" / "plan.md").read_text())
    fixed = list(R.SECTION_6) + list(R.SECTION_7) + [R.SECTION_8, R.SECTION_1_Q1, R.SECTION_1_NEITHER,
                                                     R.SECTION_4_HUMAN, R.SECTION_4D, R.SECTION_5, R.A1_USERS]
    assert len(R.SECTION_7) == 6
    for s in fixed:
        assert norm(s) in pre, s
    for s in R.PLAN_NOT_TO_CLAIM:
        assert norm(s) in plan, s
    assert R.LABEL_OPERA in R.SECTION_6[0] and R.LABEL_MOCK in R.SECTION_6[1]
    # section 7's bullets are all there, none left out
    sec7 = pre.split("## 7. Known limits")[1].split("## 8.")[0]
    assert sec7.count(" - ") + sec7.startswith("- ") <= len(R.SECTION_7) + 1 and all(norm(x) in sec7 for x in R.SECTION_7)
    for rep in (build(tmp_path, real), build(tmp_path, real, t1=None, t2=None, checker=None, ledger=False),
                build(tmp_path, real, t2=fail_criterion(real["t2"], 3))):
        md = R.render_markdown(rep)
        for s in fixed + list(R.PLAN_NOT_TO_CLAIM) + [R.NOT_REAL_CUSTOMERS, R.LABEL_OPERA, R.LABEL_MOCK]:
            assert s in md, s
        for a, b in R.SHOWS.values():
            assert a in md and b in md
    assert "predicts real customers' preferences" in R.NOT_REAL_CUSTOMERS


def test_the_decision_table_and_fixed_sentences_are_in_the_spec(tmp_path, real):
    doc = norm((REPO / "docs" / "report.md").read_text())
    for rid, when, then in R.DECISION_TABLE:
        assert f"| {rid} | {norm(when)} | {norm(then)} |" in doc, rid
    for s in list(R.ADDENDA.values()) + list(R.OVERALL_TEXT.values()) + [R.NOT_REAL_CUSTOMERS, R.RULE_5_NOTE] \
            + [b for _, b in R.SHOWS.values()]:
        assert norm(s) in doc, s
    assert [r[0] for r in R.DECISION_TABLE] == ["N0", "S0", "S1", "S2", "F1", "F2", "F3", "G1"]


def test_every_amendment_is_listed_and_a_missing_one_is_refused(tmp_path, real):
    am = R.parse_amendments(PREREG)
    assert [a["id"] for a in am][:6] == ["A1", "A2", "A3", "A4", "A5", "A6"] and all(a["title"] for a in am)
    md = R.render_markdown(build(tmp_path, real))
    for a in am:
        assert f"- **{a['id']}** ({a['date']}): {a['title']}" in md
    with pytest.raises(R.ReportRefused):
        R.parse_amendments(PREREG.replace("### A4 (", "### Amendment four ("))
    with pytest.raises(R.ReportRefused):
        R.parse_amendments("# nothing")


def test_deviations_list_invocations_and_scorer_flags(tmp_path, real):
    t2 = _edit(real["t2"], lambda d: d["scorer"]["results"]["defects"]["results"]["vague-cta"].update(underpowered=True))
    rep = build(tmp_path, real, t2=t2)
    inv = rep["deviations"]["test2_invocations"]
    assert len(inv) == 1 and inv[0]["status"] == "complete" and inv[0]["model"] == "fake-model"
    flags = rep["deviations"]["flags"]["test2"]
    assert any("vague-cta" in f and "underpowered" in f for f in flags)
    assert any("rename-classes" in f and "pipeline check" in f for f in flags)
    md = R.render_markdown(rep)
    assert "| 1 | " in md.split("### Test 2 invocations")[1] and "invalid output" in md
    small = _edit(real["t2"], lambda d: next(e for e in d["invocations"] if e["event"] == "start")["args"].update(
        n_baseline=400, concurrency=8))
    f = build(tmp_path, real, t2=small)["deviations"]["flags"]["test2"]
    assert any("400" in x and "amendment" in x for x in f) and any("below the 16" in x for x in f)


# ------------------------------------------------------------------------------------------------ cost

def test_cost_against_the_allocations_per_step_and_one_comparison(tmp_path, real):
    rep = build(tmp_path, real)
    led = rep["cost"]["ledger"]
    assert set(led["allocations"]) == set(ALLOCATIONS) and led["hard_cap"] == 20.0 == sum(ALLOCATIONS.values())
    want = Meter(ledger=real["ledger"]).totals()                          # the meter's own sums
    for a, t in want.items():
        assert led["allocations"][a]["spent"] == pytest.approx(t["spent"])
        assert led["allocations"][a]["remaining"] == pytest.approx(t["remaining"])
    assert led["allocations"]["test2"]["spent"] == pytest.approx(0.5) and not led["over_hard_cap"]
    c2 = rep["cost"]["test2"]
    assert c2["usd_per_session"] == pytest.approx(0.001) and c2["usd_per_step"] == pytest.approx(0.001 / 3)
    assert rep["cost"]["test1_per_step"]["fake-model"]["gpu_usd_per_step"] == pytest.approx(0.001)
    assert rep["cost"]["checker"][0]["usd"] == pytest.approx(0.02)
    md = R.render_markdown(rep)
    assert "$20.00" in md and "$11.50" in md and "Projected cost of one A/B comparison" in md
    # the fake edits cost nothing on the ledger, so the projection is the A side alone
    pj = rep["cost"]["one_ab_comparison"]
    assert pj is None or pj["a_side_usd"] == pytest.approx(0.5)


def test_overspend_is_flagged(tmp_path, real):
    led = tmp_path / "ledger.jsonl"
    led.write_text(real["ledger"].read_text()
                   + json.dumps({"kind": "charge", "alloc": "test2", "usd": 12.0}) + "\n"
                   + json.dumps({"kind": "charge", "alloc": "mystery", "usd": 9.0}) + "\n{torn")
    got = R.read_ledger(led)
    assert got["allocations"]["test2"]["over"] and got["over_hard_cap"] and got["unknown_allocations"]["mystery"]
    assert not (tmp_path / "ledger.jsonl.lock").exists()                  # read-only: no lock file made
    rep = build(tmp_path, {**real, "ledger": led})
    assert "over_cap" in [a["id"] for a in rep["next"]["addenda"]] and "**YES**" in R.render_markdown(rep)
    assert R.read_ledger(tmp_path / "absent.jsonl") is None


# ------------------------------------------------------------------------------------------------ no leaks

def test_no_ids_page_content_or_paths_leak(tmp_path, real):
    t1 = _edit(real["t1"], lambda d: d.update(per_user={"USER-secret-1": 0.5}, sample_keys=["SESSION-secret-0:1"]))
    t2 = _edit(real["t2"], lambda d: (d["provenance"].update(goals=[{"text": "PRODUCT-secret lamp"}]),
                                      d["invocations"][0].update(argv=["/Users/SECRET-home/x"])))
    ck = _edit(real["checker"], lambda d: d.update(failed=[{"session_id": "SESSION-secret-9", "error": "boom"}]))
    assert "persona_ids" in json.dumps(real["t2"])
    rep = build(tmp_path, real, t1=t1, t2=t2, checker=ck)
    md, js = R.write_report(rep, tmp_path / "o" / "r.md")
    text = Path(md).read_text() + Path(js).read_text()
    for bad in ("secret", "SECRET", "persona_ids", "session_id", "user_id", str(tmp_path), str(Path.home())):
        assert bad not in text, bad
    pid = real["t2"]["stages"]["baseline"]["persona_ids"][0]
    assert pid not in text
    assert "1 sampled sessions raised" in text                              # counted, not named


# ------------------------------------------------------------------------------------------------ format guards

def test_the_real_writers_still_produce_the_fields_the_report_reads(real):
    """Fails when a writer renames or drops a field this report depends on (their formats are not ours to change)."""
    t2 = real["t2"]
    assert {"status", "label", "provenance", "stages", "incomplete_stages", "invocations", "redrawn_stages",
            "scorer", "dev", "dev_stages"} <= set(t2)
    assert t2["dev"] is False and "dev" in next(e for e in t2["invocations"] if e["event"] == "start")["args"]
    assert {"commit", "dirty", "model", "prompt_commit", "records_match_config", "goals_sha256",
            "goals_sha256_in_baseline_meta"} <= set(t2["provenance"])
    sc = t2["scorer"]
    assert {"results", "models", "prompt_commits", "not_run", "funnels"} <= set(sc) and "mean_steps" in sc["funnels"]["A"]
    r = sc["results"]
    assert {"aa", "determinism", "mechanical", "defects", "invariance", "endings", "go"} <= set(r)
    assert {"criteria", "all_pass"} <= set(r["go"]) and {"number", "name", "passed", "reason"} == set(r["go"]["criteria"][0])
    assert {"n", "n01", "n10", "p_value", "requested", "required", "incomplete", "verdict", "effect", "pairing"} <= set(r["aa"])
    assert {"sequence_rate", "n", "incomplete", "verdict", "pairing"} <= set(r["determinism"])
    d = r["defects"]["results"]["hide-price"]
    assert {"n", "effect", "p_value", "threshold", "passed", "verdict", "incomplete", "underpowered", "pairing"} <= set(d)
    assert {"diff", "ci"} <= set(d["effect"]) and {"unusable", "excluded_error_pairs", "unpaired_a", "unpaired_b"} <= set(d["pairing"])
    i = r["invariance"]["results"]["rename-classes"]
    assert {"classification", "p_two_sided", "pipeline_check", "low_exposure", "underpowered", "incomplete"} <= set(i)
    assert {"sessions", "step_cap_share", "shares", "warning"} <= set(r["endings"]) and "ci" in r["endings"]["shares"]["step_cap"]
    assert {"usd_per_session", "sessions", "gpu_usd"} <= set(t2["stages"]["baseline"])
    assert {"gpu_usd", "sessions"} <= set(t2["stages"]["edit:hide-price"])
    start = next(e for e in t2["invocations"] if e["event"] == "start")
    assert {"invocation", "time", "commit", "dirty_code", "args"} <= set(start)
    assert {"model", "prompt_commit", "only", "concurrency", "n_baseline"} <= set(start["args"])
    assert {"stage", "time", "records_before", "records_after"} <= set(test2.redrawn_stages(
        [{"stage_files": {"s": {"records": 2, "done": True}}}, {"time": "t", "stage_files": {"s": {"records": 0, "done": False}}}])[0])
    t1 = real["t1"]
    assert {"label", "models", "prompt_commits", "predictors", "decision", "n_users", "n_steps", "dropped_unaligned",
            "mapping"} <= set(t1)
    assert {"alpha", "margin", "level", "usable_tests", "usable", "best", "noninferiority", "eligible", "pick",
            "persona_check", "usd_per_step"} <= set(t1["decision"])
    assert {"model", "vs", "estimate", "p", "holm_reject"} <= set(t1["decision"]["usable_tests"][0])
    assert {"estimate", "p", "keep_persona"} <= set(t1["decision"]["persona_check"])
    assert {"macro_recall", "macro_recall_ci95", "invalid_rate", "usd_per_step", "seconds_per_step", "truncated_share",
            "gpu_usd_per_step", "mean_in_flight"} <= set(t1["predictors"]["fake-model"])
    ck = real["checker"]
    assert {"checker_model", "crowd_model", "sample", "steps", "outcomes", "stopped", "cost"} <= set(ck)
    assert {"sessions", "steps", "type_agreement", "exact_agreement", "replay_mismatches"} <= set(ck["steps"]["all"])
    assert {"usd", "usd_per_step", "checked_steps"} <= set(ck["cost"])
