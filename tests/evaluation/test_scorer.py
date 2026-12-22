"""Tests for ecosim.evaluation.scorer on synthetic records valid per docs/logs.md."""

import json
import random
import re

import pytest

from ecosim.evaluation import scorer as sc


def rec(pid, seed, version="A", edit=None, first=False, end=None, section=None, crowd="c1", exposed_at=None,
        error=False, atc=False, steps=None, ps=0.5, income="50-75k", texts=()):
    end = "error" if error else (end or ("checkout" if first else "leave"))
    st = steps if steps is not None else [
        {"step": i, "action": {"type": "click", "target": f"e-{i}"}, "target": {"id": f"e-{i}", "role": "link", "text": t}}
        for i, t in enumerate(texts or ["x"])]
    return {
        "schema_version": "1.0", "session_id": f"{crowd}/{pid}/{version}", "crowd_id": crowd, "store": "t",
        "page_version": version, "edit": edit, "seed": seed, "persona": {
            "persona_id": pid, "price_sensitivity": ps, "income_band": income},
        "first_exposure_step": exposed_at, "steps": st,
        "outcome": {"end": end, "step": len(st), "section": section, "first_step": first,
                    "first_step_at": 2 if first else None, "add_to_cart": atc, "add_to_cart_at": 1 if atc else None,
                    "reached_checkout": end == "checkout"}}


def crowd(rates_a, rates_b, n, edit=None, seed=0, discordant_only=False):
    """n pairs; a_i / b_i drawn independently-ish: exact counts given as (n11, n10, n01) tuples."""
    n11, n10, n01 = rates_a
    out, i = [], 0
    for kind, cnt in (("11", n11), ("10", n10), ("01", n01), ("00", n - n11 - n10 - n01)):
        for _ in range(cnt):
            pid = f"{edit or 'x'}-p{i}"
            out.append(rec(pid, i, "A", None, first=kind[0] == "1"))
            out.append(rec(pid, i, "B", edit, first=kind[1] == "1", exposed_at=3))
            i += 1
    return out


def test_funnel_known_numbers():
    rs = [rec("a", 1, first=True), rec("b", 2, end="leave", section="s-price"), rec("c", 3, end="step_cap"),
          rec("d", 4, end="leave", section="s-price"), rec("e", 5, error=True, section=None),
          rec("a", 1, "B", first=True, atc=True)]
    f = sc.funnel(rs)
    assert f["A"].sessions == 5 and f["A"].first_step_rate == pytest.approx(0.2)
    assert f["A"].endings == {"leave": 2, "step_cap": 1, "checkout": 1, "error": 1}
    assert f["A"].leave_by_section == {"s-price": 2}
    assert f["A"].median_steps_to_first_step == 3.0 and f["A"].error_share == pytest.approx(0.2)
    assert f["B"].add_to_cart_rate == 1.0 and f["B"].reached_checkout_rate == 1.0


def test_pairing_unpaired_and_errors_counted():
    rs = [rec("p1", 1, first=True), rec("p1", 1, "B", first=False),
          rec("p2", 2), rec("p2", 2, "B", error=True),
          rec("p3", 3),                      # unpaired A
          rec("p4", 4, "B"),                 # unpaired B
          rec("p5", 5), rec("p5", 9, "B")]   # same persona, different seed: unpaired under persona_seed
    ps = sc.pairs(rs)
    assert ps.pairs == [(1, 0)]
    assert len(ps.unpaired_a) == 2 and len(ps.unpaired_b) == 2 and len(ps.excluded_error) == 1
    assert ps.errors_b == 1 and ps.counts()["error_rule"] == "exclude"
    assert sc.pairs(rs, match="persona").n == 2
    assert sc.pairs(rs, errors="as_failure").n == 2
    c = sc.compare(rs, n_boot=200)
    assert any("unpaired" in x for x in c.notes) and any("error" in x for x in c.notes)


def test_compare_difference_and_exposure():
    rs = crowd((50, 40, 10), None, 200)
    c = sc.compare(rs, n_boot=500)
    assert c.primary.diff == pytest.approx(-0.15) and c.primary.n01 == 10 and c.primary.n10 == 40
    assert c.primary.ci[0] < -0.15 < c.primary.ci[1]
    assert c.primary.p_b_lower < 0.001 and c.primary.p_b_higher > 0.99
    assert c.exposure["share_exposed"] == 1.0 and c.exposed_only.n == 200


def test_planted_defect_detected_right_direction_only():
    down = crowd((60, 30, 5), None, 200, edit="hide-price")      # 15-point fall
    assert sc.defect_test(down, "hide-price", n_boot=200).passed
    up = crowd((60, 5, 30), None, 200, edit="hide-price")        # rose
    r = sc.defect_test(up, "hide-price", n_boot=200)
    assert not r.passed and "WRONG" in r.verdict


def test_defect_family_holm():
    rs = (crowd((60, 30, 5), None, 200, edit="d1") + crowd((60, 8, 8), None, 200, edit="d2")
          + crowd((60, 20, 4), None, 200, edit="d3"))
    fam = sc.defect_family(rs, ["d1", "d2", "d3"], n_boot=200)
    assert [fam.results[e].passed for e in ("d1", "d2", "d3")] == [True, False, True]
    assert fam.results["d1"].threshold == pytest.approx(0.05 / 3)


def test_null_passes_symmetry_and_asymmetry_fails():
    rs, i = [], 0
    for kind, cnt in (("10", 20), ("01", 20), ("11", 60), ("00", 200)):
        for _ in range(cnt):
            rs += [rec(f"p{i}", i, "A", first=kind[0] == "1"), rec(f"p{i}", i + 1000, "B", first=kind[1] == "1")]
            i += 1
    r = sc.aa_null_symmetry(rs, n_boot=200)
    assert r.passed and r.n == 300 and r.verdict == "pass"
    skew = [x for x in rs]
    for j in range(30):  # make 15 more A-only
        skew += [rec(f"q{j}", j, "A", first=True), rec(f"q{j}", j + 99, "B", first=False)]
    assert not sc.aa_null_symmetry(skew, n_boot=200).passed


def test_determinism_reports_both():
    rs = []
    for i in range(10):
        rs.append(rec(f"p{i}", i, "A", first=True, steps=[
            {"step": 0, "action": {"type": "click", "target": "e-0"}, "target": None},
            {"step": 1, "action": {"type": "click", "target": "e-1"}, "target": None}]))
        sb = [{"step": 0, "action": {"type": "click", "target": "e-0"}, "target": None},
              {"step": 1, "action": {"type": "click", "target": "e-1" if i else "e-9"}, "target": None}]
        rs.append(rec(f"p{i}", i, "B", first=True, steps=sb))  # one sequence differs
    d = sc.determinism_rate(rs)
    assert d.sequence_differs == 1 and d.outcome_differs == 0 and d.sequence_rate == 0.1
    assert "nondeterministic" in d.verdict


def test_invariance_pipeline_check_and_fail_precedence():
    ident = crowd((40, 0, 0), None, 150, edit="rename-classes")
    r = sc.invariance_test(ident, "rename-classes", n_boot=200)
    assert r.pipeline_check and r.classification == "pass" and "pipeline check" in r.verdict
    bad = crowd((60, 25, 3), None, 300, edit="paraphrase-copy")
    fam = sc.invariance_family(ident + bad + crowd((60, 3, 3), None, 300, edit="reorder-footer"),
                               ["rename-classes", "paraphrase-copy", "reorder-footer"], n_boot=200)
    assert fam.results["paraphrase-copy"].classification == "fail"
    assert fam.results["rename-classes"].pipeline_check


def test_pilot_sample_size_clamps():
    low = [(0, 0)] * 100
    assert sc.pilot_sample_size(low, "defect").n == 100 and sc.pilot_sample_size(low, "defect").clamped == "minimum"
    assert sc.pilot_sample_size(low, "invariance").n == 100
    hi = [(0, 1)] * 30 + [(1, 0)] * 30 + [(0, 0)] * 40       # 60% discordance
    d, v = sc.pilot_sample_size(hi, "defect"), sc.pilot_sample_size(hi, "invariance")
    assert d.n == 250 and d.underpowered and v.n == 300 and v.underpowered
    mid = [(0, 1)] * 10 + [(1, 0)] * 10 + [(0, 0)] * 80      # 20%: TOST 686 raw -> capped; defect between
    m = sc.pilot_sample_size(mid, "defect")
    assert 100 < m.n <= 250 and m.inflated_n == -(-m.formula_n * 11 // 10)
    # direction blind
    flipped = [(b, a) for a, b in mid]
    assert sc.pilot_sample_size(flipped, "defect").n == m.n


def test_endings_flag_threshold_and_coherence():
    rs = [rec(f"p{i}", i, end="step_cap" if i < 21 else "leave") for i in range(100)]
    assert sc.ending_mix(rs).warning
    rs = [rec(f"p{i}", i, end="step_cap" if i < 20 else "leave") for i in range(100)]
    assert not sc.ending_mix(rs).warning          # exactly 20% does not trigger
    coh = []
    for i in range(60):
        hi = i >= 40
        coh.append(rec(f"p{i}", i, ps=i / 60, end="leave" if hi else "checkout", first=not hi,
                       texts=["See price"] if hi else ["Add"]))
    c = sc.persona_coherence(coh, n_boot=200)
    assert c.third_size == 20 and c.diff_leave_rate == 1.0 and c.diff_price_rate == 1.0
    assert "income" in c.income_note


def _ok_results():
    aa = sc.aa_null_symmetry(crowd((50, 5, 5), None, 100), n_boot=50)
    mech = sc.defect_test(crowd((60, 40, 0), None, 150, edit="remove-add-to-cart"), "remove-add-to-cart", n_boot=50)
    d = (crowd((60, 30, 5), None, 200, edit="hide-price") + crowd((60, 30, 5), None, 200, edit="vague-cta")
         + crowd((60, 8, 8), None, 200, edit="pricing-below-fold"))
    inv = (crowd((60, 3, 3), None, 300, edit="paraphrase-copy") + crowd((60, 3, 3), None, 300, edit="reorder-footer")
           + crowd((40, 0, 0), None, 150, edit="rename-classes"))
    en = sc.ending_mix([rec(f"p{i}", i) for i in range(10)])
    return {"aa": aa, "mechanical": mech, "defects": sc.defect_family(d, ["hide-price", "vague-cta", "pricing-below-fold"], n_boot=50),
            "invariance": sc.invariance_family(inv, ["paraphrase-copy", "reorder-footer", "rename-classes"], n_boot=50),
            "endings": en}


def test_go_all_pass_then_each_criterion_fails():
    base = _ok_results()
    g = sc.go_no_go(base)
    assert g.all_pass, [c.reason for c in g.criteria]
    for key, num in (("aa", 1), ("mechanical", 2), ("defects", 3), ("invariance", 4), ("endings", 5)):
        r = dict(base)
        r.pop(key)
        assert [c.passed for c in sc.go_no_go(r).criteria][num - 1] is False   # not run
    # genuine failures
    r = dict(base)
    r["aa"] = sc.aa_null_symmetry(crowd((50, 30, 2), None, 100), n_boot=50)
    assert not sc.go_no_go(r).criteria[0].passed
    r = dict(base)
    r["mechanical"] = sc.defect_test(crowd((60, 2, 2), None, 100, edit="m"), "m", n_boot=50)
    assert not sc.go_no_go(r).criteria[1].passed
    # hide-price not among the passes
    d = (crowd((60, 8, 8), None, 200, edit="hide-price") + crowd((60, 30, 5), None, 200, edit="vague-cta")
         + crowd((60, 30, 5), None, 200, edit="pricing-below-fold"))
    r = dict(base)
    r["defects"] = sc.defect_family(d, ["hide-price", "vague-cta", "pricing-below-fold"], n_boot=50)
    assert not sc.go_no_go(r).criteria[2].passed
    # an invariance fail
    inv = (crowd((60, 25, 3), None, 300, edit="paraphrase-copy") + crowd((60, 3, 3), None, 300, edit="reorder-footer")
           + crowd((40, 0, 0), None, 150, edit="rename-classes"))
    r = dict(base)
    r["invariance"] = sc.invariance_family(inv, ["paraphrase-copy", "reorder-footer", "rename-classes"], n_boot=50)
    assert not sc.go_no_go(r).criteria[3].passed
    # step-cap warning, then explained
    r = dict(base)
    r["endings"] = sc.ending_mix([rec(f"p{i}", i, end="step_cap") for i in range(10)])
    assert not sc.go_no_go(r).criteria[4].passed
    assert sc.go_no_go(r, warning_explained=True).criteria[4].passed


def test_render_markdown_label_and_no_none_nan():
    rs = crowd((60, 30, 5), None, 200, edit="hide-price") + [rec("z", 1, "A", error=True)]
    rep = sc.score(rs, n_boot=50)
    md = sc.render_markdown(rep, commit="abc1234", model="qwen-test")
    assert sc.MOCK_LABEL in md and "abc1234" in md and "qwen-test" in md and "nominal" in md
    assert not re.search(r"\bNone\b|\bnan\b|\binf\b", md)
    empty = sc.render_markdown(sc.score([], n_boot=50), commit="c", model="m")
    assert not re.search(r"\bNone\b|\bnan\b", empty) and sc.MOCK_LABEL in empty
    json.dumps(rep.to_dict(), default=str)


# ---- A4: more than 5% of sessions ending in error on either side makes a comparison unusable

def _with_errors(n_err_b, n=100, edit="hide-price"):
    rs = crowd((60, 30, 0), None, n, edit=edit)
    bs = [r for r in rs if r["page_version"] == "B"]
    for r in bs[:n_err_b]:
        r["outcome"]["end"] = "error"
        r["outcome"]["first_step"] = False
    return rs


def test_five_percent_errors_is_still_usable_six_is_not():
    ok = sc.defect_test(_with_errors(5), "hide-price")
    assert not sc.pairs(_with_errors(5), edit="hide-price").unusable and ok.passed
    bad = sc.defect_test(_with_errors(6), "hide-price")
    assert sc.pairs(_with_errors(6), edit="hide-price").unusable
    assert not bad.passed and bad.verdict.startswith("unusable") and "A4" in bad.verdict


def test_unusable_on_the_a_side_counts_too():
    rs = crowd((60, 30, 0), None, 100, edit="hide-price")
    for r in [r for r in rs if r["page_version"] == "A"][:6]:
        r["outcome"]["end"] = "error"
    assert sc.pairs(rs, edit="hide-price").unusable


def test_unusable_flows_into_family_aa_invariance_and_go():
    rs = _with_errors(10)
    fam = sc.defect_family(rs, ["hide-price"])
    assert not fam.results["hide-price"].passed and fam.results["hide-price"].verdict.startswith("unusable")
    inv_recs = []
    for e in ("paraphrase-copy", "reorder-footer", "rename-classes"):
        inv_recs += crowd((50, 0, 0), None, 200, edit=e)
    clean = sc.invariance_family(inv_recs, ["paraphrase-copy", "reorder-footer", "rename-classes"])
    assert all(r.classification == "pass" for r in clean.results.values())
    for r in [r for r in inv_recs if r["edit"] == "rename-classes"][:20]:
        r["outcome"]["end"] = "error"
    fam2 = sc.invariance_family(inv_recs, ["paraphrase-copy", "reorder-footer", "rename-classes"])
    assert fam2.results["rename-classes"].classification == "unusable"
    g = sc.go_no_go({"invariance": fam2})
    c4 = [c for c in g.criteria if c.number == 4][0]
    assert not c4.passed and "unusable" in c4.reason
    a = [rec(f"q{i}", i, "A") for i in range(50)] + [rec(f"q{i}", 100 + i, "B", error=i < 10) for i in range(50)]
    assert not sc.aa_null_symmetry(a, "A", "B").passed
    assert sc.aa_null_symmetry(a, "A", "B").verdict.startswith("unusable")


def test_aa_with_zero_discordant_pairs_passes_but_is_labelled_a_pipeline_check():
    rs = [rec(f"z{i}", i, v, first=i % 2 == 0, crowd="c1" if v == "A" else "aa") for i in range(40) for v in "AB"]
    r = sc.aa_null_symmetry(rs, "A", "B")
    assert r.passed and r.p_value == 1.0 and "pipeline check" in r.verdict
