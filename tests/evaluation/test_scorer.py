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
        "schema_version": "1.0", "model": "qwen-test", "prompt_commit": "pc1", "session_id": f"{crowd}/{pid}/{version}", "crowd_id": crowd, "store": "t",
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
            out.append(rec(pid, i, "A", None, first=kind[0] == "1", atc=kind[0] == "1"))
            out.append(rec(pid, i, "B", edit, first=kind[1] == "1", atc=kind[1] == "1", exposed_at=3))
            i += 1
    return out


def test_funnel_known_numbers():
    rs = [rec("a", 1, first=True), rec("b", 2, end="leave", section="s-price"), rec("c", 3, end="step_cap"),
          rec("d", 4, end="leave", section="s-price"), rec("e", 5, error=True, section=None),
          rec("a", 1, "B", first=True, atc=True)]
    f = sc.funnel(rs)
    assert f["A"].sessions == 5 and f["A"].first_step_rate == pytest.approx(0.2)
    assert f["A"].endings == {"leave": 2, "step_cap": 1, "checkout": 1, "error": 1, "other": 0}
    assert f["A"].leave_by_section == {"s-price": 2}
    assert f["A"].median_steps_to_first_step == 3.0 and f["A"].error_share == pytest.approx(0.2)
    assert f["B"].add_to_cart_rate == 1.0 and f["B"].reached_checkout_rate == 1.0


def test_pairing_unpaired_and_errors_counted():
    rs = [rec("p1", 1, first=True), rec("p1", 1, "B", edit="x", first=False),
          rec("p2", 2), rec("p2", 2, "B", edit="x", error=True),
          rec("p3", 3),                      # unpaired A
          rec("p4", 4, "B", edit="x"),                 # unpaired B
          rec("p5", 5), rec("p5", 9, "B", edit="x")]   # same persona, different seed: unpaired under persona_seed
    ps = sc.pairs(rs)
    assert ps.pairs == [(1, 0)]
    assert len(ps.unpaired_a) == 2 and len(ps.unpaired_b) == 2 and len(ps.excluded_error) == 1
    assert ps.errors_b == 1 and "dropped" in ps.counts()["error_rule"]
    assert sc.pairs(rs, match="persona").n == 2
    c = sc.compare(rs, "A", "B", edit="x", n_boot=200)
    assert any("unpaired" in x for x in c.notes) and any("error" in x for x in c.notes)


def test_compare_difference_and_exposure():
    rs = crowd((50, 40, 10), None, 200, edit="e1")
    c = sc.compare(rs, "A", "B", edit="e1", n_boot=500)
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
    r = sc.aa_null_symmetry(rs, "A", "B", n_boot=200)
    assert r.passed and r.n == 300 and r.verdict == "pass"
    skew = [x for x in rs]
    for j in range(30):  # make 15 more A-only
        skew += [rec(f"q{j}", j, "A", first=True), rec(f"q{j}", j + 99, "B", first=False)]
    assert not sc.aa_null_symmetry(skew, "A", "B", n_boot=200).passed


def test_determinism_reports_both():
    rs = []
    for i in range(10):
        rs.append(rec(f"p{i}", i, "A", first=True, steps=[
            {"step": 0, "action": {"type": "click", "target": "e-0"}, "target": None},
            {"step": 1, "action": {"type": "click", "target": "e-1"}, "target": None}]))
        sb = [{"step": 0, "action": {"type": "click", "target": "e-0"}, "target": None},
              {"step": 1, "action": {"type": "click", "target": "e-1" if i else "e-9"}, "target": None}]
        rs.append(rec(f"p{i}", i, "B", first=True, steps=sb))  # one sequence differs
    d = sc.determinism_rate(rs, "A", "B", requested=10)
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
    aa = sc.aa_null_symmetry(crowd((50, 5, 5), None, 100), "A", "B", n_boot=50, requested=100)
    det = sc.determinism_rate(crowd((50, 0, 0), None, 50), "A", "B", requested=50)
    mech = sc.mechanical_check(crowd((60, 40, 0), None, 150, edit="remove-add-to-cart"), "remove-add-to-cart", n_boot=50)
    d = (crowd((60, 30, 5), None, 200, edit="hide-price") + crowd((60, 30, 5), None, 200, edit="vague-cta")
         + crowd((60, 8, 8), None, 200, edit="pricing-below-fold"))
    inv = (crowd((60, 3, 3), None, 300, edit="paraphrase-copy") + crowd((60, 3, 3), None, 300, edit="reorder-footer")
           + crowd((40, 0, 0), None, 150, edit="rename-classes"))
    en = sc.ending_mix([rec(f"p{i}", i) for i in range(10)])
    return {"aa": aa, "determinism": det, "mechanical": mech, "defects": sc.defect_family(d, ["hide-price", "vague-cta", "pricing-below-fold"], n_boot=50),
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
    r["aa"] = sc.aa_null_symmetry(crowd((50, 30, 2), None, 100), "A", "B", n_boot=50, requested=100)
    assert not sc.go_no_go(r).criteria[0].passed
    r = dict(base)
    r["mechanical"] = sc.mechanical_check(crowd((60, 2, 2), None, 100, edit="m"), "m", n_boot=50)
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
    rep = sc.score(rs, baseline_crowd="c1", n_boot=50)
    md = sc.render_markdown(rep, commit="abc1234")
    assert sc.MOCK_LABEL in md and "abc1234" in md and "qwen-test" in md and "pc1" in md and "nominal" in md
    assert "Pairing:" not in md or "personas only on A" in md and "EVERY session" in md
    assert not re.search(r"\bNone\b|\bnan\b|\binf\b", md)
    empty = sc.render_markdown(sc.score([], baseline_crowd="c1", n_boot=50), commit="c")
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
    r = sc.aa_null_symmetry(rs, "A", "B", requested=40)
    assert r.passed and r.p_value == 1.0 and "pipeline check" in r.verdict


# ---- the independent review's fixes (3.3)

def test_duplicate_keys_raise_instead_of_resolving_by_file_order():
    rs = [rec("p1", 1), rec("p1", 1, "B", edit="x", error=True), rec("p1", 1, "B", edit="x", first=True)]
    rs[2]["session_id"] = "c1/p1/B-retry"
    with pytest.raises(sc.DuplicateSessions, match="duplicate pairing keys"):
        sc.pairs(rs, edit="x")


def test_a_session_on_both_sides_and_pooled_crowds_are_refused():
    rs = [rec(f"p{i}", i, first=i % 2 == 0) for i in range(10)]
    with pytest.raises(ValueError, match="both sides"):
        sc.aa_null_symmetry(rs, "A", "A")                      # a session paired with itself would pass trivially
    base = [rec(f"p{i}", i, crowd="base") for i in range(10)]
    rerun = [rec(f"p{i}", i, crowd="aa") for i in range(10)]   # same persona AND seed: duplicates when pooled
    with pytest.raises(ValueError, match="both sides"):
        sc.determinism_rate(base + rerun, "A", {"crowd_id": "aa"})   # the A selector pools the re-run too
    with pytest.raises(sc.DuplicateSessions):
        sc.pairs(base + rerun, "A", "B")           # pooled A sessions share persona and seed
    assert sc.determinism_rate(base + rerun, {"crowd_id": "base"}, {"crowd_id": "aa"}).n == 10


def test_edit_must_be_named():
    with pytest.raises(ValueError, match="explicit edit"):
        sc.compare([], "A", "B", edit="")
    with pytest.raises(TypeError):
        sc.defect_test([])                                      # no edit=None pooling default
    with pytest.raises(TypeError):
        sc.invariance_test([])


def test_mixed_model_or_prompt_commit_in_one_comparison_fails():
    rs = crowd((50, 10, 0), None, 100, edit="x")
    rs[1]["model"] = "other-model"
    with pytest.raises(sc.MixedProvenance):
        sc.pairs(rs, edit="x")
    rs[1]["model"] = "qwen-test"
    rs[1]["prompt_commit"] = "pc2"
    with pytest.raises(sc.MixedProvenance):
        sc.defect_test(rs, "x")


def test_incomplete_edit_is_flagged_not_scored_as_complete():
    rs = crowd((20, 20, 0), None, 40, edit="hide-price")        # 40 pairs, a clear fall, but the pilot needs 100
    r = sc.defect_test(rs, "hide-price")
    assert r.incomplete and not r.passed and "incomplete (40 of 100" in r.verdict
    inv = sc.invariance_test(crowd((20, 0, 0), None, 40, edit="rename-classes"), "rename-classes")
    assert inv.classification == "incomplete" and not inv.holm_adjusted and "NOT Holm-adjusted" in inv.verdict
    ss = sc.SampleSize("defect", 100, 0.6, 400, 440, 100, 250, 250, "cap", True)
    big = crowd((60, 8, 8), None, 250, edit="hide-price")
    u = sc.defect_test(big, "hide-price", sample_size=ss)
    assert not u.passed and u.underpowered and "underpowered" in u.verdict
    short = sc.defect_test(crowd((60, 30, 0), None, 120, edit="hide-price"), "hide-price", sample_size=ss)
    assert short.incomplete and "of 250 required" in short.verdict      # the pilot's target is the requirement


def test_pipeline_check_wording_and_a4_rule():
    r = sc.invariance_test(crowd((40, 0, 0), None, 150, edit="rename-classes"), "rename-classes")
    assert r.classification == "pass" and "zero discordant pairs on the first-step outcome" in r.verdict
    assert "all sessions identical" not in r.verdict


def test_holm_levels_only_for_tested_hypotheses():
    rs = (crowd((60, 30, 5), None, 200, edit="d1") + crowd((60, 8, 8), None, 200, edit="d2")
          + crowd((60, 20, 4), None, 200, edit="d3"))
    fam = sc.defect_family(rs, ["d1", "d2", "d3"], n_boot=50)
    # order by p: d1 (tested at 0.05/3, rejected), d3 (0.05/2, rejected), d2 (0.05, not rejected): all three tested
    assert fam.results["d2"].threshold == pytest.approx(0.05)
    rs = (crowd((60, 8, 8), None, 200, edit="d1") + crowd((60, 8, 7), None, 200, edit="d2")
          + crowd((60, 20, 4), None, 200, edit="d3"))
    fam = sc.defect_family(rs, ["d1", "d2", "d3"], n_boot=50)
    # d3 first and rejected; the next one fails, so the last is never tested
    assert sorted((r.threshold is None) for r in fam.results.values()) == [False, False, True]


def test_unknown_endings_are_counted_as_other_and_zero_sessions_fail_criterion_5():
    rs = [rec("a", 1), rec("b", 2, end="timeout"), rec("c", 3, end="step_cap")]
    f = sc.funnel(rs)["A"]
    assert f.endings["other"] == 1 and sum(f.endings.values()) == 3
    en = sc.ending_mix(rs)
    assert en.shares["other"]["count"] == 1
    assert not sc.go_no_go({"endings": sc.ending_mix([])}).criteria[4].passed
    assert "no sessions" in sc.go_no_go({"endings": sc.ending_mix([])}).criteria[4].reason


def test_edit_roles_come_from_the_manifest():
    roles = sc.edit_roles()
    assert roles["mechanical"] == "remove-add-to-cart" and sc.PRICE_EDIT in roles["defects"]
    assert set(roles["invariance"]) == {"paraphrase-copy", "reorder-footer", "rename-classes"}


def test_score_scopes_by_crowd_lists_missing_edits_and_prints_pairing():
    rs = (crowd((60, 30, 5), None, 200, edit="hide-price")
          + [dict(r, crowd_id="aa", session_id=r["session_id"].replace("c1", "aa"), seed=r["seed"] + 5000)
             for r in crowd((50, 5, 5), None, 100) if r["page_version"] == "A"])
    ss = {"hide-price": sc.SampleSize("defect", 100, 0.2, 150, 165, 100, 250, 165, None, False)}
    rep = sc.score(rs, baseline_crowd="c1", aa_crowd="aa", sample_sizes=ss, n_boot=50)
    assert "aa" in rep.results and "defects" not in rep.results and "invariance" not in rep.results
    assert any("vague-cta" in x for x in rep.not_run) and rep.sample_sizes == ss
    md = sc.render_markdown(rep, commit="c")
    assert "## Not run" in md and "Pairing:" in md and "personas only on A" in md


def test_mechanical_check_is_scored_on_add_to_cart_not_first_step():
    """A6: removing the button moves add-to-cart, while first step (selects, checkout controls) stays put."""
    recs = []
    for i in range(100):
        a_atc = i < 50
        recs.append(rec(f"m{i}", i, "A", None, first=True, atc=a_atc))
        recs.append(rec(f"m{i}", i, "B", "remove-add-to-cart", first=True, atc=False, exposed_at=3))
    m = sc.mechanical_check(recs, "remove-add-to-cart", n_boot=50)
    assert m.passed and m.outcome == "add_to_cart" and m.effect.outcome == "add_to_cart"
    assert m.effect.rate_a == 0.5 and m.effect.rate_b == 0.0 and "add-to-cart rate fell" in m.verdict
    assert "first-step outcome" in m.outcome_why and m.expected.startswith("add-to-cart")
    # the old scoring on first step could not pass this
    assert not sc.defect_test(recs, "remove-add-to-cart", n_boot=50).passed
    md = sc.render_markdown(sc.Report(funnels={}, results={"mechanical": m}), commit="c")
    assert "Outcome used: **add_to_cart**" in md and "add-to-cart rate 50.0% to 0.0%" in md
    go = sc.go_no_go({"mechanical": m}).criteria[1]
    assert go.passed and "scored on add_to_cart" in go.reason


def test_mechanical_check_fails_when_add_to_cart_does_not_fall():
    recs = []
    for i in range(100):
        recs.append(rec(f"m{i}", i, "A", None, first=True, atc=True))
        recs.append(rec(f"m{i}", i, "B", "remove-add-to-cart", first=False, atc=True, exposed_at=3))
    assert not sc.mechanical_check(recs, "remove-add-to-cart", n_boot=50).passed


# ---- review fixes (A6): minimum n for 4a, exactly the attempted personas, baseline errors, funnel, limits

def _rerun(n, crowd_id="aa", flips=0):
    off = 0 if crowd_id == "det" else 500            # determinism: same seeds; null symmetry: fresh seeds
    base = [rec(f"p{i}", i, crowd="base", first=i % 2 == 0) for i in range(n)]
    re_ = [rec(f"p{i}", off + i, crowd=crowd_id, first=(i % 2 == 0) != (i < flips)) for i in range(n)]
    return base, re_


def test_4a_needs_90_percent_of_requested_pairs_or_is_incomplete_not_a_pass():
    base, re_ = _rerun(269)
    a, b = {"crowd_id": "base"}, {"crowd_id": "aa"}
    r = sc.aa_null_symmetry(base + re_, a, b, n_boot=50, requested=300)
    assert r.required == 270 and r.incomplete and not r.passed and "incomplete (269" in r.verdict
    base, re_ = _rerun(270)
    r = sc.aa_null_symmetry(base + re_, a, b, n_boot=50, requested=300)
    assert r.passed and not r.incomplete
    # determinism: 44 of 50 is incomplete, 45 is complete
    b44, r44 = _rerun(44, "det")
    assert sc.determinism_rate(b44 + r44, a, {"crowd_id": "det"}, requested=50).incomplete
    b45, r45 = _rerun(45, "det")
    assert not sc.determinism_rate(b45 + r45, a, {"crowd_id": "det"}, requested=50).incomplete


def test_go_criterion_1_fails_on_an_incomplete_4a_even_with_pairs():
    base, re_ = _rerun(200)
    a, b = {"crowd_id": "base"}, {"crowd_id": "aa"}
    aa = sc.aa_null_symmetry(base + re_, a, b, n_boot=50, requested=300)
    bd, rd = _rerun(50, "det")
    det = sc.determinism_rate(bd + rd, a, {"crowd_id": "det"}, requested=50)
    c1 = sc.go_no_go({"aa": aa, "determinism": det}).criteria[0]
    assert not c1.passed and "200 of 300" in c1.reason
    base, re_ = _rerun(300)
    aa = sc.aa_null_symmetry(base + re_, a, b, n_boot=50, requested=300)
    assert sc.go_no_go({"aa": aa, "determinism": det}).criteria[0].passed
    assert not sc.go_no_go({"aa": aa}).criteria[0].passed                       # determinism not run
    bd, rd = _rerun(30, "det")
    det30 = sc.determinism_rate(bd + rd, a, {"crowd_id": "det"}, requested=50)
    assert not sc.go_no_go({"aa": aa, "determinism": det30}).criteria[0].passed


def test_extra_b_records_are_an_error_not_silently_scored():
    recs = crowd((50, 5, 5), None, 100, edit="hide-price")
    ids = sorted({r["persona"]["persona_id"] for r in recs})
    ok = sc.pairs(recs, edit="hide-price", attempted=ids)
    assert ok.n == 100
    with pytest.raises(sc.ExtraRecords, match="did not attempt"):
        sc.pairs(recs, edit="hide-price", attempted=ids[:90])
    with pytest.raises(sc.ExtraRecords):
        sc.defect_family(recs, ["hide-price"], attempted={"hide-price": ids[:90]})
    # extra A records (baseline personas beyond the attempted ones) are simply out of scope, and counted
    assert sc.pairs(recs, edit="hide-price", attempted=ids).n_a == 100


def test_baseline_errors_that_were_never_forked_count_toward_the_5_percent_cutoff():
    """Baseline errors have no B session (compare_edit never forks them): 10 of 100 attempted is unusable."""
    recs = []
    for i in range(100):
        bad = i < 10
        recs.append(rec(f"b{i}", i, "A", None, first=True, error=bad))
        if not bad:
            recs.append(rec(f"b{i}", i, "B", "paraphrase-copy", first=True, exposed_at=3))
    ids = [f"b{i}" for i in range(100)]
    without = sc.pairs(recs, edit="paraphrase-copy")
    assert not without.unusable                                   # the old blind spot
    ps = sc.pairs(recs, edit="paraphrase-copy", attempted=ids)
    assert ps.unusable and ps.error_share_a == pytest.approx(0.10) and ps.counts()["baseline_errors_never_forked"] == 10
    r = sc.invariance_family(recs, ["paraphrase-copy"], sample_sizes={"paraphrase-copy": sc.SampleSize(
        "invariance", 100, 0.0, 1, 1, 1, 300, 90, None, False)}, attempted={"paraphrase-copy": ids}, n_boot=50)
    assert r.results["paraphrase-copy"].classification == "unusable"


def test_funnel_keeps_the_baseline_crowd_apart_from_its_reruns():
    base = [rec(f"p{i}", i, crowd="base", first=True) for i in range(10)]
    det = [rec(f"p{i}", i, crowd="det", first=False) for i in range(5)]
    f = sc.funnel(base + det, "base")
    assert f["A"].sessions == 10 and f["A"].first_step_rate == 1.0
    assert f["det (A)"].sessions == 5 and f["det (A)"].first_step_rate == 0.0
    assert sc.funnel(base + det)["A"].sessions == 15                       # the old pooled behaviour is opt-out only


def test_low_exposure_neutral_edit_is_labelled_next_to_its_verdict():
    recs = []
    for i in range(100):
        recs.append(rec(f"n{i}", i, "A", None, first=i % 2 == 0))
        recs.append(rec(f"n{i}", i, "B", "rename-classes", first=i % 2 == 0, exposed_at=3 if i < 5 else None))
    r = sc.invariance_test(recs, "rename-classes", n_boot=50)
    assert r.low_exposure and r.verdict.startswith("low exposure: mostly unchanged sessions")
    recs2 = [dict(x, first_exposure_step=3 if x["page_version"] == "B" else None) for x in recs]
    assert not sc.invariance_test(recs2, "rename-classes", n_boot=50).low_exposure


def test_report_prints_secondary_outcomes_exposure_and_the_known_limits():
    roles = {"mechanical": "m", "defects": ("d1", "d2", "d3"), "invariance": ("n1", "n2", "n3")}
    recs = []
    for e in ("m", "d1", "d2", "d3", "n1", "n2", "n3"):
        for i in range(100):
            recs.append(rec(f"{e}{i}", i, "A", None, first=i % 2 == 0, atc=i % 2 == 0, crowd="base"))
            recs.append(rec(f"{e}{i}", i, "B", e, first=i % 2 == 0, atc=i % 4 == 0, crowd="base",
                            exposed_at=2 if i < 30 else None))
    rep = sc.score(recs, baseline_crowd="base", roles=roles, n_boot=50)
    md = sc.render_markdown(rep, commit="c")
    assert "Paired add-to-cart rate" in md and "Paired leave rate" in md
    assert "30 of 100 scored B sessions were forked" in md and "70 never saw" in md
    assert "SECONDARY, exposed-only effect" in md
    assert "## Known limits (pre-registration section 7)" in md
    assert sum(1 for x in sc.KNOWN_LIMITS if x in md) == 6 == len(sc.KNOWN_LIMITS)
