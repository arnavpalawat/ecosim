"""Prompt development on the tuning users (docs/prompt-dev.md). Synthetic OPeRA-shaped data with invented content:
no model call, no OPeRA data."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecosim.cognition.prompts import PROMPT_VARIANTS
from ecosim.evaluation import prompt_dev as D
from ecosim.evaluation.baselines import CLASSES, blank_row
from ecosim.profile import opera_actions as OA
from ecosim.profile import opera_adapter

COLS = ["session_id", "action_id", "timestamp", "action_type", "navigation_type", "simplified_html",
        "simplified_html_new_page", "url", "scroll_detail", "click_type", "semantic_id", "target", "input_text"]
PAGE = ("<title>{t}</title><main><h2>Details</h2><a href='/a' name='l.a'>Alpha</a><h2>Buy</h2>"
        "<button name='b.cart'>Add to cart</button><input type='text' name='nav.q' aria-label='Search'></main>")


def _tgt(tag="A", outer=""):
    return json.dumps({"tagName": tag, "id": "", "className": "", "innerText": "", "outerHTML": outer})


def row(kind, *, page="P", px=300, top=None, url="https://shop.example/p", text=None):
    """(action_type, navigation_type, html, url, scroll_detail, click_type, semantic_id, target, input_text)."""
    at, nt, ct, sem, tgt = kind, None, None, None, _tgt()
    if kind == "back":
        at, nt = "navigation", "back"
    elif kind in ("product_link", "purchase"):
        at, ct, sem = "click", kind, {"product_link": "l.a", "purchase": "b.cart"}[kind]
    elif kind == "input":
        sem, tgt = "nav.q", _tgt("INPUT", "<input type='text' name='nav.q'>")
    detail = json.dumps({"scroll_distance_y": px, "scroll_current_top": top if top is not None else max(px, 0)})
    return (at, nt, PAGE.format(t=page), url, detail if kind == "scroll" else None, ct, sem, tgt, text)


def write(tmp, rows, name="v"):
    d = tmp / name
    raw = d / "raw" / "OPeRA_full"
    cols = {c: [] for c in COLS}
    for i, (at, nt, html, url, detail, ct, sem, tgt, text) in enumerate(rows):
        for c, v in zip(COLS, ["s", f"s-{i}", f"2025-01-01T00:00:{i:02d}Z", at, nt, html, None, url, detail, ct, sem, tgt, text]):
            cols[c].append(v)
    (raw / "action" / "train").mkdir(parents=True)
    pq.write_table(pa.table(cols), raw / "action" / "train" / "train-00000-of-00001.parquet")
    (raw / "session" / "train").mkdir(parents=True)
    pq.write_table(pa.table({"session_id": ["s"], "user_id": ["u"], "action_count": [len(rows)]}),
                   raw / "session" / "train" / "train.parquet")
    (raw / "user" / "train").mkdir(parents=True)
    survey = json.dumps({"Personality": {"Big Five Scores": {"Extraversion": "High"}}})
    pq.write_table(pa.table({"user_id": ["u"], "survey": [survey], "raw_survey": [""], "interview_transcript": ["x"],
                             "interview_transcript_processed": ["x"]}), raw / "user" / "train" / "train.parquet")
    return d


PAST = [row("scroll", px=300), row("scroll", px=500), row("scroll", px=-200), row("product_link"),
        row("scroll", px=120), row("scroll", px=80)]
T = len(PAST)  # the step being predicted


def messages(data_dir, index=T):
    """Every candidate's prompt for step ``index``, built the way the replay builds it."""
    OA._session_history.cache_clear()
    step = next(s for s in OA.mapped_steps("s", data_dir=data_dir) if s.index == index)
    hist = OA.history_items("s", index, data_dir=data_dir)
    obs = opera_adapter.observation(step.row)
    return {(v, pv): D.variant_messages(obs, None, hist, variant=v, prompt_variant=pv)
            for v in ("full", "no_persona") for pv in PROMPT_VARIANTS}, step.truth


# ---- no candidate can see the answer


def test_no_candidate_depends_on_the_true_action_or_on_later_rows(tmp_path):
    """Same past rows and same page at step T; the true action at T and everything after it differ."""
    futures = {
        "scroll": [row("scroll", px=900, top=5000), row("scroll", px=40), row("purchase")],
        "purchase": [row("purchase"), row("back", page="Other", url="https://shop.example/other")],
        "click": [row("product_link"), row("input", text="lamp", page="Q"), row("scroll", px=-7000, top=0)] + [row("scroll")] * 9,
        "back": [row("back"), row("scroll", px=1), row("scroll", px=2)],
        "search": [row("input", text="a red lamp"), row("purchase")],
    }
    built = {k: messages(write(tmp_path, PAST + f, k)) for k, f in futures.items()}
    truths = {k: t for k, (_, t) in built.items()}
    assert truths == {"scroll": "scroll_to", "purchase": "click_purchase", "click": "click_other", "back": "back",
                      "search": "search"}, "the versions really do differ in the true action"
    ref = built["scroll"][0]
    assert set(ref) == {(v, pv) for v in ("full", "no_persona") for pv in PROMPT_VARIANTS}
    for k, (msgs, _) in built.items():
        for combo, m in msgs.items():
            assert json.dumps(m) == json.dumps(ref[combo]), f"{combo} differs when the true action is {k}"


def test_the_differential_test_would_notice_a_leak(tmp_path):
    """The same check does fire when a past row changes, so a pass above is not vacuous."""
    base, _ = messages(write(tmp_path, PAST + [row("scroll")], "a"))
    past2 = PAST[:-1] + [row("scroll", px=81)]
    other, _ = messages(write(tmp_path, past2 + [row("scroll")], "b"))
    for pv in PROMPT_VARIANTS:
        assert base[("full", pv)][2] != other[("full", pv)][2]
        assert base[("full", pv)][:2] == other[("full", pv)][:2]


def test_scroll_distance_reaches_the_prompt_from_past_rows_only(tmp_path):
    msgs, _ = messages(write(tmp_path, PAST + [row("scroll", px=4444), row("scroll", px=5555)]))
    tail = msgs[("full", "scroll_runs")][2]["content"]
    assert "1-3. scrolled 3 times in a row: 800px down, 200px up" in tail
    assert "5-6. scrolled 2 times in a row: 200px down" in tail
    for pv in PROMPT_VARIANTS:
        assert "4444" not in json.dumps(msgs[("full", pv)]) and "5555" not in json.dumps(msgs[("full", pv)])


def test_fill_scroll_px_signs_and_pairs_items(tmp_path):
    d = write(tmp_path, PAST + [row("scroll")])
    OA._session_history.cache_clear()
    hist = OA.history_items("s", T, data_dir=d)
    from ecosim.evaluation.opera_replay import _prompt_history
    items = D.fill_scroll_px(_prompt_history(hist), hist)
    assert [i.scroll_px for i in items] == [300, 500, -200, None, 120, 80]
    with pytest.raises(ValueError):
        D.fill_scroll_px(_prompt_history(hist)[:-1], hist)


def test_control_through_this_module_is_the_replay_prompt(tmp_path):
    """``variant_messages(..., prompt_variant="control")`` is what ``opera_replay.prepare_step`` sends today."""
    from ecosim.evaluation import opera_replay as R
    d = write(tmp_path, PAST + [row("scroll")])
    OA._session_history.cache_clear()
    step = next(s for s in OA.mapped_steps("s", data_dir=d) if s.index == T)
    hist = OA.history_items("s", T, data_dir=d)
    entry = {"key": f"s:{T}", "session_id": "s", "index": T, "user_id": "u", "true": step.truth, "tags": ["uniform"]}
    for v in ("full", "no_persona"):
        prepared = R.prepare_step(entry, step, hist, None, v)
        assert prepared.messages == D.variant_messages(prepared.obs if hasattr(prepared.obs, "text") else
                                                       opera_adapter.observation(step.row), None, hist, variant=v)


# ---- dry run


def test_dry_run_reports_aggregates_only(tmp_path):
    d = write(tmp_path, PAST + [row("scroll"), row("scroll"), row("purchase")])
    entries = [{"key": f"s:{i}", "session_id": "s", "index": i, "user_id": "u", "true": "scroll_to", "tags": ["uniform"]}
               for i in (2, T, T + 1)]
    r = D.dry_run(entries, data_dir=d, workers=0)
    assert r["steps"] == 3 and set(r["variants"]) == set(PROMPT_VARIANTS) and r["truncated_share"] == 0.0
    c, s, g = r["variants"]["control"], r["variants"]["scroll_runs"], r["variants"]["action_guide"]
    assert c["shared_with_control_same_step_share"] == pytest.approx(1.0, abs=0.01)
    assert c["tail_differs_from_control"] == 0 and s["tail_differs_from_control"] == 3
    assert s["history_lines_mean"] < c["history_lines_mean"] and g["system_tokens"] > c["system_tokens"]
    assert c["page_shared_with_previous_step"] == 1.0 and c["shared_with_previous_step_share"] > 0.5
    text = json.dumps(r) + D.render_dry_run(r)
    assert "Alpha" not in text and "shop.example" not in text and '"s:' not in text
    assert D.est_tokens("x" * 9) == 3 and D._common_prefix("abcdef", "abcxyz") == 3 and D._common_prefix("ab", "abc") == 2


# ---- the selection rule


def rows_for(truths, preds, invalid=()):
    out = []
    for i, (t, p) in enumerate(zip(truths, preds)):
        r = blank_row({"key": f"k{i}", "session_id": "s", "index": i, "user_id": f"u{i % 5}", "tags": ["uniform"], "true": t})
        r["pred"], r["invalid"] = (None, True) if i in invalid else (p, False)
        out.append(r)
    return out


TRUE = ["scroll_to"] * 160 + ["click_other"] * 24 + ["click_purchase"] * 76 + ["leave"] * 56 + ["back"] * 20 + ["search"] * 2


def predictor(recall: dict, shift: int = 0):
    """Right on the first ``recall[c]`` share of each class's steps (rotated by ``shift``), else scroll_to / leave."""
    seen, out = {}, []
    n = {c: TRUE.count(c) for c in CLASSES}
    for t in TRUE:
        i = seen[t] = seen.get(t, -1) + 1
        ok = ((i + shift) % n[t]) < round(recall.get(t, 0) * n[t])
        out.append(t if ok else ("leave" if t == "scroll_to" else "scroll_to"))
    return out


BASE = {"scroll_to": 0.8, "click_other": 0.25, "click_purchase": 0.25, "leave": 0.25, "back": 0.0, "search": 0.0}


def test_selection_metric_leaves_out_a_class_with_under_20_steps():
    rows = rows_for(TRUE, predictor(BASE))
    assert D.selection_classes(rows) == ["scroll_to", "click_other", "click_purchase", "leave", "back"]
    assert D.macro_recall(rows, D.selection_classes(rows)) == pytest.approx((0.8 + 0.25 * 3 + 0.0) / 5, abs=0.01)
    hit = rows_for(TRUE, [t if t == "search" else p for t, p in zip(TRUE, predictor(BASE))])
    assert D.paired(rows, hit)["diff"] == 0.0, "the two search steps cannot move the selection metric"
    assert D.paired(rows, hit, list(CLASSES))["diff"] == pytest.approx(1 / 6)


def test_paired_difference_standard_error_and_refusals():
    c = rows_for(TRUE, predictor(BASE))
    v = rows_for(TRUE, predictor({**BASE, "back": 0.5}))
    p = D.paired(c, v)
    assert p["diff"] == pytest.approx(0.1) and p["steps"] == len(TRUE)
    assert p["se"] == pytest.approx((0.25 / 20) ** 0.5 / 5)  # only `back` changed: var(d) = 0.5 * 0.5 over 20 steps
    assert D.paired(c, c)["se"] == 0.0 and D.paired(c, c)["diff"] == 0.0
    with pytest.raises(ValueError):
        D.paired(c, v[:-1])
    with pytest.raises(ValueError):
        D.paired(c, v + [v[0]])
    flipped = [dict(r) for r in v]
    flipped[0]["true"] = "leave"
    with pytest.raises(ValueError):
        D.paired(c, flipped)


def test_control_stays_when_no_candidate_clears_the_threshold():
    c = rows_for(TRUE, predictor(BASE))
    small = rows_for(TRUE, predictor({**BASE, "leave": 0.5}))  # +5 points: under the 8-point threshold
    s = D.select({"30b": {"control": c, "replay": small}})
    assert s["choice"] == "control" and not s["candidates"]["replay"]["eligible"]
    assert s["comparisons"][0]["diff"] == pytest.approx(0.05) and not s["comparisons"][0]["wins"]
    assert D.select({"30b": {"control": c}})["choice"] == "control"
    assert D.select({"30b": {"control": c, "replay": c}})["choice"] == "control", "a tie goes to the control"


def test_a_noisy_gain_must_also_clear_two_standard_errors():
    c = rows_for(TRUE, predictor({**BASE, "back": 0.25}))
    # +9 points net, but many steps flip both ways (rotated hits), so the paired SE is large
    v = rows_for(TRUE, predictor({**BASE, "back": 0.7}, shift=30))
    p = D.paired(c, v)
    assert p["diff"] == pytest.approx(0.09) and 2 * p["se"] > p["diff"] > D.THRESHOLD
    assert D.select({"30b": {"control": c, "replay": v}})["choice"] == "control"


def test_a_large_gain_is_chosen_and_ties_go_to_the_simpler_prompt():
    c = rows_for(TRUE, predictor(BASE))
    big = rows_for(TRUE, predictor({**BASE, "leave": 0.75, "back": 0.5}))       # +20 points
    close = rows_for(TRUE, predictor({**BASE, "leave": 0.75, "back": 0.4}))     # +18 points: within the tie band
    far = rows_for(TRUE, predictor({**BASE, "leave": 0.75}))                    # +10 points: eligible, not tied
    s = D.select({"30b": {"control": c, "replay": big}})
    assert s["choice"] == "replay" and "largest gain" in s["reason"]
    assert D.select({"30b": {"control": c, "replay": big, "scroll_runs": close}})["choice"] == "scroll_runs"
    assert D.select({"30b": {"control": c, "replay": big, "scroll_runs": far}})["choice"] == "replay"
    assert D.select({"30b": {"control": c, "static_page": big, "action_guide": big}})["choice"] == "action_guide"
    assert "Choice: `replay`" in D.render_select(s) and "k0" not in D.render_select(s)


def test_a_loss_on_the_other_model_or_more_invalid_output_blocks_a_candidate():
    c = rows_for(TRUE, predictor(BASE))
    big = rows_for(TRUE, predictor({**BASE, "leave": 0.75, "back": 0.5}))
    worse = rows_for(TRUE, predictor({**BASE, "leave": 0.0}))                   # -5 points on the second model
    s = D.select({"30b": {"control": c, "replay": big}, "8b": {"control": c, "replay": worse}})
    assert s["choice"] == "control" and "loses" in s["candidates"]["replay"]["blocked"][0]
    flat = D.select({"30b": {"control": c, "replay": big}, "8b": {"control": c, "replay": c}})
    assert flat["choice"] == "replay", "no gain on the second model is not a loss"
    bad = rows_for(TRUE, predictor({**BASE, "leave": 0.75, "back": 0.5}), invalid=range(0, 12))  # 12 invalid scrolls
    s = D.select({"30b": {"control": c, "replay": bad}})
    assert s["choice"] == "control" and "invalid" in s["candidates"]["replay"]["blocked"][0]
    smoke_c, smoke_v = rows_for(TRUE[:16], TRUE[:16]), rows_for(TRUE[:16], TRUE[:16], invalid=range(3))
    s = D.select({"30b": {"control": c, "replay": big}}, {"8b": {"control": smoke_c, "replay": smoke_v}})
    assert s["choice"] == "control" and "smoke" in s["candidates"]["replay"]["blocked"][0]
    assert D.select({"30b": {"control": c, "replay": big}}, {"8b": {"control": smoke_c, "replay": smoke_c}})["choice"] == "replay"


def test_select_refuses_runs_that_are_not_the_tuning_sample():
    c = rows_for(TRUE, predictor(BASE))
    with pytest.raises(ValueError):
        D.select({"30b": {"control": c, "replay": c}}, sample_keys={r["key"] for r in c} | {"other"})
    with pytest.raises(ValueError):
        D.select({"30b": {"control": c, "nope": c}})


def test_the_rule_constants_are_the_documented_ones():
    assert (D.THRESHOLD, D.SE_MULTIPLE, D.MAX_LOSS_OTHER_MODEL, D.MAX_INVALID_INCREASE, D.TIE_BAND, D.MIN_CLASS_STEPS,
            D.SMOKE_MAX_EXTRA_INVALID) == (0.08, 2.0, 0.04, 0.03, 0.04, 20, 2)
    assert D.SIMPLICITY == ("control", "scroll_runs", "action_guide", "static_page", "replay")
    assert set(D.SIMPLICITY) == set(PROMPT_VARIANTS)


def test_noise_from_the_baselines():
    from ecosim.evaluation import baselines as B
    entries = [{"key": f"k{i}", "session_id": f"s{i // 7}", "index": i, "user_id": f"u{i % 10}", "tags": ["uniform"],
                "true": t, "prev": TRUE[i - 1] if i % 7 else None} for i, t in enumerate(TRUE)]
    fit = B.fit([[e["true"] for e in entries[i:i + 7]] for i in range(0, len(entries), 7)])
    r = D.noise(entries, fit, n_boot=50)
    six, five = r["metrics"].values()
    assert len(six["classes"]) == 6 and len(five["classes"]) == 5 and "search" not in five["classes"]
    assert six["one_step_moves"]["search"] == pytest.approx(1 / 12) and five["one_step_moves"]["back"] == pytest.approx(0.01)
    assert five["by_discordance"][0.3] < six["by_discordance"][0.3]
    assert five["baselines"]["B1"] == pytest.approx(0.2) and set(five["pairs"]) == {"B2 - B1", "B0 - B1", "B0 - B2"}
    assert "k0" not in D.render_noise(r)
