"""5.4 replay harness and Test 1 scorer. Synthetic OPeRA-shaped data (invented content) and a scripted fake LLM: no
model call, no OPeRA data."""
import json
import re
import threading
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecosim.evaluation import baselines as B
from ecosim.evaluation import opera_replay as R
from ecosim.evaluation import stats as S
from ecosim.infrastructure.llm_client import LLMOutputError, LLMRequestError, Usage
from ecosim.infrastructure.spend import Meter
from ecosim.profile import opera_loader as L

HTML = ("<title>{t}</title><main><a href='/a' name='l.a'>Alpha</a><button name='b.cart'>Add to cart</button>"
        "<input type='text' name='nav.q' aria-label='Search'></main>")
COLS = ["session_id", "action_id", "timestamp", "action_type", "navigation_type", "simplified_html",
        "simplified_html_new_page", "url", "scroll_detail", "click_type", "semantic_id", "target", "input_text"]


def _tgt(tag="A", outer=""):
    return json.dumps({"tagName": tag, "id": "", "className": "", "innerText": "", "outerHTML": outer})


# session -> user, rows (action_type, click_type, navigation_type, semantic_id, input_text)
SESSIONS = {
    "s1": ("uA", [("scroll", None, None, None, None), ("click", "product_link", None, "l.a", None),
                  ("click", "purchase", None, "b.cart", None)]),
    "s2": ("uA", [("click", "product_link", None, "zzz.missing", None), ("navigation", None, "back", None, None)]),
    "s3": ("uB", [("input", None, None, "nav.q", "lamp"), ("scroll", None, None, None, None)]),
    "s4": ("uC", [("scroll", None, None, None, None), ("scroll", None, None, None, None)]),
}
# the true step types by (session, index), including the synthetic leave
TRUTH = {("s1", 0): "scroll_to", ("s1", 1): "click_other", ("s1", 2): "click_purchase",
         ("s2", 0): "click_other", ("s2", 1): "back", ("s2", 2): "leave",
         ("s3", 0): "search", ("s3", 1): "scroll_to", ("s3", 2): "leave",
         ("s4", 0): "scroll_to", ("s4", 1): "scroll_to", ("s4", 2): "leave"}


@pytest.fixture
def opera(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "OPeRA_full"
    cols = {c: [] for c in COLS}
    for sid, (uid, rows) in SESSIONS.items():
        for i, (at, ct, nt, sem, text) in enumerate(rows):
            for c, v in zip(COLS, [sid, f"{sid}-{i}", f"2025-01-01T00:00:{i:02d}Z", at, nt, HTML.format(t=f"{sid}-{i}"),
                                   None, "https://shop.example/p", json.dumps({"scroll_distance_y": 300}), ct, sem,
                                   _tgt("INPUT", "<input type='text' name='nav.q'>") if at == "input" else _tgt(), text]):
                cols[c].append(v)
    (raw / "action" / "train").mkdir(parents=True)
    pq.write_table(pa.table(cols), raw / "action" / "train" / "train-00000-of-00001.parquet")
    (raw / "session" / "train").mkdir(parents=True)
    pq.write_table(pa.table({"session_id": list(SESSIONS), "user_id": [v[0] for v in SESSIONS.values()],
                             "action_count": [len(v[1]) for v in SESSIONS.values()]}),
                   raw / "session" / "train" / "train.parquet")
    survey = json.dumps({"Personality": {"Big Five Scores": {"Extraversion": "High"}}})
    (raw / "user" / "train").mkdir(parents=True)
    pq.write_table(pa.table({"user_id": ["uA", "uB", "uC"], "survey": [survey, survey, ""], "raw_survey": ["", "", ""],
                             "interview_transcript": ["x"] * 3, "interview_transcript_processed": ["x"] * 3}),
                   raw / "user" / "train" / "train.parquet")
    monkeypatch.setenv("ECOSIM_OPERA_DIR", str(tmp_path))
    L._cached.cache_clear()
    from ecosim.profile import opera_actions as A
    A._session_history.cache_clear()
    return tmp_path


def _split():
    return L.split(expect_users=3, n_tuning=1)


# --------------------------------------------------------------------------------------------- the fake model

STATE = {"stage": "explore", "beliefs": [], "doubts": [], "intention": "look around"}
POLICY = {
    ("s1", 0): ("leave",), ("s1", 1): ("click", "Alpha"), ("s1", 2): ("click", "Add to cart"),
    ("s2", 0): ("click", "Alpha"), ("s2", 1): ("back",), ("s2", 2): ("raise",),
    ("s3", 0): ("search", "lamp"), ("s3", 1): ("bad_target",), ("s3", 2): ("leave",),
    ("s4", 0): ("leave",), ("s4", 1): ("leave",), ("s4", 2): ("leave",),
}


class FakeLLM:
    def __init__(self, policy=POLICY, fail_after=None, delay=0.0):
        self.delay = delay
        self.policy, self.calls, self.fail_after = policy, [], fail_after
        self.lock, self.in_flight, self.max_in_flight = threading.Lock(), 0, 0

    def complete(self, messages, schema, *, max_tokens, temperature=0.0, name="response", meter=None, allocation=None,
                 est_prompt_tokens=None, seed=None):
        assert temperature == 0.0 and max_tokens == 700
        page = messages[1]["content"]
        sid, row = re.search(r"PAGE: (s\d)-(\d)", page).groups()
        idx = int(row)
        hist = sum(1 for l in messages[2]["content"].splitlines() if re.match(r"\d+\. ", l))
        with self.lock:
            self.calls.append((sid, hist))
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            if self.fail_after is not None and len(self.calls) > self.fail_after:
                self.in_flight -= 1
                raise LLMRequestError("server down")
        res = None
        try:
            time.sleep(self.delay)
            if meter is not None:
                res = meter.reserve(allocation, meter.estimate_usd(len(page) // 3, max_tokens))
            kind = self.policy[(sid, hist)]
            if kind[0] == "raise":
                raise LLMOutputError("bad json")
            ids = {m.group(2): m.group(1) for m in re.finditer(r'\[(e-[0-9a-f]{8})\] \w+ "([^"]*)"', page)}
            if kind[0] == "click":
                action = {"type": "click", "target": ids[kind[1]]}
            elif kind[0] == "search":
                action = {"type": "search", "target": ids["Search"], "text": kind[1]}
            elif kind[0] == "bad_target":
                action = {"type": "click", "target": "e-ffffffff"}
            else:
                action = {"type": kind[0]}
            usage = Usage(prompt_tokens=len(page) // 4, completion_tokens=50, latency_s=0.01)
            if res is not None:
                meter.settle(res, usage)
            return {"state": STATE, "action": action}, usage
        except BaseException:
            if res is not None and not any(r["id"] == res and r["kind"] == "charge" for r in meter._rows()):
                meter.release(res)
            raise
        finally:
            with self.lock:
                self.in_flight -= 1


# --------------------------------------------------------------------------------------------- sample


def test_sample_is_deterministic_tagged_and_labelled(opera, monkeypatch):
    monkeypatch.setattr(R, "UNIFORM_PER_USER", 2)
    sp = _split()
    a = R.build_sample(sp)
    b = R.build_sample(sp)
    assert a == b and a["licence"] == L.LICENCE and a["label"] == R.LABEL
    users = {e["user_id"] for e in a["test"]} | {e["user_id"] for e in a["tuning"]}
    assert users <= set(sp["test"]) | set(sp["tuning"]) and not {e["user_id"] for e in a["test"]} & set(sp["tuning"])
    for name in ("test", "tuning"):
        for u in sp[name]:
            es = [e for e in a[name] if e["user_id"] == u]
            assert sum("uniform" in e["tags"] for e in es) <= 2
            for e in es:
                assert e["true"] == TRUTH[(e["session_id"], e["index"])]
                assert ("rare" in e["tags"]) == (e["true"] in ("leave", "click_purchase", "back"))  # every rare step is in
                assert e["tags"] == sorted(set(e["tags"])) and e["tags"]
    keys = [e["key"] for e in a["test"] + a["tuning"]]
    assert len(keys) == len(set(keys))
    f = json.loads((opera / "test1_sample.json").read_text())
    assert f["licence"] == L.LICENCE and R.load_sample()["hash"] == a["hash"]
    # a different seed changes the uniform draw
    assert R.build_sample(sp, seed=1, write=False)["hash"] != a["hash"] or len(a["test"]) < 3


def test_sample_prev_and_fit(opera, monkeypatch):
    monkeypatch.setattr(R, "UNIFORM_PER_USER", 100)  # take everything
    a = R.build_sample(_split())
    allc = {e["key"]: e for e in a["test"] + a["tuning"]}
    for (sid, i), t in TRUTH.items():
        if (key := f"{sid}:{i}") in allc:
            assert allc[key]["prev"] == (TRUTH[(sid, i - 1)] if i else None)
    assert B.BaselineFit.from_dict(a["baseline_fit"]).n_steps == sum(
        1 for (s, i) in TRUTH if SESSIONS[s][0] in _split()["tuning"])


def test_sample_hash_detects_tampering(opera, monkeypatch):
    monkeypatch.setattr(R, "UNIFORM_PER_USER", 100)
    R.build_sample(_split())
    p = opera / "test1_sample.json"
    d = json.loads(p.read_text())
    d["test"] = d["test"][:-1] if d["test"] else d["test"]
    d["tuning"] = d["tuning"][:-1]
    p.write_text(json.dumps(d))
    with pytest.raises(AssertionError):
        R.load_sample()


# --------------------------------------------------------------------------------------------- replay


def _entries(opera, monkeypatch):
    monkeypatch.setattr(R, "UNIFORM_PER_USER", 100)
    s = R.build_sample(_split(), write=False)
    return s["test"] + s["tuning"]


def test_replay_rows_valid_invalid_unmatchable(opera, monkeypatch):
    entries = {e["key"]: e for e in _entries(opera, monkeypatch)}
    llm = FakeLLM()
    row = lambda k: R.replay_step(entries[k], llm=llm, model="m", variant="full", prompt_commit="abc1234")
    r = row("s1:2")  # purchase, resolvable, right
    assert (r["true"], r["pred"], r["matchable"], r["matched"], r["invalid"]) == ("click_purchase", "click_purchase", True, True, False)
    assert r["pred_target"] and r["prompt_tokens"] > 0 and r["usd"] > 0 and r["prompt_commit"] == "abc1234"
    r = row("s1:1")
    assert (r["pred"], r["matched"]) == ("click_other", True)
    r = row("s1:0")  # wrong type; scroll steps have no target to match
    assert (r["true"], r["pred"], r["matchable"], r["matched"]) == ("scroll_to", "leave", None, None)
    r = row("s2:0")  # the recorded target is not in the page: unmatchable, never scored on exact match
    assert (r["matchable"], r["matched"], r["pred"], r["invalid"]) == (False, None, "click_other", False)
    r = row("s2:2")  # the client gave up on the output: invalid is wrong, not excluded
    assert (r["pred"], r["invalid"], r["error"]) == (None, True, "LLMOutputError")
    r = row("s3:1")  # clicks an element that is not on the page
    assert (r["pred"], r["invalid"]) == (None, True)
    r = row("s3:0")
    assert (r["pred"], r["matched"]) == ("search", True)
    assert json.dumps(r).find("Alpha") < 0 and "html" not in json.dumps(r).lower()  # no page content in a row


def test_replay_prompt_has_true_history_persona_and_no_state(opera, monkeypatch):
    entries = {e["key"]: e for e in _entries(opera, monkeypatch)}
    seen = []

    class Spy(FakeLLM):
        def complete(self, messages, schema, **kw):
            seen.append(messages)
            return super().complete(messages, schema, **kw)

    R.replay_step(entries["s1:2"], llm=Spy(), model="m", variant="full", prompt_commit="abc1234")
    R.replay_step(entries["s1:2"], llm=Spy(), model="m", variant="no_persona", prompt_commit="abc1234")
    full, nop = seen
    assert "Persona:" in full[2]["content"] and "Persona:" not in nop[2]["content"]
    assert 'scroll_to page "down 300px"' in full[2]["content"] and 'click link "Alpha"' in full[2]["content"]
    assert "Previous state: (none)" in full[2]["content"]
    R.replay_step(entries["s4:0"], llm=Spy(), model="m", variant="full", prompt_commit="abc1234")
    assert "Persona: not available." in seen[-1][2]["content"]  # empty survey


def test_history_lines_read_like_what_happened():
    from ecosim.cognition.prompts import render_history
    from ecosim.config.action_config import Action
    from ecosim.profile.opera_actions import HistoryItem
    items = [HistoryItem(0, Action("scroll_to"), "page", "", False, "scroll", {"direction": "down", "pixels": 300}),
             HistoryItem(1, Action("click"), "button", "", False, "click:product_option"),
             HistoryItem(2, Action("click"), "link", "", True, "click:review"),
             HistoryItem(3, Action("click"), "link", "Alpha", True, "click:product_link"),
             HistoryItem(4, Action("search", text=None), "textbox", "Search Amazon", True, "input"),
             HistoryItem(5, Action("search", text="lamp"), "textbox", "Search Amazon", True, "input"),
             HistoryItem(6, Action("back"), "", "", False, "navigation:back")]
    lines = [render_history([p]).splitlines()[1].split(". ", 1)[1] for p in R._prompt_history(items)]  # one line each
    assert lines == ['scroll_to page "down 300px"', "click unnamed product option",
                     "click unnamed review or rating control", 'click link "Alpha"',
                     'search textbox "Search Amazon"', 'search textbox "Search Amazon" = "lamp"', "back"]


def test_run_replay_refuses_without_commit_or_low_concurrency(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    for bad in (None, "", "not a hash", "xyz"):
        with pytest.raises(ValueError):
            R.run_replay(es, llm=FakeLLM(), model="m", variant="full", out_path=tmp_path / "o.jsonl", prompt_commit=bad,
                         concurrency=16)
    with pytest.raises(ValueError):
        R.run_replay(es, llm=FakeLLM(), model="m", variant="full", out_path=tmp_path / "o.jsonl",
                     prompt_commit="abc1234", concurrency=4)
    assert not (tmp_path / "o.jsonl").exists()


def test_run_replay_writes_resumes_without_duplicates(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    out = tmp_path / "res" / "m-full.jsonl"
    kw = dict(model="m", variant="full", out_path=out, prompt_commit="abc1234", concurrency=4, allow_low_concurrency=True)
    first = FakeLLM(fail_after=7)  # the server dies after 7 calls
    s = R.run_replay(es, llm=first, **kw)
    assert s["written"] == 7 and s["failed"] == len(es) - 7 and s["remaining"] == len(es) - 7
    rows = R.load_rows(out)
    assert len(rows) == 7
    second = FakeLLM()
    s2 = R.run_replay(es, llm=second, **kw)
    assert s2["done_before"] == 7 and s2["written"] == len(es) - 7 and s2["remaining"] == 0 and s2["stopped"] is None
    rows = R.load_rows(out)
    assert sorted(r["key"] for r in rows) == sorted(e["key"] for e in es)  # each once
    assert len(second.calls) == len(es) - 7
    s3 = R.run_replay(es, llm=FakeLLM(), **kw)
    assert s3["written"] == 0 and s3["remaining"] == 0
    log = [json.loads(l) for l in (tmp_path / "res" / "m-full.jsonl.log.jsonl").read_text().splitlines()]
    assert [l["event"] for l in log if l["event"] != "end"] == ["start", "resume", "resume"]
    assert log[0]["prompt_commit"] == "abc1234" and log[0]["licence"] == L.LICENCE


def test_run_replay_keeps_many_calls_in_flight(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)

    llm = FakeLLM(delay=0.15)
    R.run_replay(es, llm=llm, model="m", variant="full", out_path=tmp_path / "o.jsonl", prompt_commit="abc1234",
                 concurrency=16)
    assert llm.max_in_flight >= min(len(es), 6) >= 6  # all steps of the tiny sample overlap


def test_run_replay_stops_cleanly_on_budget(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    meter = Meter(tmp_path / "ledger.jsonl", allocations={"x": 0.0005})
    out = tmp_path / "o.jsonl"
    llm = FakeLLM()
    s = R.run_replay(es, llm=llm, model="m", variant="full", out_path=out, prompt_commit="abc1234", concurrency=2,
                     allow_low_concurrency=True, meter=meter, allocation="x")
    assert s["stopped"].startswith("budget") and 0 < s["written"] < len(es)
    assert s["remaining"] == len(es) - s["written"] == len(es) - len(R.load_rows(out))
    assert meter.totals()["x"]["spent"] + meter.totals()["x"]["reserved"] <= 0.0005 + 1e-9
    # raise the cap and resume: finishes, no duplicates
    meter2 = Meter(tmp_path / "ledger.jsonl", allocations={"x": 1.0})
    s2 = R.run_replay(es, llm=FakeLLM(), model="m", variant="full", out_path=out, prompt_commit="abc1234",
                      concurrency=2, allow_low_concurrency=True, meter=meter2, allocation="x")
    assert s2["remaining"] == 0 and len({r["key"] for r in R.load_rows(out)}) == len(es)


# --------------------------------------------------------------------------------------------- scoring

CL = list(B.CLASSES)


def _synthetic(n_users=12, copies=2):
    """Each user has `copies` steps of each class: 24 true steps per class over 12 users (>= 20: no merge)."""
    entries = []
    for u in range(n_users):
        for c in CL:
            for k in range(copies):
                tags = ["uniform"] if k == 0 else ["rare"] if c in R.RARE_TYPES else ["uniform"]
                entries.append({"key": f"s{u}:{len(entries)}", "session_id": f"s{u}", "index": len(entries),
                                "user_id": f"u{u}", "true": c, "prev": None, "tags": tags})
    return entries


def _meta(usd_per_step, steps=1000, in_flight=30.0):
    return {"gpu_usd_per_second": 0.001, "wall_seconds": usd_per_step * steps / 0.001, "steps": steps,
            "mean_in_flight": in_flight, "gpu_type": "H100"}


def _rows(entries, pred, usd=0.0, invalid=None):
    out = []
    for e in entries:
        r = B.blank_row(e)
        p = pred(e)
        r["pred"], r["usd"], r["latency_s"] = p, usd, 1.0
        if invalid and invalid(e):
            r["pred"], r["invalid"] = None, True
        out.append(r)
    return out


def test_user_counts_macro_equals_stats_macro_recall():
    es = _synthetic()
    rows = _rows(es, lambda e: e["true"] if hash(e["key"]) % 3 else "scroll_to")
    mapping, merged = S.merge_rare_labels([e["true"] for e in es], CL, 20)
    by = {}
    for r in rows:
        by.setdefault(r["user_id"], []).append(r)
    items = R._user_items(by, sorted(by), mapping, merged)
    want = S.macro_recall([r["true"] for r in rows], [r["pred"] for r in rows], CL, 20, mapping).value
    assert R._macro_from(items) == pytest.approx(want)


def test_score_perfect_vs_always_scroll_and_baseline():
    es = _synthetic()
    perfect = _rows(es, lambda e: e["true"], usd=0.001)
    scroll = _rows(es, lambda e: "scroll_to", usd=0.0005)
    b1 = _rows(es, lambda e: "scroll_to")
    b3 = _rows(es, lambda e: "scroll_to")
    sc = R.score_replay({"perfect": perfect, "scroll": scroll}, {"B1": b1, "B3": b3}, n_boot=200, n_perm=5000,
                        meta_by_model={"perfect": _meta(0.002), "scroll": _meta(0.001)})
    P = sc["predictors"]
    assert P["perfect"]["macro_recall"] == 1.0 and P["perfect"]["uniform_accuracy"] == 1.0
    assert P["scroll"]["macro_recall"] == pytest.approx(1 / 6) and P["scroll"]["macro_recall_check"] == pytest.approx(1 / 6)
    assert P["perfect"]["macro_recall_ci95"][0] <= 1.0
    # per-class recall table
    assert P["scroll"]["recall_by_class"]["scroll_to"] == {"recall": 1.0, "support": 24}
    assert P["scroll"]["recall_by_class"]["leave"]["recall"] == 0.0
    # leave: perfect P=R=1; always-scroll never predicts leave -> P=0, R=0
    assert P["perfect"]["leave"]["precision_uniform"] == 1.0 and P["perfect"]["leave"]["recall_all"] == 1.0
    assert P["scroll"]["leave"]["f1"] == 0.0
    # purchase recall counts uniform and rare steps; precision uniform only
    assert P["perfect"]["click_purchase"]["n_true_all"] == 24
    assert P["perfect"]["usd_per_step"] == pytest.approx(0.001) and P["perfect"]["gpu_usd_per_step"] == pytest.approx(0.002)
    assert P["perfect"]["invalid_rate"] == 0.0
    d = sc["decision"]
    assert d["usable"] == ["perfect"] and d["best"] == "perfect" and d["pick"] == "perfect"
    assert d["persona_check"] is None and "pending" in d["steps"][-1]
    assert all(t["holm_reject"] for t in d["usable_tests"] if t["model"] == "perfect")
    assert not any(t["holm_reject"] for t in d["usable_tests"] if t["model"] == "scroll")  # equal to B1: p = 1
    md = R.render_markdown(sc)
    assert R.LABEL in md and "95% nominal; about 91% coverage in simulation" in md and "11.9%" in md
    assert "Result: pick perfect" in md


def test_invalid_output_counts_as_wrong_and_is_reported():
    es = _synthetic()
    half = _rows(es, lambda e: e["true"], invalid=lambda e: e["session_id"] in {"s0", "s1", "s2"})
    b1 = _rows(es, lambda e: "scroll_to")
    sc = R.score_replay({"m": half}, {"B1": b1, "B3": b1}, n_boot=100, n_perm=2000)
    p = sc["predictors"]["m"]
    assert p["invalid_rate"] == pytest.approx(3 / 12) and p["macro_recall"] == pytest.approx(0.75)
    assert sc["n_steps"] == len(es)  # nothing excluded


def test_exact_match_on_matchable_subset_only():
    es = _synthetic()
    rows = _rows(es, lambda e: e["true"])
    for i, r in enumerate(rows):
        if r["true"] in R.TARGET_TYPES:
            r["matchable"] = i % 2 == 0
            r["matched"] = (i % 4 == 0) if r["matchable"] else None
    b = _rows(es, lambda e: "scroll_to")
    sc = R.score_replay({"m": rows}, {"B1": b, "B3": b}, n_boot=50, n_perm=500)
    e = sc["predictors"]["m"]["exact"]
    tg = [r for r in rows if r["true"] in R.TARGET_TYPES]
    mt = [r for r in tg if r["matchable"]]
    assert e["matchable_share"] == pytest.approx(len(mt) / len(tg)) and e["eligible"] == len(tg)
    assert e["exact_match"] == pytest.approx(sum(r["matched"] for r in mt) / len(mt)) and e["exact_match"] < 1
    assert sc["predictors"]["B1"]["exact"] == {"available": False}


def test_decision_rule_branches():
    es = _synthetic()
    perfect_hi = _rows(es, lambda e: e["true"], usd=0.002)
    perfect_lo = _rows(es, lambda e: e["true"], usd=0.001)  # ties on macro recall, cheaper
    weak = _rows(es, lambda e: e["true"] if e["true"] not in R.RARE_TYPES else "scroll_to", usd=0.0001)  # 4/6 right
    bad = _rows(es, lambda e: "scroll_to", usd=0.0001)
    b = _rows(es, lambda e: "scroll_to")
    kw = dict(n_boot=300, n_perm=5000)
    # best on a tie = the cheaper; the non-inferior-but-cheapest wins; a clearly worse cheap model is not eligible
    meta = {"hi": _meta(0.002), "lo": _meta(0.001), "weak": _meta(0.0001), "bad": _meta(0.0001)}
    kw["meta_by_model"] = meta
    sc = R.score_replay({"hi": perfect_hi, "lo": perfect_lo, "weak": weak}, {"B1": b, "B3": b, "B4": perfect_lo}, **kw)
    d = sc["decision"]
    assert d["usable"] == ["hi", "lo", "weak"] and d["best"] == "lo"
    assert d["noninferiority"]["hi"]["noninferior"] and not d["noninferiority"]["weak"]["noninferior"]
    assert d["eligible"] == ["hi", "lo"] and d["pick"] == "lo"
    assert d["persona_check"]["keep_persona"] is False and d["persona_check"]["p"] == 1.0  # identical to B4
    assert d["level"] == 0.975 and d["margin"] == 0.03
    # the persona helps: B4 is the always-scroll baseline
    sc = R.score_replay({"lo": perfect_lo}, {"B1": b, "B3": b, "B4": bad}, **kw)
    assert sc["decision"]["persona_check"]["keep_persona"] is True
    # no usable model: stop and report
    sc = R.score_replay({"bad": bad}, {"B1": b, "B3": b}, **kw)
    assert sc["decision"]["usable"] == [] and sc["decision"]["result"].startswith("stop and report")
    # one baseline beats the model: not usable
    good_b3 = _rows(es, lambda e: e["true"])
    sc = R.score_replay({"weak": weak}, {"B1": b, "B3": good_b3}, **kw)
    assert sc["decision"]["usable"] == []
    with pytest.raises(ValueError):
        R.score_replay({"weak": weak}, {"B1": b}, **kw)


def test_unaligned_steps_are_dropped_and_counted():
    es = _synthetic()
    a = _rows(es, lambda e: e["true"])
    b = _rows(es[:-3], lambda e: "scroll_to")
    sc = R.score_replay({"m": a}, {"B1": b, "B3": b}, n_boot=50, n_perm=200)
    assert sc["dropped_unaligned"] == 3 and sc["n_steps"] == len(es) - 3


# --------------------------------------------------------------------------------------------- real data

_REAL = None
try:
    _d = L.default_data_dir()
    _REAL = _d if (_d / "raw" / "OPeRA_full" / "action").exists() else None
except Exception:
    _REAL = None


@pytest.mark.slow  # about 85 s: reads every session of all 54 users
@pytest.mark.skipif(_REAL is None, reason="OPeRA data not present")
def test_real_sample_counts_match_a4(monkeypatch):
    monkeypatch.delenv("ECOSIM_OPERA_DIR", raising=False)
    L._cached.cache_clear()
    sp = L.split(_REAL)
    s = R.build_sample(sp, write=False)  # asserts pool 21,565 and rare 692 (A4 + back) for 44 test users
    c = s["counts"]["test"]
    assert c["users"] == 44 and c["pool"] == 21565 and c["rare"] == 692 and c["uniform"] <= 880
    assert c["by_type"]["back"] >= 131 and c["by_type"]["leave"] + c["by_type"]["click_purchase"] >= 561
    assert s["counts"]["tuning"]["users"] == 10


def test_merge_basis_can_follow_the_pool_counts():
    es = _synthetic()
    perfect = _rows(es, lambda e: e["true"])
    b = _rows(es, lambda e: "scroll_to")
    pool = {c: 1000 for c in CL} | {"back": 5}
    sc = R.score_replay({"m": perfect}, {"B1": b, "B3": b}, n_boot=50, n_perm=200, merge_counts=pool)
    assert sc["mapping"]["back"] == "other" and sc["merge_basis"] == "pool counts" and "other" in sc["merged_classes"]
    assert sc["predictors"]["m"]["macro_recall"] == 1.0  # a rare type predicted for a rare type is right
    assert R.score_replay({"m": perfect}, {"B1": b, "B3": b}, n_boot=50, n_perm=200)["mapping"]["back"] == "back"


def test_rule_4_uses_measured_gpu_cost_not_token_prices():
    es = _synthetic()
    cheap_tokens = _rows(es, lambda e: e["true"], usd=0.00001)   # cheap by token price, dear by GPU time
    dear_tokens = _rows(es, lambda e: e["true"], usd=0.01)
    b = _rows(es, lambda e: "scroll_to")
    sc = R.score_replay({"a": cheap_tokens, "b": dear_tokens}, {"B1": b, "B3": b}, n_boot=100, n_perm=2000,
                        meta_by_model={"a": _meta(0.005), "b": _meta(0.001)})
    d = sc["decision"]
    assert d["pick"] == "b" and d["usd_per_step"] == {"a": pytest.approx(0.005), "b": pytest.approx(0.001)}
    assert d["token_usd_per_step"]["a"] < d["token_usd_per_step"]["b"]
    assert sc["predictors"]["b"]["usd_per_step"] == pytest.approx(0.01)  # token price kept as a secondary column
    assert "GPU $/step" in R.render_markdown(sc)


@pytest.mark.parametrize("meta,why", [
    (None, "no run sidecar"),
    (_meta(0.001, in_flight=15.9), "below 16"),
    ({**_meta(0.001), "gpu_usd_per_second": None}, "lacks the GPU rate"),
])
def test_rule_4_refused_without_a_valid_sidecar(meta, why):
    es = _synthetic()
    m = _rows(es, lambda e: e["true"])
    b = _rows(es, lambda e: "scroll_to")
    sc = R.score_replay({"m": m}, {"B1": b, "B3": b, "B4": b}, n_boot=100, n_perm=2000,
                        meta_by_model={"m": meta} if meta else None)
    d = sc["decision"]
    assert d["usable"] == ["m"] and d["eligible"] == ["m"] and d["pick"] is None
    assert why in d["cost_problems"]["m"] and d["persona_check"] is None
    assert "rule 4 not applied" in d["result"] and "NOT applied" in " ".join(d["steps"])


def test_report_holds_no_user_or_session_ids():
    es = _synthetic()
    for e in es:
        e["user_id"] = f"USER-{e['user_id']}-secret"
        e["session_id"] = f"SESSION-{e['session_id']}-secret"
        e["key"] = f"{e['session_id']}:{e['index']}"
    m = _rows(es, lambda e: e["true"])
    b = _rows(es, lambda e: "scroll_to")
    sc = R.score_replay({"m": m}, {"B1": b, "B3": b}, n_boot=50, n_perm=500, meta_by_model={"m": _meta(0.001)})
    text = R.render_markdown(sc) + json.dumps(sc, default=str)
    assert "secret" not in text and "USER-" not in text and "SESSION-" not in text
    assert R.LICENCE in text


def test_meta_sidecar_written_accumulated_and_pins_the_prompt(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    out = tmp_path / "res" / "m-full.jsonl"
    kw = dict(model="m", variant="full", out_path=out, prompt_commit="abc1234", concurrency=16, sample_hash="h1",
              gpu_type="H100", gpu_usd_per_second=0.001)
    R.run_replay(es[:5], llm=FakeLLM(delay=0.1), **kw)
    meta = json.loads((tmp_path / "res" / "m-full.meta.json").read_text())
    assert meta["model"] == "m" and meta["variant"] == "full" and meta["prompt_commit"] == "abc1234"
    assert meta["sample_hash"] == "h1" and meta["gpu_type"] == "H100" and meta["gpu_usd_per_second"] == 0.001
    assert meta["steps"] == 5 and meta["wall_seconds"] > 0 and 0 < meta["mean_in_flight"] <= 16
    assert meta["licence"] == L.LICENCE and len(meta["runs"]) == 1
    R.run_replay(es, llm=FakeLLM(), **kw)  # resume: steps and wall time accumulate
    meta2 = json.loads((tmp_path / "res" / "m-full.meta.json").read_text())
    assert meta2["steps"] == len(es) and len(meta2["runs"]) == 2 and meta2["wall_seconds"] > meta["wall_seconds"]
    with pytest.raises(ValueError):  # another prompt commit may not resume this run
        R.run_replay(es, llm=FakeLLM(), **{**kw, "prompt_commit": "def5678"})
    with pytest.raises(ValueError):
        R.run_replay(es, llm=FakeLLM(), **{**kw, "sample_hash": "other"})


def test_back_is_in_the_rare_set(opera, monkeypatch):
    assert "back" in R.RARE_TYPES
    monkeypatch.setattr(R, "UNIFORM_PER_USER", 0)
    a = R.build_sample(_split(), write=False)
    got = {e["true"] for e in a["test"] + a["tuning"]}
    assert got == {"leave", "click_purchase", "back"} and all(e["tags"] == ["rare"] for e in a["test"] + a["tuning"])


def _typed_action(schema, kind, page):
    """An action of ``kind`` built from the real schema's own branch (so only a legal action can be produced)."""
    branches = schema["properties"]["action"]["oneOf"]
    ids = {m.group(2): m.group(1) for m in re.finditer(r'\[(e-[0-9a-f]{8})\] \w+ "([^"]*)"', page)}
    t, name = kind if isinstance(kind, tuple) else (kind, None)
    br = next(b for b in branches if b["properties"]["type"]["const"] == t)  # StopIteration = not legal
    a = {"type": t}
    if "target" in br["properties"]:
        tg = br["properties"]["target"]
        a["target"] = ids[name] if name else (tg.get("const") or tg["enum"][0])
    if "text" in br["properties"]:
        a["text"] = "lamp"
    return a


class Scripted(FakeLLM):
    def __init__(self, kind):
        super().__init__()
        self.kind, self.schemas = kind, []

    def complete(self, messages, schema, **kw):
        self.schemas.append(schema)
        action = _typed_action(schema, self.kind, messages[1]["content"])
        usage = Usage(prompt_tokens=10, completion_tokens=5, latency_s=0.01)
        return {"state": STATE, "action": action}, usage


@pytest.mark.parametrize("kind,metric", [
    ("scroll_to", "scroll_to"), ("back", "back"), ("search", "search"), ("leave", "leave"),
    (("click", "Add to cart"), "click_purchase"), (("click", "Alpha"), "click_other"),
])
def test_prediction_side_end_to_end_each_of_the_six_types(opera, monkeypatch, kind, metric):
    """Through the real static-mode ``step_schema``: every one of the six metric types can be produced and is typed
    right in the result row (the lead's spec error: scroll_to was not legal in static mode)."""
    entries = {e["key"]: e for e in _entries(opera, monkeypatch)}
    llm = Scripted(kind)
    r = R.replay_step(entries["s1:2"], llm=llm, model="m", variant="full", prompt_commit="abc1234")
    assert r["pred"] == metric and r["invalid"] is False


def test_back_is_legal_from_the_second_row_of_a_session_only(opera, monkeypatch):
    entries = {e["key"]: e for e in _entries(opera, monkeypatch)}
    llm = Scripted("leave")
    R.replay_step(entries["s1:0"], llm=llm, model="m", variant="full", prompt_commit="abc1234")
    R.replay_step(entries["s1:1"], llm=llm, model="m", variant="full", prompt_commit="abc1234")
    legal = lambda sc: {b["properties"]["type"]["const"] for b in sc["properties"]["action"]["oneOf"]}
    assert "back" not in legal(llm.schemas[0]) and "back" in legal(llm.schemas[1])
