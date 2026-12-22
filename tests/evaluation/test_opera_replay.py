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
                 est_prompt_tokens=None, seed=None, content_retry=True):
        assert temperature == 0.0 and max_tokens == 700
        assert content_retry is False  # one greedy prediction per step: an invalid reply is final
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
            if res is not None and not any(r.get("id") == res and r["kind"] == "charge" for r in meter._rows()):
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
    kw = dict(model="m", variant="full", out_path=out, prompt_commit="abc1234", concurrency=4, allow_low_concurrency=True,
              prep_workers=0)
    first = FakeLLM(fail_after=7)  # the server dies after 7 calls
    s = R.run_replay(es, llm=first, **kw)
    assert s["written"] == 7 and s["transport_failed"] == len(es) - 7 and s["remaining"] == len(es) - 7
    rows = R.load_rows(out)
    assert len(rows) == len(es)  # a failed call is a row (wrong), not an undone step
    dead = [r for r in rows if r["transport_failed"]]
    assert len(dead) == len(es) - 7 and all(r["pred"] is None and r["error"] == "LLMRequestError" and not r["invalid"]
                                            and r["matched"] in (None, False) for r in dead)
    second = FakeLLM()
    s2 = R.run_replay(es, llm=second, **kw)
    assert s2["done_before"] == 7 and s2["retry_transport"] == len(es) - 7 and s2["never_attempted"] == 0
    assert s2["written"] == len(es) - 7 and s2["remaining"] == 0 and s2["stopped"] is None
    rows = R.load_rows(out)
    assert sorted(r["key"] for r in rows) == sorted(e["key"] for e in es)  # each once: the failed rows were replaced
    assert not any(r["transport_failed"] for r in rows)
    assert len(second.calls) == len(es) - 7
    s3 = R.run_replay(es, llm=FakeLLM(), **kw)
    assert s3["written"] == 0 and s3["remaining"] == 0
    log = [json.loads(l) for l in (tmp_path / "res" / "m-full.jsonl.log.jsonl").read_text().splitlines()]
    assert [l["event"] for l in log if l["event"] != "end"] == ["start", "resume", "resume"]
    assert log[0]["prompt_commit"] == "abc1234" and log[0]["licence"] == L.LICENCE
    resume = next(l for l in log if l["event"] == "resume")
    assert resume["retry_transport"] == len(es) - 7 and resume["never_attempted"] == 0


def test_run_replay_keeps_many_calls_in_flight(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)

    llm = FakeLLM(delay=0.15)
    R.run_replay(es, llm=llm, model="m", variant="full", out_path=tmp_path / "o.jsonl", prompt_commit="abc1234",
                 concurrency=16, prep_workers=0)
    assert llm.max_in_flight >= min(len(es), 6) >= 6  # all steps of the tiny sample overlap


def test_run_replay_stops_cleanly_on_budget(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    meter = Meter(tmp_path / "ledger.jsonl", allocations={"x": 0.0005})
    out = tmp_path / "o.jsonl"
    llm = FakeLLM()
    s = R.run_replay(es, llm=llm, model="m", variant="full", out_path=out, prompt_commit="abc1234", concurrency=2,
                     allow_low_concurrency=True, meter=meter, allocation="x", prep_workers=0)
    assert s["stopped"].startswith("budget") and 0 < s["written"] < len(es)
    assert s["remaining"] == len(es) - s["written"] == len(es) - len(R.load_rows(out))
    assert meter.totals()["x"]["spent"] + meter.totals()["x"]["reserved"] <= 0.0005 + 1e-9
    # raise the cap and resume: finishes, no duplicates
    meter2 = Meter(tmp_path / "ledger.jsonl", allocations={"x": 1.0})
    s2 = R.run_replay(es, llm=FakeLLM(), model="m", variant="full", out_path=out, prompt_commit="abc1234",
                      concurrency=2, allow_low_concurrency=True, meter=meter2, allocation="x", prep_workers=0)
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
    secs = usd_per_step * steps / 0.001
    return {"gpu_usd_per_second": 0.001, "wall_seconds": secs, "inference_seconds": secs, "prep_seconds": 0.0,
            "steps": steps, "mean_in_flight": in_flight, "gpu_type": "H100"}


def _b4(model, **over):
    """The provenance of a B4 run that is the picked model's own no-persona run (matches _meta's sidecars)."""
    return {"model": model, "meta": {"model": model, "variant": "no_persona", **over}}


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
    assert P["scroll"]["leave"]["precision_uniform"] is None and P["scroll"]["leave"]["f1"] is None  # never predicted: n/a
    assert P["scroll"]["leave"]["recall_all"] == 0.0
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
    sc = R.score_replay({"hi": perfect_hi, "lo": perfect_lo, "weak": weak}, {"B1": b, "B3": b, "B4": perfect_lo},
                        b4=_b4("lo"), **kw)
    d = sc["decision"]
    assert d["usable"] == ["hi", "lo", "weak"] and d["best"] == "lo"
    assert d["noninferiority"]["hi"]["noninferior"] and not d["noninferiority"]["weak"]["noninferior"]
    assert d["eligible"] == ["hi", "lo"] and d["pick"] == "lo"
    assert d["persona_check"]["keep_persona"] is False and d["persona_check"]["p"] == 1.0  # identical to B4
    assert d["level"] == 0.975 and d["margin"] == 0.03
    # the persona helps: B4 is the always-scroll baseline
    sc = R.score_replay({"lo": perfect_lo}, {"B1": b, "B3": b, "B4": bad}, b4=_b4("lo"), **kw)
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


def test_merge_follows_the_scored_sample_as_a5_says():
    es = _synthetic()
    perfect = _rows(es, lambda e: e["true"])
    b = _rows(es, lambda e: "scroll_to")
    sc = R.score_replay({"m": perfect}, {"B1": b, "B3": b}, n_boot=50, n_perm=200)
    assert sc["mapping"]["back"] == "back" and sc["merge_basis"] == "scored steps"
    thin = [e for e in es if e["true"] != "back" or e["user_id"] in {"u0", "u1"}]  # 4 back steps scored: under 20
    p2, b2 = _rows(thin, lambda e: e["true"]), _rows(thin, lambda e: "scroll_to")
    sc = R.score_replay({"m": p2}, {"B1": b2, "B3": b2}, n_boot=50, n_perm=200)
    assert sc["mapping"]["back"] == "other" and "other" in sc["merged_classes"]
    assert sc["predictors"]["m"]["macro_recall"] == 1.0  # a rare type predicted for a rare type is right
    import inspect
    assert "merge_counts" not in inspect.signature(R.score_replay).parameters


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
              gpu_type="H100", gpu_usd_per_second=0.001, prep_workers=0)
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


# --------------------------------------------------------------------------------------------- review fixes (5.4)


def _run_kw(tmp_path, **over):
    return {**dict(model="m", variant="full", out_path=tmp_path / "res" / "m-full.jsonl", prompt_commit="abc1234",
                   concurrency=4, allow_low_concurrency=True, prep_workers=0, sample_hash="H"), **over}


def test_prompts_are_built_before_the_timed_window_and_before_the_budget_clock_starts(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    stamps = {"prep_end": 0.0, "first_call": None}
    real = R.prepare_session

    def slow(*a, **k):
        time.sleep(0.2)
        out = real(*a, **k)
        stamps["prep_end"] = time.monotonic()
        return out

    monkeypatch.setattr(R, "prepare_session", slow)

    class Stamp(FakeLLM):
        def complete(self, *a, **k):
            if stamps["first_call"] is None:
                stamps["first_call"] = time.monotonic()
            return super().complete(*a, **k)

    meter = Meter(tmp_path / "ledger.jsonl", allocations={"x": 5.0})
    R.run_replay(es, llm=Stamp(), meter=meter, allocation="x", gpu_usd_per_second=0.01, **_run_kw(tmp_path))
    assert stamps["first_call"] >= stamps["prep_end"]  # no model call before every prompt is built
    meta = json.loads((tmp_path / "res" / "m-full.meta.json").read_text())
    assert meta["prep_seconds"] >= 0.2 * len({e["session_id"] for e in es}) * 0.9
    assert meta["inference_seconds"] < meta["prep_seconds"]
    # the budget's GPU clock starts after the prompts are built (a server scaled to zero bills nothing until the
    # first request): it charges the inference window, not the prep time
    assert meta["wall_seconds"] == pytest.approx(meta["inference_seconds"])
    spent = meter.totals()["x"]["spent"]
    assert 0.01 * meta["inference_seconds"] * 0.9 <= spent < 0.01 * meta["prep_seconds"]
    # rule 4 prices the inference window only; the all-in figure (server up) is shown beside it
    gc = R.gpu_cost({**meta, "mean_in_flight": 30.0})
    assert gc["usd_per_step"] == pytest.approx(0.01 * meta["inference_seconds"] / meta["steps"])
    assert gc["all_in_usd_per_step"] == pytest.approx(0.01 * meta["wall_seconds"] / meta["steps"])
    assert gc["all_in_usd_per_step"] >= gc["usd_per_step"]
    assert R.gpu_cost({k: v for k, v in meta.items() if k != "inference_seconds"} | {"mean_in_flight": 30.0})["problem"]


def test_prompts_built_in_worker_processes_equal_those_built_in_process(opera, monkeypatch):
    es = _entries(opera, monkeypatch)
    by: dict = {}
    for e in es:
        by.setdefault(e["session_id"], []).append(e)
    surveys = R._survey_map()
    a, fa, _ = R.prepare_all(by, surveys, "full", None, 0)
    b, fb, info = R.prepare_all(by, surveys, "full", None, 2)
    assert not fa and not fb and a == b and info["prep_workers"] == 2 and info["peak_rss_mb_worker"] > 0
    assert list(a) == [R.PROMPT_VARIANT] and list(a[R.PROMPT_VARIANT]) == [e["key"] for e in es]  # sample order
    with pytest.raises(ValueError):
        R.run_replay(es, llm=FakeLLM(), prep_workers=5, **{k: v for k, v in _run_kw(Path("/nonexistent")).items()
                                                           if k != "prep_workers"})


def test_a_prepare_failure_leaves_steps_never_attempted_and_the_resume_counts_them(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    real = R.prepare_session

    def broken(sid, *a, **k):
        if sid == "s1":
            raise RuntimeError("boom")
        return real(sid, *a, **k)

    monkeypatch.setattr(R, "prepare_session", broken)
    s = R.run_replay(es, llm=FakeLLM(), **_run_kw(tmp_path))
    n1 = sum(e["session_id"] == "s1" for e in es)
    assert s["failed"] == n1 and s["written"] == len(es) - n1 and s["remaining"] == n1
    monkeypatch.setattr(R, "prepare_session", real)
    s2 = R.run_replay(es, llm=FakeLLM(), **_run_kw(tmp_path))
    assert s2["never_attempted"] == n1 and s2["retry_transport"] == 0 and s2["remaining"] == 0


def test_a_torn_last_line_is_dropped_on_resume_and_never_swallows_the_next_row(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    kw = _run_kw(tmp_path)
    R.run_replay(es[:4], llm=FakeLLM(), **kw)
    out = kw["out_path"]
    out.write_text(out.read_text() + '{"key":"torn')
    s = R.run_replay(es, llm=FakeLLM(), **kw)
    assert s["never_attempted"] == len(es) - 4 and s["remaining"] == 0
    rows, bad = R._read_rows(out)
    assert bad == 0 and sorted(r["key"] for r in rows) == sorted(e["key"] for e in es)


def test_resume_refuses_a_file_with_a_step_twice(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    kw = _run_kw(tmp_path)
    R.run_replay(es[:3], llm=FakeLLM(), **kw)
    out = kw["out_path"]
    out.write_text(out.read_text() + out.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="twice"):
        R.run_replay(es, llm=FakeLLM(), **kw)


class Flaky(FakeLLM):
    """Answers like FakeLLM but reports a transport retry and the served model, and can fail in transport."""

    def __init__(self, deadline_for=(), **kw):
        super().__init__(**kw)
        self.deadline_for = set(deadline_for)

    def complete(self, messages, schema, **kw):
        from ecosim.infrastructure.llm_client import LLMDeadlineError
        sid = re.search(r"PAGE: (s\d)-(\d)", messages[1]["content"]).group(1)
        if sid in self.deadline_for:
            e = LLMDeadlineError("deadline")
            e.transport_retries = 2
            raise e
        out, u = super().complete(messages, schema, **kw)
        return out, Usage(u.prompt_tokens, 0, u.completion_tokens, u.latency_s, attempts=1, transport_retries=1,
                          served_model="served-x")


def test_rows_record_attempts_transport_retries_and_failures_count_as_wrong(opera, monkeypatch):
    entries = {e["key"]: e for e in _entries(opera, monkeypatch)}
    row = lambda k, llm: R.replay_step(entries[k], llm=llm, model="m", variant="full", prompt_commit="abc1234")
    r = row("s1:2", Flaky())
    assert (r["attempts"], r["transport_retried"], r["served_model"], r["transport_failed"]) == (1, True, "served-x", False)
    r = row("s1:2", Flaky(deadline_for={"s1"}))  # still failing in transport after the client's retries
    assert r["transport_failed"] and r["error"] == "LLMDeadlineError" and r["transport_retried"]
    assert r["pred"] is None and r["invalid"] is False and r["matchable"] is True and r["matched"] is False
    r = row("s2:2", Flaky())  # an invalid reply is final: scored wrong, with its billed tokens and one attempt
    assert r["invalid"] and r["pred"] is None and r["attempts"] == 0 and r["error"] == "LLMOutputError"

    class Bad(FakeLLM):
        def complete(self, messages, schema, **kw):
            e = LLMOutputError("bad json")
            e.usage = Usage(prompt_tokens=123, completion_tokens=7, latency_s=0.5, attempts=1)
            raise e

    r = row("s1:2", Bad())
    assert r["invalid"] and r["attempts"] == 1 and r["prompt_tokens"] == 123 and r["usd"] > 0 and not r["transport_failed"]


def test_sidecar_records_what_makes_the_run_auditable(opera, monkeypatch, tmp_path):
    from ecosim.infrastructure.llm_client import Config
    es = _entries(opera, monkeypatch)

    class Cfg(Flaky):
        config = Config("http://x/v1", "Qwen/Qwen3-8B", "sk-SECRET", {"chat_template_kwargs": {"enable_thinking": False}})

    kw = _run_kw(tmp_path, gpu_type="H100", gpu_usd_per_second=0.001)
    R.run_replay(es, llm=Cfg(), **kw)
    text = (tmp_path / "res" / "m-full.meta.json").read_text()
    meta = json.loads(text)
    assert "sk-SECRET" not in text and "api_key" not in text
    assert meta["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert meta["configured_model"] == "Qwen/Qwen3-8B" and meta["served_models"] == ["served-x"]
    assert meta["decoding"]["temperature"] == 0.0 and meta["decoding"]["content_retry"] is False
    assert meta["gpu_usd_per_second"] == 0.001 and meta["gpu_usd_per_hour"] == pytest.approx(3.6) and meta["dev"] is False
    assert meta["stopped"] is None and meta["inference_seconds"] > 0 and meta["prep_seconds"] >= 0
    with pytest.raises(ValueError):  # nor another GPU rate: rule 4 multiplies the whole run's seconds by one rate
        R.run_replay(es, llm=Cfg(), **{**kw, "gpu_usd_per_second": 0.002})
    with pytest.raises(ValueError):  # another extra_body (thinking on) may not resume this run
        class Other(Cfg):
            config = Config("http://x/v1", "Qwen/Qwen3-8B", None, None)
        R.run_replay(es, llm=Other(), **kw)


def _git(repo, *a):
    import os as _os, subprocess
    env = {**_os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@x"}
    return subprocess.run(["git", *a], cwd=repo, env=env, capture_output=True, text=True, check=True).stdout.strip()


def test_prompt_commit_must_be_head_with_clean_prompt_files_unless_dev(opera, monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    (repo / "ecosim" / "cognition").mkdir(parents=True)
    prompts = repo / "ecosim" / "cognition" / "prompts.py"
    prompts.write_text("A = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "one")
    head = _git(repo, "rev-parse", "HEAD")
    assert R.verify_frozen_prompt(head[:10], repo) == head
    with pytest.raises(ValueError, match="not HEAD"):
        R.verify_frozen_prompt("deadbee", repo)
    prompts.write_text("A = 2\n")  # an uncommitted prompt edit
    with pytest.raises(ValueError, match="prompts.py"):
        R.verify_frozen_prompt(head[:10], repo)
    es = _entries(opera, monkeypatch)
    with pytest.raises(ValueError):
        R.run_replay(es, llm=FakeLLM(), repo_root=repo, **_run_kw(tmp_path, prompt_commit=head[:10]))
    assert not (tmp_path / "res" / "m-full.jsonl").exists()
    # a dev run goes ahead, is labelled so, and cannot be scored as Test 1
    kw = _run_kw(tmp_path, prompt_commit=head[:10], dev=True, repo_root=repo)
    R.run_replay(es, llm=FakeLLM(), **kw)
    meta = json.loads((tmp_path / "res" / "m-full.meta.json").read_text())
    assert meta["dev"] is True
    rows = R.load_rows(kw["out_path"])
    run = {"m": {"rows": rows, "meta": meta, "variant": "full"}}
    with pytest.raises(R.IncompleteRun, match="dev run"):
        R.check_runs(es, run, sample_hash="H")
    R.check_runs(es, run, sample_hash="H", allow_dev=True)
    with pytest.raises(ValueError):  # a dev sidecar cannot be resumed as a real run
        R.run_replay(es, llm=FakeLLM(), **{**kw, "dev": False, "repo_root": None})


def test_with_a_freeze_record_the_freeze_tool_must_pass_and_the_commit_is_the_frozen_one(tmp_path):
    repo = tmp_path / "repo"
    (repo / "ecosim" / "cognition").mkdir(parents=True)
    (repo / "tools").mkdir()
    (repo / "docs").mkdir()
    prompts = repo / "ecosim" / "cognition" / "prompts.py"
    prompts.write_text("A = 1\n")
    # a stand-in for tools/freeze_prompt.py with the same interface: `--root R verify`, exit 0 or 1
    (repo / "tools" / "freeze_prompt.py").write_text(
        "import sys, pathlib\nroot = pathlib.Path(sys.argv[sys.argv.index('--root') + 1])\n"
        "assert sys.argv[-1] == 'verify'\n"
        "ok = (root / 'ecosim/cognition/prompts.py').read_text() == 'A = 1\\n'\n"
        "print('OK' if ok else 'DRIFT: file ecosim/cognition/prompts.py: changed', file=sys.stderr)\n"
        "sys.exit(0 if ok else 1)\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "the frozen prompt")
    frozen = _git(repo, "rev-parse", "HEAD")
    (repo / "docs" / "frozen_prompt.json").write_text(json.dumps({"commit": frozen}))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "record the freeze")  # HEAD is now past the frozen commit, as in the real workflow
    head = _git(repo, "rev-parse", "HEAD")
    assert head != frozen and R.verify_frozen_prompt(frozen[:10], repo) == frozen
    with pytest.raises(ValueError, match="not the frozen commit"):
        R.verify_frozen_prompt(head[:10], repo)
    prompts.write_text("A = 2\n")
    _git(repo, "commit", "-qam", "a prompt change after the freeze")  # committed, so the tree is clean: only the tool sees it
    with pytest.raises(ValueError, match="verify failed.*DRIFT"):
        R.verify_frozen_prompt(frozen[:10], repo)
    prompts.write_text("A = 1\n")
    _git(repo, "commit", "-qam", "undo")
    assert R.verify_frozen_prompt(frozen[:10], repo) == frozen
    (repo / "docs" / "frozen_prompt.json").write_text(json.dumps({"commit": "0" * 40}))
    _git(repo, "commit", "-qam", "a record naming a commit that is not in this history")
    with pytest.raises(ValueError):
        R.verify_frozen_prompt("0" * 10, repo)


def test_the_real_freeze_tool_has_the_interface_the_replay_calls():
    root = Path(__file__).resolve().parents[2]
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(root / R.FREEZE_TOOL), "--root", str(root), "verify", "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and R.FREEZE_RECORD == "docs/frozen_prompt.json"
    # the symbols the tool hashes inside this module exist under those names
    for name in ("prepare_step", "_prompt_history", "call_step", "MAX_TOKENS", "DECODE_SEED"):
        assert hasattr(R, name)


def test_sample_hash_covers_the_baseline_fit_the_seed_and_the_split(opera, monkeypatch):
    monkeypatch.setattr(R, "UNIFORM_PER_USER", 100)
    s = R.build_sample(_split(), write=False)
    assert s["hash"] == R.compute_sample_hash(s)
    tuning_sessions = sorted(sid for sid, (uid, _) in SESSIONS.items() if uid in _split()["tuning"])
    assert s["fit_users"] == sorted(_split()["tuning"])
    assert s["fit_sessions"] == tuning_sessions and s["split_hash"] == _split()["hash"] and s["seed"] == R.SAMPLE_SEED
    fit = {**s["baseline_fit"], "n_steps": s["baseline_fit"]["n_steps"] + 1}
    for k, v in (("seed", 1), ("split_hash", "other"), ("fit_sessions", []), ("fit_users", ["someone else"]),
                 ("baseline_fit", fit)):
        assert R.compute_sample_hash({**s, k: v}) != s["hash"], k
    # a sample file from before this hash is refused with the way out
    d = json.loads((opera / "test1_sample.json").read_text()) if (opera / "test1_sample.json").exists() else dict(s)
    d.pop("fit_sessions")
    (opera / "test1_sample.json").write_text(json.dumps(d))
    with pytest.raises(AssertionError, match="rebuild"):
        R.load_sample()


def test_limit_sample_is_a_deterministic_dev_subset():
    es = _synthetic()
    a, b = R.limit_sample(es, 10), R.limit_sample(es, 10)
    assert a == b and len(a) == 10 and R.limit_sample(es, None) == es and len(R.limit_sample(es, 10_000)) == len(es)


def test_a_click_on_the_search_box_is_typed_search_like_the_truth(opera, monkeypatch):
    entries = {e["key"]: e for e in _entries(opera, monkeypatch)}
    r = R.replay_step(entries["s3:0"], llm=Scripted(("click", "Search")), model="m", variant="full", prompt_commit="abc1234")
    assert (r["true"], r["pred"], r["matched"]) == ("search", "search", True)  # was click_other: wrong for a right action
    r = R.replay_step(entries["s1:1"], llm=Scripted(("click", "Alpha")), model="m", variant="full", prompt_commit="abc1234")
    assert r["pred"] == "click_other"


# ---- refusing to score what is not a complete run


def _good_run(es, h="H", commit="abc1234"):
    rows = _rows(es, lambda e: e["true"])
    for r in rows:
        r["prompt_commit"], r["variant"] = commit, "full"
    return {"rows": rows, "variant": "full", "meta": {**_meta(0.001), "prompt_commit": commit, "sample_hash": h,
                                                      "stopped": None, "model": "m", "variant": "full"}}


def test_a_complete_run_passes_the_check():
    es = _synthetic()
    R.check_runs(es, {"m": _good_run(es)}, sample_hash="H")


@pytest.mark.parametrize("breakit,msg", [
    (lambda r: r["rows"].__delitem__(slice(0, 3)), r"m: 141 rows for 144 sample steps \(3 missing, 0 not in the sample, 0 dup"),
    (lambda r: r["rows"].append({**r["rows"][0], "key": "not:in-sample"}), "1 not in the sample"),
    (lambda r: r["rows"].append(dict(r["rows"][0])), "1 duplicated"),
    (lambda r: r["meta"].update(stopped="budget: x"), "was stopped"),
    (lambda r: r["rows"][5].update(prompt_commit="def5678"), "2 prompt commit values"),
    (lambda r: r["meta"].update(prompt_commit="def5678"), "prompt commit"),
    (lambda r: r["meta"].update(sample_hash="other"), "sample hash differs"),
    (lambda r: r["meta"].update(dev=True), "dev run"),
    (lambda r: r.update(meta=None), "no run sidecar"),
    (lambda r: [x.update(variant="no_persona") for x in r["rows"]], "not all variant full"),
    (lambda r: [x.update(served_model="a" if i % 2 else "b") for i, x in enumerate(r["rows"])], "served model ids"),
])
def test_scoring_refuses_an_incomplete_or_mixed_run_and_names_the_predictor(breakit, msg):
    es = _synthetic()
    run = _good_run(es)
    breakit(run)
    with pytest.raises(R.IncompleteRun, match=msg) as e:
        R.check_runs(es, {"m": run}, sample_hash="H")
    assert str(e.value).startswith("refusing to score: m:") and "u0" not in str(e.value)  # no user ids


def test_score_replay_refuses_through_the_check_and_on_duplicate_keys():
    es = _synthetic()
    b = _rows(es, lambda e: "scroll_to")
    run = _good_run(es)
    run["rows"] = run["rows"][:-5]
    with pytest.raises(R.IncompleteRun, match="5 missing"):
        R.score_replay({"m": run["rows"]}, {"B1": b, "B3": b}, n_boot=20, n_perm=50, sample=es, sample_hash="H",
                       meta_by_model={"m": run["meta"]})
    dup = _rows(es, lambda e: e["true"])
    with pytest.raises(R.IncompleteRun, match="duplicated"):  # no last-one-wins, even without a sample to check against
        R.score_replay({"m": dup + dup[:2]}, {"B1": b, "B3": b}, n_boot=20, n_perm=50)
    good = _good_run(es)
    sc = R.score_replay({"m": good["rows"]}, {"B1": b, "B3": b}, n_boot=30, n_perm=200, sample=es, sample_hash="H",
                        meta_by_model={"m": good["meta"]})
    assert sc["predictors"]["m"]["macro_recall"] == 1.0


def test_report_shows_invalid_resent_and_failed_shares_and_never_predicted_precision():
    es = _synthetic()
    rows = _rows(es, lambda e: e["true"] if e["session_id"] != "s0" else "scroll_to")
    for i, r in enumerate(rows):
        r["transport_retried"] = i % 4 == 0
        if r["session_id"] == "s1":
            r["pred"], r["transport_failed"] = None, True
        if r["session_id"] == "s2":
            r["pred"], r["invalid"] = None, True
    b = _rows(es, lambda e: "scroll_to")
    sc = R.score_replay({"m": rows}, {"B1": b, "B3": b}, n_boot=30, n_perm=200, meta_by_model={"m": _meta(0.001)})
    p = sc["predictors"]["m"]
    assert p["invalid_rate"] == pytest.approx(6 / 72) and p["transport_failed_rate"] == pytest.approx(6 / 72)
    assert p["transport_retried_rate"] == pytest.approx(18 / 72)
    md = R.render_markdown(sc)
    assert "Transport failed" in md and "Resent after a transport error" in md and "n/a" in md
    assert "as amended by A1" in md and "section 6 says 51" in md
    assert md.count(R.LABEL) >= 5  # the label sits under every table, not only at the top


# ---- the persona check belongs to the pick


_COMMON = {"prompt_commit": "abc1234", "sample_hash": "H", "served_models": ["served-x"],
           "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


def _b4c(model, **over):
    return _b4(model, **{**_COMMON, **over})


@pytest.mark.parametrize("b4,why", [
    (None, "no B4 provenance"),
    (_b4c("other"), "not of the pick"),
    (_b4c("lo", variant="full"), "not variant no_persona"),
    (_b4c("lo", prompt_commit="zzz9999"), "prompt commit differs"),
    (_b4c("lo", sample_hash="zzz"), "sample hash differs"),
    (_b4c("lo", served_models=["another-model"]), "served model id differs"),
    (_b4c("lo", extra_body={"chat_template_kwargs": {"enable_thinking": True}}), "extra_body differs"),
])
def test_persona_check_is_refused_unless_b4_is_the_picks_own_no_persona_run(b4, why):
    es = _synthetic()
    lo = _rows(es, lambda e: e["true"], usd=0.001)
    bad = _rows(es, lambda e: "scroll_to")
    metas = {"lo": {**_meta(0.001), **_COMMON}}
    sc = R.score_replay({"lo": lo}, {"B1": bad, "B3": bad, "B4": bad}, n_boot=50, n_perm=500, meta_by_model=metas, b4=b4)
    d = sc["decision"]
    assert d["pick"] == "lo" and d["persona_check"] is None and why in d["persona_check_refused"]
    assert "REFUSED" in " ".join(d["steps"]) and "persona check: REFUSED" in R.render_markdown(sc)


def test_persona_check_runs_when_b4_matches_the_pick_and_has_a_secondary_breakdown_on_surveyed_users():
    es = _synthetic()
    lo = _rows(es, lambda e: e["true"], usd=0.001)
    bad = _rows(es, lambda e: "scroll_to")
    metas = {"lo": {**_meta(0.001), **_COMMON}}
    b4 = _b4c("lo")
    surveyed = {f"u{i}" for i in range(8)}  # 4 of the 12 users have no survey
    sc = R.score_replay({"lo": lo}, {"B1": bad, "B3": bad, "B4": bad}, n_boot=50, n_perm=2000, meta_by_model=metas, b4=b4,
                        survey_users=surveyed)
    assert sc["decision"]["persona_check"]["keep_persona"] is True
    ss = sc["survey_subset"]
    assert ss["secondary"] and ss["n_users"] == 8 and ss["n_users_without_survey"] == 4 and ss["n_steps"] == 8 * 12
    assert ss["predictors"]["lo"]["macro_recall"] == 1.0 and ss["persona_check"]["keep_persona"] is True
    md = R.render_markdown(sc)
    assert "Secondary (A1): users who have a survey" in md and "Persona check on these users only" in md
    # nobody has a survey: no breakdown, no crash
    assert R.score_replay({"lo": lo}, {"B1": bad, "B3": bad}, n_boot=20, n_perm=100, survey_users=set())["survey_subset"] is None


# ---- the command line


@pytest.fixture
def cli(opera, monkeypatch, tmp_path):
    import argparse
    import importlib
    import sys
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root))
    E = importlib.import_module("ecosim_replay")
    monkeypatch.setattr(R, "UNIFORM_PER_USER", 100)
    R.build_sample(_split())  # writes the sample file in the fixture's data dir
    monkeypatch.setattr(E, "ROOT", tmp_path)
    monkeypatch.setenv("ECOSIM_SPEND_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(E, "Client", lambda cfg: FakeLLM())
    monkeypatch.setattr(E.Config, "from_env", classmethod(lambda cls, env=None: None))
    monkeypatch.setattr(E, "_git_short", lambda: "abc1234")

    def args(**kw):
        d = dict(model="m", variant="full", sample="tuning", limit=None, allocation="test1-dev", concurrency=16,
                 prompt_commit=None, gpu_type="H100", gpu_usd_per_hour=4.29, dev=False, prep_workers=0, out=None,
                 results_dir=None, prompt_variant=None, warm=False, gate_keep_usd=None, smoke=None,
                 verify_thinking_off=False, rebuild_prompts=False)
        return argparse.Namespace(**{**d, **kw})

    return E, args


def test_cli_refuses_test_runs_without_a_frozen_commit_and_dev_on_test_users(cli, capsys):
    E, args = cli
    assert E.cmd_run(args(sample="test", prompt_commit=None)) == 2
    assert E.cmd_run(args(sample="test", dev=True)) == 2 and "tuning users" in capsys.readouterr().out
    assert E.cmd_run(args(sample="tuning", limit=5)) == 2 and "dev run" in capsys.readouterr().out  # a subset is dev
    assert E.cmd_run(args(sample="tuning", prompt_commit="abc1234")) == 2  # tmp_path is not a git repo at that commit
    assert "refusing to run" in capsys.readouterr().out


def test_cli_dev_run_is_labelled_and_scores_only_as_tuning(cli, capsys, tmp_path):
    E, args = cli
    assert E.cmd_run(args(dev=True)) == 0
    meta = json.loads((tmp_path / "results" / "test1-dev" / "m-full.meta.json").read_text())
    assert meta["dev"] is True and meta["prompt_commit"] == "abc1234" and meta["gpu_type"] == "H100"
    out = capsys.readouterr().out
    assert "allocation test1-dev" in out
    # the dev sidecar is accepted for tuning users and refused as Test 1
    s = R.load_sample()
    rows = R.load_rows(tmp_path / "results" / "test1-dev" / "m-full.jsonl")
    run = {"m": {"rows": rows, "meta": meta, "variant": "full"}}
    R.check_runs(s["tuning"], run, sample_hash=s["hash"], allow_dev=True)
    with pytest.raises(R.IncompleteRun, match="dev run"):
        R.check_runs(s["tuning"], run, sample_hash=s["hash"])
    # score refuses a run whose file lost rows
    path = tmp_path / "results" / "test1-dev" / "m-full.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-2]))
    capsys.readouterr()
    assert E.cmd_score(argparse_ns(sample="tuning", models=["m"])) == 2
    assert "refusing to score: m:" in capsys.readouterr().out


def argparse_ns(**kw):
    import argparse
    return argparse.Namespace(**{**dict(sample="test", models=[], b4_model=None, n_boot=20, n_perm=50, out=None, results_dir=None,
                                        prompt_variant=R.PROMPT_VARIANT),
                                 **kw})


def test_score_output_carries_what_the_final_report_needs_without_the_sidecars(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)

    class Cfg(Flaky):
        from ecosim.infrastructure.llm_client import Config as _C
        config = _C("http://x/v1", "Qwen/Qwen3-8B", "sk-SECRET", {"chat_template_kwargs": {"enable_thinking": False}})

    kw = _run_kw(tmp_path, gpu_type="H100", gpu_usd_per_second=0.001, sample_name="tuning")
    R.run_replay(es[:5], llm=Cfg(), code_commit="c" * 40, **kw)
    R.run_replay(es, llm=Cfg(), code_commit="d" * 40, **kw)  # one resume, under a later code commit
    meta = json.loads((tmp_path / "res" / "m-full.meta.json").read_text())
    assert meta["sample_name"] == "tuning" and meta["code_commits"] == ["c" * 40, "d" * 40]
    rows = R.load_rows(kw["out_path"])
    base = B.baseline_rows(es, B.fit([["scroll_to", "leave"]]))
    before = R.score_replay({"m": rows}, dict(base), n_boot=50, n_perm=50)
    sc = R.score_replay({"m": rows}, base, n_boot=50, n_perm=50, meta_by_model={"m": meta}, sample=es, sample_hash="H",
                        sample_name="tuning", code_commit="e" * 40)
    assert set(before) <= set(sc) and set(before["predictors"]["m"]) <= set(sc["predictors"]["m"])  # keys only grow
    assert (sc["alpha"], sc["margin"], sc["decision_level"], sc["interval_level"]) == (0.05, 0.03, 0.975, 0.95)
    assert (sc["sample_hash"], sc["sample_name"], sc["code_commit"], sc["n_boot"]) == ("H", "tuning", "e" * 40, 50)
    pv = sc["predictors"]["m"]["provenance"]
    assert pv["prompt_commit"] == "abc1234" == pv["prompt_commits_in_rows"][0] and pv["code_commits"] == ["c" * 40, "d" * 40]
    assert pv["sample_hash"] == "H" and pv["sample_name"] == "tuning" and pv["served_models"] == ["served-x"]
    assert pv["gpu_type"] == "H100" and pv["gpu_usd_per_second"] == 0.001 and pv["gpu_usd_per_hour"] == pytest.approx(3.6)
    assert pv["starts"] == 2 and pv["resumes"] == 1 and pv["configured_model"] == "Qwen/Qwen3-8B"
    b1 = sc["predictors"]["B1"]["provenance"]
    assert b1["kind"] == "computed baseline" and b1["sample_hash"] == "H" and b1["starts"] == 0 and b1["served_models"] == []
    text = json.dumps(sc, default=str)
    assert "sk-SECRET" not in text and not any(e["session_id"] + ":" in text or e["user_id"] in text for e in es)


# --------------------------------------------------------------------------------------------- prompt variants, the
# prepared-prompt files, the warm-up and the gate (docs/prompt-dev.md section 6)


class VariantLLM(FakeLLM):
    """Records the system text of every step call; answers the warm-up request too."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.systems, self.warm_calls, self.first_request = [], 0, None

    def complete(self, messages, schema, *, max_tokens, **k):
        with self.lock:
            self.first_request = self.first_request or time.monotonic()
        if k.get("name") == "warm":
            assert max_tokens == 16 and k.get("content_retry") is False and schema == R.WARM_SCHEMA
            self.warm_calls += 1
            time.sleep(0.15)
            return {"ok": True}, Usage(prompt_tokens=10, completion_tokens=5, latency_s=0.15)
        with self.lock:
            self.systems.append(messages[0]["content"])
        return super().complete(messages, schema, max_tokens=max_tokens, **k)


def _passes_kw(tmp_path, **over):
    return {**dict(model="m", variant="full", results_root=tmp_path / "res", prompt_commit="abc1234", concurrency=4,
                   allow_low_concurrency=True, prep_workers=0, sample_hash="H", dev=True, data_dir=None), **over}


def test_history_items_carry_the_signed_scroll_distance_for_the_scroll_runs_variant():
    from ecosim.cognition.prompts import render_history
    from ecosim.config.action_config import Action
    from ecosim.profile.opera_actions import HistoryItem
    items = [HistoryItem(i, Action("scroll_to"), "page", "", False, "scroll", {"direction": d, "pixels": px})
             for i, (d, px) in enumerate([("down", 300), ("down", 200), ("up", 50)])]
    got = R._prompt_history(items)
    assert [p.scroll_px for p in got] == [300, 200, -50]
    assert render_history(got, collapse_scrolls=True).splitlines()[1] == "1-3. scrolled 3 times in a row: 500px down, 50px up"
    assert 'scroll_to page "down 300px"' in render_history(got)  # the control line is unchanged


def test_one_invocation_builds_every_variants_prompts_once_before_the_clock_and_writes_a_file_per_variant(
        opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    from ecosim.profile import opera_adapter as AD
    pages, real_obs, stamps = [], AD.observation, {}

    def counting(row):
        pages.append(1)
        stamps["last_page"] = time.monotonic()
        return real_obs(row)

    monkeypatch.setattr(R._adapter, "observation", counting)
    R.ensure_prepared(es, variant="full", prompt_variants=["control"], sample_hash="H", prompt_commit="abc1234",
                      workers=0, cache=False)
    one_name = len(pages)
    pages.clear()
    from ecosim.profile import opera_actions as A
    A._session_history.cache_clear()  # the history's own page conversions are cached per session
    llm, meter = VariantLLM(), Meter(tmp_path / "ledger.jsonl", allocations={"x": 5.0})
    res = R.run_passes(es, llm=llm, warm_llm=llm, prompt_variants=["control", "replay"], meter=meter, allocation="x",
                       gpu_usd_per_second=0.01, cache=False, **_passes_kw(tmp_path))
    assert len(pages) == one_name  # two prompt variants, each page converted once
    assert llm.first_request > stamps["last_page"] and llm.warm_calls == 1  # no request before every prompt exists
    assert [p["prompt_variant"] for p in res["passes"]] == ["control", "replay"] and not res["skipped"]
    a, b = tmp_path / "res" / "m-full.jsonl", tmp_path / "res" / "m-full-replay.jsonl"
    ra, rb = R.load_rows(a), R.load_rows(b)
    assert {r["prompt_variant"] for r in ra} == {"control"} and {r["prompt_variant"] for r in rb} == {"replay"}
    assert len(ra) == len(rb) == len(es)
    from ecosim.cognition.prompts import system_text
    assert set(llm.systems) == {system_text("full", "control"), system_text("full", "replay")}
    ma, mb = json.loads(a.with_suffix(".meta.json").read_text()), json.loads(b.with_suffix(".meta.json").read_text())
    assert ma["prompt_variant"] == "control" and mb["prompt_variant"] == "replay"
    # the warm-up is billed (the clock starts at the first request) but is outside the inference window
    assert ma["warm_seconds"] >= 0.15 and mb["warm_seconds"] == 0 and ma["wall_seconds"] >= ma["inference_seconds"] + 0.15
    assert ma["prep_seconds"] > 0 and mb["prep_seconds"] == 0
    billed = ma["wall_seconds"] + mb["wall_seconds"]
    assert meter.totals()["x"]["spent"] == pytest.approx(0.01 * billed, rel=0.25)
    # a resume under another prompt variant is refused; a score never mixes them
    with pytest.raises(ValueError, match="another prompt commit, sample, mode or setting"):
        R.run_replay(es, llm=llm, out_path=a, prompt_variant="replay", **{k: v for k, v in _passes_kw(tmp_path).items()
                                                                          if k not in ("results_root", "data_dir")})
    runs = {"m": {"rows": ra, "meta": ma, "variant": "full"}, "n": {"rows": rb, "meta": mb, "variant": "full"}}
    with pytest.raises(R.IncompleteRun, match="mix prompt variants"):
        R.check_runs(es, runs, sample_hash="H", allow_dev=True)
    with pytest.raises(R.IncompleteRun, match="not the frozen one"):
        R.check_runs(es, {"n": runs["n"]}, sample_hash="H")
    R.check_runs(es, {"n": runs["n"]}, sample_hash="H", allow_dev=True)


def test_outside_dev_only_the_frozen_prompt_variant_runs(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    other = next(n for n in R.PROMPT_VARIANTS if n != R.PROMPT_VARIANT)
    for names in ([other], [R.PROMPT_VARIANT, other]):
        with pytest.raises(ValueError, match="frozen prompt variant"):
            R.run_passes(es, llm=VariantLLM(), prompt_variants=names, **_passes_kw(tmp_path, dev=False))
    with pytest.raises(ValueError, match="frozen prompt variant"):
        R.run_replay(es, llm=VariantLLM(), prompt_variant=other, **_run_kw(tmp_path))
    with pytest.raises(ValueError, match="no smoke"):
        R.run_passes(es, llm=VariantLLM(), smoke=2, **_passes_kw(tmp_path, dev=False))
    assert not (tmp_path / "res").exists()
    res = R.run_passes(es, llm=VariantLLM(), cache=False, **_passes_kw(tmp_path, dev=False))  # the frozen one: fine
    assert res["passes"][0]["prompt_variant"] == R.PROMPT_VARIANT and res["passes"][0]["remaining"] == 0


def test_prepared_prompt_files_are_reused_and_a_stale_one_is_refused(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    kw = dict(variant="full", sample_hash="H", prompt_commit="abc1234", workers=0)
    built, failed, info = R.ensure_prepared(es, prompt_variants=["control", "replay"], **kw)
    assert not failed and info["prompts_built"] == ["control", "replay"] and info["prompts_from_cache"] == []
    files = sorted(f.name for f in (opera / "prepared").iterdir())
    assert len(files) == 2 and all("abc1234" in f and f.startswith("H-") for f in files)
    monkeypatch.setattr(R, "prepare_session", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rebuilt")))
    again, _, info2 = R.ensure_prepared(es, prompt_variants=["replay", "control"], **kw)
    assert info2["prompts_from_cache"] == ["replay", "control"] and again["control"] == built["control"]
    # other steps, another commit or another sample hash: another file, so nothing is reused by mistake
    for e2, change in ((es, dict(prompt_commit="def5678")), (es, dict(sample_hash="OTHER")), (es[:-1], {})):
        _, failed2, info3 = R.ensure_prepared(e2, prompt_variants=["control"], **{**kw, **change})
        assert info3["prompts_built"] == ["control"] and failed2  # it went to build (and the stub refused)
    assert len(list((opera / "prepared").iterdir())) == 2  # a failed build writes nothing
    # the prompt code changed since the file was written: refuse, and say how to rebuild
    monkeypatch.setattr(R, "prompt_fingerprint", lambda root=None: "changed")
    with pytest.raises(R.StaleCache, match="fingerprint.*prepare --rebuild"):
        R.ensure_prepared(es, prompt_variants=["control"], **kw)
    with pytest.raises(R.StaleCache):
        R.run_passes(es, llm=VariantLLM(), **_passes_kw(tmp_path))
    assert not (tmp_path / "res").exists()


def test_the_fingerprint_follows_the_prompt_files(tmp_path):
    (tmp_path / "ecosim" / "cognition").mkdir(parents=True)
    f = tmp_path / "ecosim" / "cognition" / "prompts.py"
    f.write_text("A = 1\n")
    a = R.prompt_fingerprint(tmp_path)
    f.write_text("A = 2\n")
    assert R.prompt_fingerprint(tmp_path) != a and R.prompt_fingerprint() == R.prompt_fingerprint()


def test_the_gate_skips_passes_that_would_not_fit_and_says_which(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    said = []
    meter = Meter(tmp_path / "ledger.jsonl", allocations={"x": 1.0})
    # each call takes 0.05 s at $1/s: a pass costs a few cents; keeping $5 back can never fit a $1 allocation
    res = R.run_passes(es, llm=VariantLLM(delay=0.05), prompt_variants=["control", "replay", "scroll_runs"], meter=meter,
                       allocation="x", gpu_usd_per_second=1.0, gate_keep_usd=5.0, cache=False, log=said.append,
                       **_passes_kw(tmp_path))
    assert [p["prompt_variant"] for p in res["passes"]] == ["control"] and res["skipped"] == ["replay", "scroll_runs"]
    assert res["stopped"] is None and any("gate" in x and "skipped" in x for x in said)
    assert not (tmp_path / "res" / "m-full-replay.jsonl").exists()
    # with nothing to keep back and room in the allocation, every pass runs
    meter2 = Meter(tmp_path / "ledger2.jsonl", allocations={"x": 50.0})
    res2 = R.run_passes(es, llm=VariantLLM(), prompt_variants=["control", "replay"], meter=meter2, allocation="x",
                        gpu_usd_per_second=1.0, gate_keep_usd=0.0, cache=False,
                        **_passes_kw(tmp_path, results_root=tmp_path / "res2"))
    assert len(res2["passes"]) == 2 and not res2["skipped"]


def test_smoke_runs_the_first_two_variants_on_a_subset_into_its_own_folder(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    res = R.run_passes(es, llm=VariantLLM(), prompt_variants=["control", "replay", "scroll_runs"], smoke=3, cache=False,
                       **_passes_kw(tmp_path))
    assert [s["total"] for s in res["smoke"]] == [3, 3] and len(res["passes"]) == 3
    sm = tmp_path / "res" / "smoke"
    assert len(R.load_rows(sm / "m-full.jsonl")) == 3 and len(R.load_rows(sm / "m-full-replay.jsonl")) == 3
    assert json.loads((sm / "m-full.meta.json").read_text())["subset_limit"] == 3
    assert len(R.load_rows(tmp_path / "res" / "m-full.jsonl")) == len(es)


def test_a_failed_thinking_check_or_warm_up_stops_before_any_step(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    llm = VariantLLM()
    res = R.run_passes(es, llm=llm, warm_llm=llm, thinking_check=lambda: False, cache=False, **_passes_kw(tmp_path))
    assert res["stopped"] == "the thinking-off check failed" and not res["passes"] and not llm.systems

    class Down(VariantLLM):
        def complete(self, *a, **k):
            raise LLMRequestError("no server")

    res = R.run_passes(es, llm=llm, warm_llm=Down(), cache=False, **_passes_kw(tmp_path))
    assert "warm-up" in res["stopped"] and not res["passes"]


def test_cli_prepare_then_run_several_variants_and_score_one(cli, capsys, tmp_path, opera):
    E, args = cli
    import argparse
    prep = argparse.Namespace(sample="tuning", variant=["full"], prompt_variant=["control", "replay"], limit=None,
                              prompt_commit=None, dev=True, prep_workers=0, rebuild=False)
    assert E.cmd_prepare(prep) == 0 and len(list((opera / "prepared").iterdir())) == 2
    capsys.readouterr()
    assert E.cmd_run(args(dev=True, prompt_variant=["control", "replay"])) == 0
    out = capsys.readouterr().out
    assert "from files: ['control', 'replay']" in out and "built: none" in out
    rd = tmp_path / "results" / "test1-dev"
    assert (rd / "m-full.jsonl").exists() and (rd / "m-full-replay.jsonl").exists()
    assert E.cmd_run(args(prompt_variant=["replay"], prompt_commit="abc1234")) == 2  # an override outside --dev
    assert "frozen prompt variant" in capsys.readouterr().out
    assert E.cmd_score(argparse_ns(sample="tuning", models=["m"], prompt_variant="replay")) == 0
    assert E.cmd_score(argparse_ns(sample="tuning", models=["m"])) == 0


def test_a_machine_sleep_during_the_window_is_recorded_and_rule_4_refuses_the_cost(opera, monkeypatch, tmp_path):
    es = _entries(opera, monkeypatch)
    real = time.time
    jump = {"by": 0.0}
    monkeypatch.setattr(R.time, "time", lambda: real() + jump["by"])

    class Sleepy(FakeLLM):  # the wall clock moves 300 s that the monotonic clock never sees
        def complete(self, *a, **k):
            jump["by"] = 300.0
            return super().complete(*a, **k)

    kw = _run_kw(tmp_path, gpu_usd_per_second=0.001)
    s = R.run_replay(es, llm=Sleepy(), **kw)
    meta = json.loads((tmp_path / "res" / "m-full.meta.json").read_text())
    assert s["uncounted_sleep_seconds"] > 290 and meta["uncounted_sleep_seconds"] > 290
    assert "slept" in R.gpu_cost({**meta, "mean_in_flight": 30.0})["problem"]
    s2 = R.run_replay(es, llm=FakeLLM(), **_run_kw(tmp_path, out_path=tmp_path / "res2" / "m-full.jsonl"))
    assert s2["uncounted_sleep_seconds"] == 0.0


def test_prepare_step_keeps_the_full_observation_and_the_stored_form_is_light(opera, monkeypatch):
    from ecosim.config.action_config import legal_actions
    from ecosim.profile.opera_actions import history_items, mapped_steps
    e = next(x for x in _entries(opera, monkeypatch) if x["key"] == "s1:1")
    m = next(x for x in mapped_steps("s1") if x.index == 1)
    p = R.prepare_step(e, m, history_items("s1", 1), None, "no_persona")
    assert legal_actions(p.obs, can_go_back=True).click  # other callers validate actions against the page
    lp = p.light()
    assert isinstance(lp.obs, R.LightObs) and lp.light() is lp and lp.messages == p.messages
    assert [x.id for x in lp.obs.elements] == [x.id for x in p.obs.elements]
    by = R.prepare_session("s1", [e], None, "no_persona")
    assert isinstance(by[0][R.PROMPT_VARIANT].obs, R.LightObs)
