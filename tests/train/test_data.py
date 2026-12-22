"""6.1 SFT data builder. Synthetic OPeRA-shaped data (invented content, ECOSIM_OPERA_DIR); no model call.
The one real-data test skips unless the data is present and prints counts only. OPeRA is research-only."""
import copy
import json
import os
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecosim.cognition.prompts import parse_step
from ecosim.config.action_config import validate
from ecosim.evaluation import opera_replay as R
from ecosim.infrastructure.llm_client import LLMOutputError
from ecosim.profile import opera_actions as A
from ecosim.profile import opera_loader as L
from ecosim.train import data as D

HTML = ("<title>{t}</title><main><a href='/a' name='l.a'>Alpha</a><button name='b.cart'>Add to cart</button>"
        "<input type='text' name='nav.q' aria-label='Search'></main>")
COLS = ["session_id", "action_id", "timestamp", "action_type", "navigation_type", "simplified_html",
        "simplified_html_new_page", "url", "scroll_detail", "click_type", "semantic_id", "target", "input_text"]
USERS = ("uA", "uB", "uC")
# per user three sessions: (action_type, click_type, navigation_type, semantic_id, input_text)
SHAPES = {
    "1": [("scroll", None, None, None, None), ("click", "product_link", None, "l.a", None),
          ("click", "purchase", None, "b.cart", None)],
    "2": [("click", "product_link", None, "zzz.missing", None), ("navigation", None, "back", None, None)],
    "3": [("input", None, None, "nav.q", "lamp"), ("scroll", None, None, None, None)],
}
# true types (test1 vocab) by session suffix and row index, including the synthetic leave
TRUTH = {"1": {0: "scroll_to", 1: "click_other", 2: "click_purchase"},
         "2": {0: "click_other", 1: "back", 2: "leave"},
         "3": {0: "search", 1: "scroll_to", 2: "leave"}}


def _tgt(tag="A", outer=""):
    return json.dumps({"tagName": tag, "id": "", "className": "", "innerText": "", "outerHTML": outer})


@pytest.fixture
def opera(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "OPeRA_full"
    cols = {c: [] for c in COLS}
    sess = []
    for u in USERS:
        for suf, rows in SHAPES.items():
            sid = f"{u}{suf}"
            sess.append((sid, u, len(rows)))
            for i, (at, ct, nt, sem, text) in enumerate(rows):
                vals = [sid, f"{sid}-{i}", f"2025-01-01T00:00:{i:02d}Z", at, nt, HTML.format(t=f"{sid}-{i}"), None,
                        "https://shop.example/p", json.dumps({"scroll_distance_y": 300}), ct, sem,
                        _tgt("INPUT", "<input type='text' name='nav.q'>") if at == "input" else _tgt(), text]
                for c, v in zip(COLS, vals):
                    cols[c].append(v)
    (raw / "action" / "train").mkdir(parents=True)
    pq.write_table(pa.table(cols), raw / "action" / "train" / "train-00000-of-00001.parquet")
    (raw / "session" / "train").mkdir(parents=True)
    pq.write_table(pa.table({"session_id": [s[0] for s in sess], "user_id": [s[1] for s in sess],
                             "action_count": [s[2] for s in sess]}), raw / "session" / "train" / "train.parquet")
    survey = json.dumps({"Personality": {"Big Five Scores": {"Extraversion": "High"}}})
    (raw / "user" / "train").mkdir(parents=True)
    pq.write_table(pa.table({"user_id": list(USERS), "survey": [survey, survey, ""], "raw_survey": ["", "", ""],
                             "interview_transcript": ["x"] * 3, "interview_transcript_processed": ["x"] * 3}),
                   raw / "user" / "train" / "train.parquet")
    monkeypatch.setenv("ECOSIM_OPERA_DIR", str(tmp_path))
    L._cached.cache_clear()
    A._session_history.cache_clear()
    return tmp_path


@pytest.fixture
def sp(opera):
    return L.split(expect_users=3, n_tuning=1)


def _tuning(sp):
    return list(sp["tuning"])


class _Recorder:
    """Stands in for the replay's model: records what the replay would send, then fails the call."""
    def __init__(self):
        self.calls = []

    def complete(self, messages, schema, **kw):
        self.calls.append((messages, schema))
        raise LLMOutputError("recorded")


# ---------------------------------------------------------------------------------------------- the guard


def test_guard_refuses_test_users_and_mixes(opera, sp):
    t, test = _tuning(sp), sp["test"]
    for bad in (test, [test[0]], t + [test[0]]):
        with pytest.raises(D.TestUserRefused):
            D.build_examples(bad, split=sp)
        with pytest.raises(D.TestUserRefused):
            list(D.iter_examples(bad, split=sp))
        with pytest.raises(D.TestUserRefused):
            D.write_dataset("x", bad, split=sp)
    assert not (opera / "train").exists()          # refused before anything was written
    with pytest.raises(D.TestUserRefused):
        D.build_examples(["not-a-user"], split=sp)
    assert D.build_examples(t, split=sp)           # tuning users are allowed


def test_fold_file_needs_the_acknowledgement_and_is_verified(opera, sp, tmp_path):
    t, test = _tuning(sp), sp["test"]
    f = tmp_path / "fold.json"
    with pytest.raises(D.TestUserRefused):
        D.make_fold_file(f, test[:1], t + test[1:], test1_reported=False, split=sp)
    assert not f.exists()
    with pytest.raises(D.TestUserRefused):
        D.make_fold_file(f, test[:1], t + test[1:], test1_reported=None, split=sp)   # truthy is not enough
    fold = D.make_fold_file(f, test[:1], t + test[1:], test1_reported=True, split=sp)
    ex = D.build_examples(test[:1], split=sp, fold_file=f)      # a test user, through the fold
    assert ex and {e["meta"]["user_id"] for e in ex} == set(test[:1])
    with pytest.raises(D.TestUserRefused):                       # not a training user of this fold
        D.build_examples(test[1:], split=sp, fold_file=f)
    with pytest.raises(D.TestUserRefused):
        D.build_examples(t, split=sp, fold_file=f)
    # forged / edited files
    forged = dict(fold, train_users=test, held_out_users=t)
    f.write_text(json.dumps(forged))
    with pytest.raises(D.TestUserRefused):
        D.build_examples(test[:1], split=sp, fold_file=f)
    f.write_text(json.dumps({k: v for k, v in fold.items() if k != "test1_reported"}))
    with pytest.raises(D.TestUserRefused):
        D.build_examples(test[:1], split=sp, fold_file=f)
    f.write_text(json.dumps(dict(fold, base_split_hash="0" * 64)))
    with pytest.raises(D.TestUserRefused):
        D.build_examples(test[:1], split=sp, fold_file=f)
    f.write_text("{not json")
    with pytest.raises(D.TestUserRefused):
        D.build_examples(test[:1], split=sp, fold_file=f)
    with pytest.raises(ValueError):                              # overlap
        D.make_fold_file(f, test, test, test1_reported=True, split=sp)


def test_fold_held_out_users_are_the_leakage_set(opera, sp, tmp_path):
    t, test = _tuning(sp), sp["test"]
    f = tmp_path / "fold.json"
    D.make_fold_file(f, test[:1], t + test[1:], test1_reported=True, split=sp)
    man = D.write_dataset("fold0", test[:1], split=sp, fold_file=f)
    assert man["n_held_out_users"] == 2 and man["provenance"]["source"] == "fold_file"


def test_kfold_users_cover_everyone_once():
    users = [f"u{i}" for i in range(54)]
    folds = D.kfold_users(users, 6)
    held = [u for _, h in folds for u in h]
    assert sorted(held) == sorted(users)
    assert all(not set(tr) & set(h) and len(tr) + len(h) == 54 for tr, h in folds)
    assert folds == D.kfold_users(list(reversed(users)), 6)


# ---------------------------------------------------------------------------------------------- the prompt


def test_inputs_are_byte_identical_to_the_replay_prompt(opera, sp):
    t = _tuning(sp)
    exs = D.build_examples(t, split=sp, unresolved="type_only")
    assert exs
    for ex in exs:
        m = ex["meta"]
        rec = _Recorder()
        entry = {"key": f"{m['session_id']}:{m['index']}", "session_id": m["session_id"], "index": m["index"],
                 "user_id": m["user_id"], "true": m["true"], "tags": []}
        R.replay_step(entry, llm=rec, model="m", variant="full")
        (sent, schema), = rec.calls
        assert json.dumps(ex["messages"][:3], sort_keys=True) == json.dumps(sent, sort_keys=True)
        assert ex["messages"][:3] == sent
        assert [x["role"] for x in ex["messages"]] == ["system", "user", "user", "assistant"]
        # the target is valid against the step schema the replay would use for this very step
        payload = json.loads(ex["messages"][3]["content"])
        assert D.schema_valid(payload, schema)
        assert list(payload) == ["state", "action"]
        _, action = parse_step(payload)
        assert action.to_dict() == payload["action"]


def test_no_persona_variant_matches_the_replay_too(opera, sp):
    t = _tuning(sp)
    ex = D.build_examples(t, split=sp, prompt_variant="no_persona")[0]
    m = ex["meta"]
    rec = _Recorder()
    R.replay_step({"key": "k", "session_id": m["session_id"], "index": m["index"], "user_id": m["user_id"],
                   "true": m["true"], "tags": []}, llm=rec, model="m", variant="no_persona")
    assert ex["messages"][:3] == rec.calls[0][0] and "Persona" not in ex["messages"][2]["content"].split("\n")[0]


def test_bad_options_are_refused(opera, sp):
    with pytest.raises(ValueError):
        D.build_examples(_tuning(sp), split=sp, variant="with_state")
    with pytest.raises(ValueError):
        D.build_examples(_tuning(sp), split=sp, unresolved="guess")
    with pytest.raises(ValueError):
        D.build_examples(_tuning(sp) * 2, split=sp)


# ---------------------------------------------------------------------------------------------- unresolved targets


def _mix(exs):
    out = {}
    for e in exs:
        out[e["meta"]["true"]] = out.get(e["meta"]["true"], 0) + 1
    return out


def test_unresolved_targets_are_dropped_and_counted(opera, sp):
    (u,) = _tuning(sp)
    rep = D.BuildReport()
    exs = D.build_examples([u], split=sp, report=rep)
    # per session: s1 = scroll(dropped), click_other(kept), click_purchase(kept); s2 = click unresolved(dropped),
    # back(kept), leave(kept); s3 = search(kept), scroll(dropped), leave(kept)
    assert rep.before == {"scroll_to": 2, "click_other": 2, "click_purchase": 1, "back": 1, "leave": 2, "search": 1}
    assert _mix(exs) == {"click_other": 1, "click_purchase": 1, "back": 1, "leave": 2, "search": 1}
    assert rep.after == _mix(exs)
    assert rep.dropped == {"scroll_has_no_section_target": 2, "unresolved_absent": 1}
    d = rep.to_dict()
    assert d["before"]["n"] == 9 and d["after"]["n"] == 6 and d["dropped_by_type"] == {"click_other": 1, "scroll_to": 2}
    assert abs(sum(d["after"]["share"].values()) - 1) < 1e-3
    # kept actions are the true ones, with real element ids
    by = {(e["meta"]["session_id"], e["meta"]["index"]): json.loads(e["messages"][3]["content"])["action"] for e in exs}
    assert by[(f"{u}1", 1)]["type"] == "click" and by[(f"{u}1", 2)]["type"] == "click"
    assert by[(f"{u}2", 1)] == {"type": "back"} and by[(f"{u}2", 2)] == {"type": "leave"}
    s = by[(f"{u}3", 0)]
    assert s["type"] == "search" and s["text"] == "lamp"
    assert not any(e["meta"]["target_placeholder"] for e in exs)


def test_type_only_keeps_scroll_with_a_flagged_placeholder(opera, sp):
    (u,) = _tuning(sp)
    rep = D.BuildReport()
    exs = D.build_examples([u], split=sp, unresolved="type_only", report=rep)
    assert _mix(exs) == {"scroll_to": 2, "click_other": 1, "click_purchase": 1, "back": 1, "leave": 2, "search": 1}
    assert rep.dropped == {"unresolved_absent": 1}                # an unresolved click is never faked
    flagged = [e for e in exs if e["meta"]["target_placeholder"]]
    assert len(flagged) == 2 and all(e["meta"]["true"] == "scroll_to" for e in flagged)
    assert rep.placeholder == 2


def test_no_reweighting_every_step_at_most_once(opera, sp):
    exs = D.build_examples(_tuning(sp), split=sp, unresolved="type_only")
    keys = [(e["meta"]["session_id"], e["meta"]["index"]) for e in exs]
    assert len(keys) == len(set(keys))
    n_mapped = sum(len(A.mapped_steps(s)) for s in (f"{_tuning(sp)[0]}{k}" for k in SHAPES))
    assert len(exs) <= n_mapped


# ---------------------------------------------------------------------------------------------- determinism, output


def test_determinism_and_output_location(opera, sp):
    t = _tuning(sp)
    a, b = D.build_examples(t, split=sp), D.build_examples(t, split=sp)
    assert json.dumps(a) == json.dumps(b)
    m1 = D.write_dataset("run", t, split=sp)
    h1 = {p.name: p.read_bytes() for p in (opera / "train" / "run").iterdir()}
    m2 = D.write_dataset("run", t, split=sp)
    h2 = {p.name: p.read_bytes() for p in (opera / "train" / "run").iterdir()}
    assert h1 == h2 and m1 == m2
    assert sorted(h1) == ["manifest.json", "messages.jsonl", "meta.jsonl"]
    lines = (opera / "train" / "run" / "messages.jsonl").read_text().splitlines()
    meta = (opera / "train" / "run" / "meta.jsonl").read_text().splitlines()
    assert len(lines) == len(meta) == m1["n_examples"] == len(a)
    assert set(json.loads(lines[0])) == {"messages"}                 # the tool-facing file carries messages only
    assert [json.loads(x) for x in lines] == [{"messages": e["messages"]} for e in a]
    assert m1["research_only"] is True and "ship" in m1["notice"] and m1["licence"] == L.LICENCE
    assert m1["prompt_commit"] and m1["provenance"]["source"] == "tuning_split" and m1["leakage_checked"] == len(a)
    assert m1["report"]["before"]["n"] >= m1["report"]["after"]["n"] > 0
    assert m1["report"]["input_tokens_est"]["n"] == len(a)
    assert not [p for p in (opera / "train" / "run").iterdir() if p.name.startswith(".")]   # no temp files left
    for bad in ("../x", "a/b", "", ".hidden"):
        with pytest.raises(ValueError):
            D.write_dataset(bad, t, split=sp)


# ---------------------------------------------------------------------------------------------- leakage check


def test_leakage_check_passes_a_clean_build_and_counts(opera, sp):
    exs = D.build_examples(_tuning(sp), split=sp, unresolved="type_only")
    assert D.leakage_check(exs, sp["test"]) == len(exs)
    assert D.leakage_check([], sp["test"]) == 0


def test_leakage_check_catches_planted_violations(opera, sp):
    exs = D.build_examples(_tuning(sp), split=sp, unresolved="type_only")
    held = set(sp["test"])
    # 1. a held-out user's session contributes
    bad = copy.deepcopy(exs)
    bad[0]["meta"]["user_id"] = sp["test"][0]
    with pytest.raises(D.LeakageError, match="held-out"):
        D.leakage_check(bad, held)
    # ... and the same example is fine when that user is not held out
    assert D.leakage_check(bad, set())
    # 2. the target step itself appears in the history (extra numbered line)
    withhist = next(e for e in exs if e["meta"]["n_history"] >= 1)
    bad = copy.deepcopy(withhist)
    n = bad["meta"]["n_history"]
    bad["messages"][2]["content"] = bad["messages"][2]["content"].replace(
        "\n\nReply with", f"\n{n + 1}. click link \"Alpha\"\n\nReply with", 1)
    assert f"{n + 1}. click" in bad["messages"][2]["content"]
    with pytest.raises(D.LeakageError, match="history"):
        D.leakage_check([bad], held)
    # 3. the meta says the history reaches the target row
    bad = copy.deepcopy(withhist)
    bad["meta"]["history_last_index"] = bad["meta"]["index"]
    with pytest.raises(D.LeakageError, match="reaches"):
        D.leakage_check([bad], held)
    # 4. history shown that the meta does not record
    first = next(e for e in exs if e["meta"]["n_history"] == 0)
    bad = copy.deepcopy(first)
    bad["messages"][2]["content"] = bad["messages"][2]["content"].replace(
        "So far: (nothing yet)", "So far:\n1. click link \"Alpha\"")
    with pytest.raises(D.LeakageError):
        D.leakage_check([bad], held)
    # 5. the same step twice
    with pytest.raises(D.LeakageError, match="twice"):
        D.leakage_check([exs[0], copy.deepcopy(exs[0])], held)
    # 6. no identity: cannot be checked, so it is refused
    bad = copy.deepcopy(exs[0])
    del bad["meta"]["session_id"]
    with pytest.raises(D.LeakageError):
        D.leakage_check([bad], held)


def test_builder_history_never_contains_the_target_step(opera, sp):
    for e in D.build_examples(_tuning(sp), split=sp, unresolved="type_only"):
        m = e["meta"]
        hist = [h for h in A.history_items(m["session_id"], m["index"])]
        assert all(h.index < m["index"] for h in hist) and m["n_history"] == len(hist)


# ---------------------------------------------------------------------------------------------- real data


def _real_dir():
    try:
        d = L.default_data_dir()
    except RuntimeError:
        return None
    return d if (d / "raw" / "OPeRA_full" / "action").exists() else None


@pytest.mark.slow
@pytest.mark.skipif(_real_dir() is None or "ECOSIM_OPERA_DIR" in os.environ, reason="real OPeRA data not present")
def test_real_tuning_users_aggregate_sanity(tmp_path):
    L._cached.cache_clear()
    sp = L.split()
    rep = D.BuildReport()
    n, chk = 0, D.LeakageChecker(sp["test"])
    for ex in D.iter_examples(sp["tuning"], unresolved="drop", split=sp, report=rep):
        chk.check(ex)
        n += 1
    d = rep.to_dict()
    print("tuning users:", len(sp["tuning"]), "mapped steps:", d["before"]["n"], "examples:", n,
          "after mix:", d["after"]["by_type"], "dropped:", d["dropped"])
    assert n == d["after"]["n"] == chk.n and 0 < n < d["before"]["n"]
    assert d["before"]["n"] == 3184                    # the pre-registered tuning pool (docs/training.md)
    assert set(d["after"]["by_type"]) <= {"click_other", "click_purchase", "search", "back", "leave"}
    assert d["input_tokens_est"]["max"] <= 8000 + 2500  # page cap plus system text, persona and history
    with pytest.raises(D.TestUserRefused):
        D.build_examples(sp["test"][:1], split=sp)
