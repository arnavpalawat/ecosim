"""OPeRA loader tests (5.1). Synthetic Parquet only; the real-data test skips unless the data is present."""

import json
import resource
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecosim.profile import opera_loader as L

ACTION_COLS = ["session_id", "action_id", "timestamp", "action_type", "simplified_html", "click_type"]


def _write(path: Path, table: pa.Table, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, **kw)


@pytest.fixture
def synth(tmp_path, monkeypatch):
    """3 users + 4 sessions over 2 action shards; session s2 spans both shards; tiny row groups."""
    raw = tmp_path / "raw" / "OPeRA_full"
    plan = {  # shard -> list of (session, n_actions, last_click_type)
        "train-00000-of-00002": [("s1", 5, "purchase"), ("s2", 3, None)],
        "train-00001-of-00002": [("s2", 4, "purchase"), ("s3", 2, "other")],
    }
    for shard, sess in plan.items():
        cols = {c: [] for c in ACTION_COLS}
        for sid, n, last in sess:
            base = 3 if shard.startswith("train-00001") and sid == "s2" else 0
            for i in range(n):
                end = i == n - 1
                cols["session_id"].append(sid)
                cols["action_id"].append(f"zz{9 - i}-{sid}-{shard[-7]}")  # NOT sortable chronologically
                cols["timestamp"].append(f"2025-01-01T00:00:{base + i:02d}Z")
                cols["action_type"].append("click" if end and last else "scroll")
                cols["simplified_html"].append("<html>" + "x" * 50 + "</html>")
                cols["click_type"].append(last if end else None)
        _write(raw / "action" / f"{shard}.parquet", pa.table(cols), row_group_size=3)
    sess_rows = {"session_id": ["s1", "s2", "s3"], "user_id": ["uA", "uB", "uC"], "action_count": [5, 7, 2]}
    _write(raw / "session" / "train" / "train.parquet", pa.table({k: v[:2] for k, v in sess_rows.items()}))
    _write(raw / "session" / "test" / "test.parquet", pa.table({k: v[2:] for k, v in sess_rows.items()}))
    survey = json.dumps({"Personality": {"Big Five Scores": {"Extraversion": "High"}}})
    ucols = lambda ids, sv: pa.table({"user_id": ids, "survey": sv, "raw_survey": sv,
                                      "interview_transcript": ["SECRET"] * len(ids),
                                      "interview_transcript_processed": ["SECRET"] * len(ids)})
    _write(raw / "user" / "train" / "train.parquet", ucols(["uA", "uB"], [survey, ""]))
    _write(raw / "user" / "test" / "test.parquet", ucols(["uB", "uC"], [survey, survey]))
    monkeypatch.setenv("ECOSIM_OPERA_DIR", str(tmp_path))
    L._cached.cache_clear()
    return tmp_path


def test_users_dedupe_and_empty_survey(synth):
    u = {x["user_id"]: x for x in L.users()}
    assert sorted(u) == ["uA", "uB", "uC"]
    assert u["uB"]["survey"] is not None  # empty row in train, filled row in test: keep the filled one
    assert sorted(u["uB"]["dataset_splits"]) == ["test", "train"]
    assert "interview_transcript" not in str(u)


def test_sessions_carry_dataset_label(synth):
    s = {x["session_id"]: x for x in L.sessions()}
    assert s["s1"]["split_label"] == "train" and s["s3"]["split_label"] == "test"
    assert s["s2"]["user_id"] == "uB" and s["s2"]["action_count"] == 7


def test_steps_order_counts_and_cross_shard_session(synth):
    for sid, n in (("s1", 5), ("s2", 7), ("s3", 2)):
        rows = L.steps(sid)
        assert len(rows) == n and {r["session_id"] for r in rows} == {sid}
        ts = [r["timestamp"] for r in rows]
        assert ts == sorted(ts) and len(set(ts)) == n


def test_column_projection(synth):
    rows = L.steps("s2", columns=["action_id", "click_type"])
    assert set(rows[0]) == {"action_id", "click_type"} and len(rows) == 7
    assert "simplified_html" in L.steps("s2")[0]


def test_unknown_session(synth):
    with pytest.raises(KeyError):
        L.steps("nope")


def test_index_cached_and_invalidated(synth):
    L.steps("s1")
    cache = synth / "cache" / "index.json"
    assert cache.exists()
    idx = json.loads(cache.read_text())
    assert idx["sessions"]["s2"] == [["action/train-00000-of-00002.parquet", 5, 3],
                                     ["action/train-00001-of-00002.parquet", 0, 4]]
    L._cached.cache_clear()
    cache.write_text(json.dumps({**idx, "fingerprint": [["stale", 1, 1]]}))
    assert len(L.steps("s2")) == 7  # stale cache is rebuilt, not trusted
    assert json.loads(cache.read_text())["fingerprint"] == idx["fingerprint"]


def test_session_outcome(synth):
    assert L.session_outcome("s1") == "purchase"
    assert L.session_outcome("s2") == "purchase"  # last row is in the second shard
    assert L.session_outcome("s3") == "leave"  # ends on a non-purchase click


def test_split_procedure_deterministic(synth):
    kw = dict(expect_users=3, n_tuning=1)
    a = L.split(**kw)
    assert (len(a["tuning"]), len(a["test"]), a["n_users"], a["seed"]) == (1, 2, 3, 20261222)
    assert not set(a["tuning"]) & set(a["test"])
    (synth / "split.json").unlink()
    assert L.split(**kw) == a  # rebuilt identically
    assert json.loads((synth / "split.json").read_text()) == a


def test_split_and_index_carry_licence_without_changing_hash(synth):
    import hashlib
    a = L.split(expect_users=3, n_tuning=1)
    body = {k: a[k] for k in ("seed", "tuning", "test")}
    assert a["hash"] == hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    assert a["licence"] == L.LICENCE and "CC BY 4.0" in a["licence"]
    stored = json.loads((synth / "split.json").read_text())
    assert stored["licence"] == L.LICENCE
    # an older unlabelled file is accepted (same hash) and relabelled
    del stored["licence"]
    (synth / "split.json").write_text(json.dumps(stored))
    assert L.split(expect_users=3, n_tuning=1)["hash"] == a["hash"]
    assert json.loads((synth / "split.json").read_text())["licence"] == L.LICENCE
    L.steps("s1")
    assert json.loads((synth / "cache" / "index.json").read_text())["licence"] == L.LICENCE


def test_split_fails_loudly(synth):
    with pytest.raises(AssertionError):
        L.split()  # synthetic data has 3 users, not 54
    L.split(expect_users=3, n_tuning=1)
    with pytest.raises(AssertionError):
        L.split(expect_users=3, n_tuning=2)  # differs from the stored file


def test_split_reference_procedure_on_54_ids():
    import random
    ids = sorted(f"u{i:02d}" for i in range(54))
    random.Random(20261222).shuffle(ids)
    assert len(ids[:10]) == 10 and len(ids[10:]) == 44


# ---- real data (skipped unless present) -----------------------------------------------------

def _real_dir():
    try:
        d = L.default_data_dir()
    except RuntimeError:
        return None
    return d if (d / L.RAW_SUBDIR / "action").is_dir() else None


@pytest.mark.skipif(_real_dir() is None or "ECOSIM_OPERA_DIR" in __import__("os").environ,
                    reason="real OPeRA data not present")
def test_real_data_counts_and_memory():
    L._cached.cache_clear()
    d = _real_dir()
    sess = L.sessions(d)
    peak0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    n = purchases = 0
    for s in sess:
        rows = L.steps(s["session_id"], columns=["action_id", "action_type", "click_type", "timestamp"], data_dir=d)
        assert len(rows) == s["action_count"]
        ts = [r["timestamp"] for r in rows]
        assert ts == sorted(ts)
        n += len(rows)
        last = rows[-1]
        purchases += last["action_type"] == "click" and last["click_type"] == "purchase"
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    peak_gb = peak / (1e9 if sys.platform == "darwin" else 1e6)
    sp = L.split(d)
    print(f"actions={n} sessions={len(sess)} users={sp['n_users']} split={len(sp['tuning'])}/{len(sp['test'])} "
          f"purchase_outcomes={purchases} peak_rss_gb={peak_gb:.2f} (baseline {peak0 / (1e9 if sys.platform == 'darwin' else 1e6):.2f})")
    assert (n, len(sess), sp["n_users"], len(sp["tuning"]), len(sp["test"]), purchases) == (28904, 692, 54, 10, 44, 386)
    assert peak_gb < 1.5
