"""Acceptance tests for micro-phase 5.1 (OPeRA intake).

Plan "Done when": the loader counts match the card (692 sessions, ~28.9k steps; users are 54 per amendment A1,
the card says 51); the user split from 0.4 is fixed (seed 20261222, 10 tuning / 44 test, no user in both).
Deliverable: a loader, and a licence label on every derived artifact. Contract out: load_sessions(split).

Only gaps in tests/profile/test_opera_loader.py are covered here (that file already checks dedupe, ordering,
cross-shard sessions, projection, the index cache, outcomes, split determinism/fail-loud on tiny synthetic data,
and one real-data counts/memory test that reads every step). Real data is read only when present, and only the
small columns (users, sessions); nothing from it is copied here.
"""

import json
import os
import random
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ecosim.profile import opera_loader as L

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261222


def _write(path: Path, table: pa.Table):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _users_table(ids):
    return pa.table({"user_id": ids, "survey": ["{}"] * len(ids), "raw_survey": ["{}"] * len(ids),
                     "interview_transcript": ["x"] * len(ids), "interview_transcript_processed": ["x"] * len(ids)})


def _make_dir(tmp_path, ids, name="d"):
    """Synthetic OPeRA dir with the given users spread over train/test user files (overlapping a little)."""
    base = tmp_path / name
    raw = base / "raw" / "OPeRA_full"
    half = len(ids) // 2
    _write(raw / "user" / "train" / "train.parquet", _users_table(ids[:half + 2]))
    _write(raw / "user" / "test" / "test.parquet", _users_table(ids[half:]))
    return base


def _ids54():
    return [f"user-{i:02d}" for i in range(54)]


@pytest.fixture(autouse=True)
def _clear():
    L._cached.cache_clear()
    yield
    L._cached.cache_clear()


# ---- the split is fixed (synthetic, always runs) -------------------------------------------------

def test_split_constants_are_the_preregistered_ones():
    """5.1 done-when: the user split from 0.4/A1 is fixed (seed 20261222, 10 tuning, 54 users)."""
    assert (L.SPLIT_SEED, L.N_TUNING, L.EXPECTED_USERS) == (SEED, 10, 54)


def test_split_54_users_is_10_44_disjoint_and_complete(tmp_path):
    """5.1 done-when: 10 tuning / 44 test users, no user in both, every user in exactly one."""
    ids = _ids54()
    sp = L.OperaData(_make_dir(tmp_path, ids)).split()
    assert (len(sp["tuning"]), len(sp["test"]), sp["n_users"], sp["seed"]) == (10, 44, 54, SEED)
    assert not set(sp["tuning"]) & set(sp["test"])
    assert sorted(sp["tuning"] + sp["test"]) == sorted(ids)
    assert sp["tuning"] == sorted(sp["tuning"]) and sp["test"] == sorted(sp["test"])


def test_split_matches_independent_reference_and_hash(tmp_path):
    """5.1 done-when: the split is exactly Random(20261222).shuffle of sorted ids, first 10 tuning; hash covers it."""
    import hashlib
    ids = _ids54()
    sp = L.OperaData(_make_dir(tmp_path, ids)).split()
    ref = sorted(ids)
    random.Random(SEED).shuffle(ref)
    assert sp["tuning"] == sorted(ref[:10]) and sp["test"] == sorted(ref[10:])
    body = {"seed": SEED, "tuning": sp["tuning"], "test": sp["test"]}
    assert sp["hash"] == hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def test_split_independent_of_file_row_order_and_layout(tmp_path):
    """5.1 done-when: the split is fixed regardless of row order or how users are spread over files."""
    ids = _ids54()
    a = L.OperaData(_make_dir(tmp_path, ids, "a")).split()
    shuffled = ids[:]
    random.Random(1).shuffle(shuffled)
    b = L.OperaData(_make_dir(tmp_path, shuffled, "b")).split()
    assert a == b


def test_split_depends_on_user_ids_only_not_on_sessions_or_surveys(tmp_path):
    """5.1: a user with an empty survey (6 of 66 rows in A1) stays in the split."""
    ids = _ids54()
    base = _make_dir(tmp_path, ids)
    tbl = _users_table(ids).set_column(1, "survey", pa.array([""] * 54))
    _write(base / "raw" / "OPeRA_full" / "user" / "train" / "train.parquet", tbl)
    sp = L.OperaData(base).split()
    assert sp["n_users"] == 54 and sorted(sp["tuning"] + sp["test"]) == sorted(ids)


def test_split_refuses_wrong_user_count(tmp_path):
    """A1: the count is asserted (54); 51 users must fail loudly, not silently re-split."""
    with pytest.raises(AssertionError):
        L.OperaData(_make_dir(tmp_path, _ids54()[:51])).split()


def test_stored_split_file_is_authoritative(tmp_path):
    """5.1 done-when (fixed): a tampered split.json makes split() refuse rather than overwrite or return it."""
    base = _make_dir(tmp_path, _ids54())
    d = L.OperaData(base)
    good = d.split()
    p = base / "split.json"
    tampered = {**good, "tuning": good["test"][:10], "test": good["tuning"] + good["test"][10:]}
    p.write_text(json.dumps(tampered))
    with pytest.raises(AssertionError):
        L.OperaData(base).split()
    assert json.loads(p.read_text()) == tampered  # not silently overwritten


def test_split_written_once_and_reread_unchanged(tmp_path):
    """5.1 done-when: split.json is created on first call and a second call returns the identical dict."""
    base = _make_dir(tmp_path, _ids54())
    first = L.OperaData(base).split()
    assert json.loads((base / "split.json").read_text()) == first
    assert L.OperaData(base).split() == first


# ---- loader hygiene ------------------------------------------------------------------------------

def test_users_never_exposes_interview_transcripts(tmp_path):
    """5.1 deliverable: read only as data; interview text (large, sensitive) is never loaded into users()."""
    base = _make_dir(tmp_path, ["a", "b", "c"])
    for u in L.OperaData(base).users():
        assert set(u) == {"user_id", "survey", "dataset_splits"}


def test_missing_files_fail_loudly(tmp_path):
    """5.1: an absent/partial data dir raises FileNotFoundError, never returns an empty list silently."""
    with pytest.raises(FileNotFoundError):
        L.OperaData(tmp_path / "nothing").sessions()
    with pytest.raises(FileNotFoundError):
        L.OperaData(tmp_path / "nothing").users()


def test_env_var_overrides_default_dir(tmp_path, monkeypatch):
    """5.1 contract: ECOSIM_OPERA_DIR selects the data dir."""
    monkeypatch.setenv("ECOSIM_OPERA_DIR", str(tmp_path / "x"))
    assert L.default_data_dir() == tmp_path / "x"


def test_opera_data_is_gitignored():
    """5.1 deliverable: data/opera/ is gitignored (research-only data must never be committable)."""
    lines = [l.strip() for l in (ROOT / ".gitignore").read_text().splitlines()]
    assert any(l in ("data/", "/data/", "data/opera/", "/data/opera/", "data") for l in lines)


# ---- licence label ------------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="BUG: split() output / split.json (derived artifact) carries no licence "
                                       "label; plan 5.1 asks for one on every derived artifact")
def test_derived_split_artifact_carries_research_only_licence(tmp_path):
    """5.1 deliverable: a licence label on every derived artifact (split.json is derived from OPeRA user ids)."""
    base = _make_dir(tmp_path, _ids54())
    sp = L.OperaData(base).split()
    text = json.dumps(sp).lower() + (base / "split.json").read_text().lower()
    assert "licen" in text and "research" in text


# ---- real data (skipped unless present) ----------------------------------------------------------

def _real_dir():
    try:
        d = L.default_data_dir()
    except RuntimeError:
        return None
    return d if (d / L.RAW_SUBDIR / "session").is_dir() and (d / L.RAW_SUBDIR / "user").is_dir() else None


real = pytest.mark.skipif(_real_dir() is None, reason="real OPeRA data not present")


@real
def test_real_counts_match_card_and_amendment():
    """5.1 done-when: 692 sessions, 28,904 actions, 54 unique users (A1; the card says 51), 6 empty surveys of 66 rows."""
    d = _real_dir()
    sess = L.sessions(d)
    assert len(sess) == 692
    assert sum(s["action_count"] for s in sess) == 28904
    assert len({s["session_id"] for s in sess}) == 692
    us = L.users(d)
    assert len(us) == 54
    # raw user rows: 66 in total, 6 with an empty survey (read the small columns directly, not the transcripts)
    rows = []
    for f in sorted((d / L.RAW_SUBDIR / "user").rglob("*.parquet")):
        t = pq.read_table(f, columns=["user_id", "survey"])
        rows += list(zip(t["user_id"].to_pylist(), t["survey"].to_pylist()))
    assert len(rows) == 66
    assert sum(1 for _, raw in rows if L._parse_survey(raw) is None) == 6


@real
def test_real_every_session_has_a_known_user():
    """5.1 done-when: sessions link to the users the split is made of (contract for load_sessions(split))."""
    d = _real_dir()
    uids = {u["user_id"] for u in L.users(d)}
    assert {s["user_id"] for s in L.sessions(d)} <= uids


@real
def test_real_split_is_10_44_disjoint_and_matches_stored_file(tmp_path):
    """5.1 done-when: real split is 10/44, disjoint, recomputes to exactly the stored split.json (fixed)."""
    d = _real_dir()
    # recompute in a scratch dir that symlinks only the user files, so the real split.json is never written
    raw = tmp_path / "raw" / "OPeRA_full"
    raw.mkdir(parents=True)
    (raw / "user").symlink_to(d / L.RAW_SUBDIR / "user")
    fresh = L.OperaData(tmp_path).split()
    assert (len(fresh["tuning"]), len(fresh["test"])) == (10, 44)
    assert not set(fresh["tuning"]) & set(fresh["test"])
    stored = d / "split.json"
    if stored.exists():
        assert json.loads(stored.read_text()) == fresh
    uids = {u["user_id"] for u in L.users(d)}
    assert set(fresh["tuning"]) | set(fresh["test"]) == uids


@real
def test_real_manifest_records_licence_and_verification():
    """5.1 deliverable: the download manifest labels the licence as research-only and every file is verified."""
    m = _real_dir() / "MANIFEST.json"
    if not m.exists():
        pytest.skip("no manifest")
    data = json.loads(m.read_text())
    assert "research" in data["license"].lower()
    assert data["files"] and all(f["verified"] and f["sha256"] == f["expected_sha256"] for f in data["files"])
