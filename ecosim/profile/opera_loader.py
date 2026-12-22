"""OPeRA intake (micro-phase 5.1): a memory-safe loader, the pre-registered person split, session outcomes.

OPeRA is research-only data: nothing read here may be committed (data/ is git-ignored).

API (all functions take an optional ``data_dir``; default: env ``ECOSIM_OPERA_DIR``, else
``<main checkout>/data/opera``, found through ``git --git-common-dir`` so every worktree sees it):

    users()                      -> [{"user_id", "survey": dict | None, "dataset_splits": [..]}], sorted by user_id
    sessions()                   -> [{"session_id", "user_id", "action_count", "split_label"}]
    steps(session_id, columns=None) -> [row dict, ...] in the session's recorded order
    session_outcome(session_id)  -> "purchase" | "leave"      (pre-registration A1)
    split()                      -> {"seed", "tuning": [...], "test": [...], "hash", ...}  (also data/opera/split.json)

Memory design. ``simplified_html`` has a median of ~118k characters, so the action table is never read whole.
On first use a small index (session_id -> [(shard, first row, row count)] plus each shard's row-group sizes) is
built by reading only the ``session_id`` column of each shard, and cached in ``<data_dir>/cache/index.json``
(invalidated when shard names, sizes or mtimes change). ``steps`` then reads only the row groups that hold the
session, only the requested columns. Pass ``columns=`` without the HTML/image columns for cheap reads.

ORDER. The brief said "action_id order", but action_ids are random UUIDs. Rows are stored chronologically within
each shard (timestamps verified non-decreasing on the real data), and a session that spans two shards continues in
the next shard in sorted file order, so ``steps`` returns the stored order.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import pyarrow.parquet as pq

SPLIT_SEED = 20261222  # docs/PREREGISTRATION.md section 3 and amendment A1
N_TUNING = 10
EXPECTED_USERS = 54
RAW_SUBDIR = Path("raw") / "OPeRA_full"
LICENCE = "OPeRA (NEU-HAI/OPeRA): CC BY 4.0; research purposes only; not for training shipped models"


def default_data_dir() -> Path:
    env = os.environ.get("ECOSIM_OPERA_DIR")
    if env:
        return Path(env)
    out = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                         cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
    common = out.stdout.strip()
    if out.returncode != 0 or not common:
        raise RuntimeError("cannot locate the main checkout; set ECOSIM_OPERA_DIR")
    return Path(common).parent / "data" / "opera"


class OperaData:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        self.raw = self.dir / RAW_SUBDIR
        self._index: dict | None = None

    # ---- raw file discovery ------------------------------------------------------------------
    def _files(self, kind: str) -> list[Path]:
        files = sorted((self.raw / kind).rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no OPeRA {kind} parquet files under {self.raw / kind}")
        return files

    # ---- users -------------------------------------------------------------------------------
    def users(self) -> list[dict[str, Any]]:
        by: dict[str, dict[str, Any]] = {}
        for f in self._files("user"):
            label = f.stem
            t = pq.read_table(f, columns=["user_id", "survey"])  # never the interview transcripts
            for uid, raw in zip(t["user_id"].to_pylist(), t["survey"].to_pylist()):
                survey = _parse_survey(raw)
                rec = by.setdefault(uid, {"user_id": uid, "survey": None, "dataset_splits": []})
                if label not in rec["dataset_splits"]:
                    rec["dataset_splits"].append(label)
                if rec["survey"] is None:  # duplicate rows were identical; prefer any non-empty one
                    rec["survey"] = survey
        return [by[k] for k in sorted(by)]

    # ---- sessions ----------------------------------------------------------------------------
    def sessions(self) -> list[dict[str, Any]]:
        out = []
        for f in self._files("session"):
            t = pq.read_table(f, columns=["session_id", "user_id", "action_count"])
            for sid, uid, n in zip(t["session_id"].to_pylist(), t["user_id"].to_pylist(),
                                   t["action_count"].to_pylist()):
                out.append({"session_id": sid, "user_id": uid, "action_count": n, "split_label": f.stem})
        return out

    # ---- action index ------------------------------------------------------------------------
    def _fingerprint(self) -> list:
        return [[str(p.relative_to(self.raw)), p.stat().st_size, int(p.stat().st_mtime)]
                for p in self._files("action")]

    def _build_index(self) -> dict:
        shards: dict[str, list[int]] = {}
        sessions: dict[str, list[list]] = {}
        for p in self._files("action"):
            rel = str(p.relative_to(self.raw))
            pf = pq.ParquetFile(p)
            shards[rel] = [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]
            ids = pf.read(columns=["session_id"])["session_id"].to_pylist()  # one small column only
            start = 0
            for i in range(1, len(ids) + 1):
                if i == len(ids) or ids[i] != ids[start]:
                    sessions.setdefault(ids[start], []).append([rel, start, i - start])
                    start = i
        return {"licence": LICENCE, "fingerprint": self._fingerprint(), "shards": shards, "sessions": sessions}

    def index(self) -> dict:
        if self._index is not None:
            return self._index
        cache = self.dir / "cache" / "index.json"
        try:
            idx = json.loads(cache.read_text())
            if idx.get("fingerprint") == self._fingerprint() and idx.get("licence") == LICENCE:
                self._index = idx
                return idx
        except (OSError, ValueError):
            pass
        idx = self._build_index()
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(idx))
        os.replace(tmp, cache)
        self._index = idx
        return idx

    def steps(self, session_id: str, *, columns: Sequence[str] | None = None) -> list[dict[str, Any]]:
        runs = self.index()["sessions"].get(session_id)
        if runs is None:
            raise KeyError(f"unknown session_id {session_id!r}")
        cols = list(columns) if columns is not None else None
        out: list[dict[str, Any]] = []
        for rel, start, n in runs:
            sizes = self.index()["shards"][rel]
            rgs, first, pos = [], 0, 0
            for g, sz in enumerate(sizes):
                if pos + sz > start and pos < start + n:
                    if not rgs:
                        first = pos
                    rgs.append(g)
                pos += sz
            t = pq.ParquetFile(self.raw / rel).read_row_groups(rgs, columns=cols)
            out.extend(t.slice(start - first, n).to_pylist())
        return out

    def session_outcome(self, session_id: str) -> str:
        rows = self.steps(session_id, columns=["action_type", "click_type"])
        last = rows[-1] if rows else {}
        return "purchase" if last.get("action_type") == "click" and last.get("click_type") == "purchase" else "leave"

    # ---- pre-registered split ----------------------------------------------------------------
    def split(self, *, expect_users: int | None = EXPECTED_USERS, n_tuning: int = N_TUNING,
              seed: int = SPLIT_SEED) -> dict[str, Any]:
        ids = sorted({u["user_id"] for u in self.users()})
        if expect_users is not None and len(ids) != expect_users:
            raise AssertionError(f"expected {expect_users} unique users, found {len(ids)}")
        random.Random(seed).shuffle(ids)
        tuning, test = sorted(ids[:n_tuning]), sorted(ids[n_tuning:])
        if expect_users == EXPECTED_USERS and n_tuning == N_TUNING and (len(tuning), len(test)) != (10, 44):
            raise AssertionError("split must be 10 tuning / 44 test")
        body = {"seed": seed, "tuning": tuning, "test": test}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        result = {**body, "n_users": len(ids), "hash": digest}  # the hash covers the user lists only
        labelled = {**result, "licence": LICENCE}
        path = self.dir / "split.json"
        if path.exists():
            stored = json.loads(path.read_text())
            if {k: v for k, v in stored.items() if k != "licence"} != result:
                raise AssertionError(f"{path} differs from the pre-registered procedure; refusing to continue")
            if stored.get("licence") != LICENCE:
                path.write_text(json.dumps(labelled, indent=1))
        else:
            path.write_text(json.dumps(labelled, indent=1))
        return labelled


def _parse_survey(raw: str | None) -> dict | None:
    if raw is None or raw.strip() in ("", "{}", "null"):
        return None
    d = json.loads(raw)
    return d or None


@lru_cache(maxsize=8)
def _cached(dir_str: str) -> OperaData:
    return OperaData(Path(dir_str))


def _data(data_dir: str | Path | None) -> OperaData:
    return _cached(str(Path(data_dir) if data_dir else default_data_dir()))


def users(data_dir=None): return _data(data_dir).users()
def sessions(data_dir=None): return _data(data_dir).sessions()
def steps(session_id, *, columns=None, data_dir=None): return _data(data_dir).steps(session_id, columns=columns)
def session_outcome(session_id, data_dir=None): return _data(data_dir).session_outcome(session_id)
def split(data_dir=None, **kw): return _data(data_dir).split(**kw)
