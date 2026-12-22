"""OPeRA replay harness and Test 1 scorer (micro-phase 5.4). Runbook: docs/test1.md. Rules: docs/PREREGISTRATION.md
section 3 and amendments A1-A4.

OPeRA is research-only data. Nothing written from here holds page content: a result row has ids, types and numbers.

    build_sample(split)      the pre-registered sample (<= 20 uniform steps per user + every leave / purchase step)
    replay_step(entry, ...)  one teacher-forced prediction -> one result row
    run_replay(sample, ...)  many steps, >= 16 calls in flight, resumable, stops on BudgetExceeded
    score_replay(...)        every number section 3 / A3 / A4 ask for, plus the decision rule with its inputs
    render_markdown(score)   the report, with the mandatory label

SAMPLE ENTRY  {"key": "<session>:<row index>", "session_id", "index", "user_id", "true": <type>, "prev": <type|None>,
"tags": ["uniform" and/or "rare"]}. ``prev`` is the previous mapped step's true type in the session (for B2 and B3).

RESULT ROW (``baselines.blank_row``): key, session_id, index, user_id, tags, true, pred (a type, or None when the
output was invalid: counted wrong, never excluded), pred_target, matchable (the true step's target resolves to a
listed element; None for scroll / back / leave), matched (type and target both right; None unless matchable),
invalid, error (the exception class name), token counts, latency_s, usd, truncated (the 8,000-token cap cut the page),
prompt_commit.

TEACHER FORCING (A3, section 3). Persona from the user's survey (none when the survey is empty), the true history
(``opera_actions.history_items``), the true step's page through the reader at the 8,000-token cap, no previous state,
``step_schema`` with ``can_go_back`` = "the step is not the session's first recorded row" (``index`` > 0; a
page load or an earlier click may have given the browser a history, and OPeRA rows that are not our actions, such as
page loads and tab switches, are not in ``history``), greedy decoding, max_tokens 700. History lines show a
scroll as ``scroll_to page "<direction> <pixels>px"`` (the recorded detail), an unnamed click as ``click unnamed <kind of
element>``, a search without a recorded term with no ``= ""``; everything else as the mapping doc says.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from ecosim.cognition.mental_state import StepOutputError
from ecosim.cognition.prompts import HistoryItem as PromptItem
from ecosim.cognition.prompts import build_messages, parse_step, step_schema
from ecosim.evaluation import baselines as _bl
from ecosim.evaluation import stats as _st
from ecosim.evaluation.baselines import CLASSES, blank_row
from ecosim.infrastructure.llm_client import LLMOutputError
from ecosim.infrastructure.spend import BudgetExceeded, Prices
from ecosim.profile import opera_adapter as _adapter
from ecosim.profile import opera_loader as _loader
from ecosim.profile.opera_actions import history_items, map_rows, mapped_steps, predicted_type, unnamed_phrase
from ecosim.profile.profile_sampler import from_survey

LABEL = "OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history"
LICENCE = _loader.LICENCE
SAMPLE_SEED = 20261222
UNIFORM_PER_USER = 20
RARE_TYPES = ("leave", "click_purchase", "back")  # A5: `back` joins the rare set (5 sampled steps carried 1/6 of macro recall)
TARGET_TYPES = ("click_other", "click_purchase", "search")  # true steps that name an element
MAX_TOKENS = 700
DECODE_SEED = SAMPLE_SEED
PURCHASE_CEILING = 0.119  # A4: share of true purchase clicks with no element in the observation
INTERVAL_NOTE = "95% nominal; about 91% coverage in simulation (A3)"
_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
_LIGHT = ("action_type", "navigation_type", "click_type", "semantic_id", "target", "input_text")
A4_TEST = {"pool": 21565, "rare": 561 + 131, "uniform_max": 880}  # 561 leave + purchase (A4) + 131 back (A5)


# =============================================================================================== sample


def _key(session_id: str, index: int) -> str:
    return f"{session_id}:{index}"


def user_pool(user_id: str, session_ids: Sequence[str], data_dir=None) -> list[dict]:
    """All mapped steps of one user (sessions in id order, steps in recorded order), light columns only (no page)."""
    out: list[dict] = []
    for sid in sorted(session_ids):
        rows = _loader.steps(sid, columns=_LIGHT, data_dir=data_dir)
        steps, _ = map_rows(rows, _loader.session_outcome(sid, data_dir), session_id=sid)
        prev = None
        for s in steps:
            out.append({"key": _key(sid, s.index), "session_id": sid, "index": s.index, "user_id": user_id,
                        "true": s.truth, "prev": prev})
            prev = s.truth
    return out


def _sessions_by_user(data_dir) -> dict[str, list[str]]:
    by: dict[str, list[str]] = {}
    for s in _loader.sessions(data_dir):
        by.setdefault(s["user_id"], []).append(s["session_id"])
    return by


def _sample_for(pool: list[dict], user_id: str, seed: int) -> list[dict]:
    rng = random.Random(f"{seed}|{user_id}")
    chosen = set(rng.sample(range(len(pool)), min(UNIFORM_PER_USER, len(pool))))
    out = []
    for i, e in enumerate(pool):
        tags = (["rare"] if e["true"] in RARE_TYPES else []) + (["uniform"] if i in chosen else [])
        if tags:
            out.append({**e, "tags": sorted(tags)})
    return out


def _counts(entries: list[dict], pool_n: int, users: int, pool_types: dict | None = None) -> dict:
    u = sum("uniform" in e["tags"] for e in entries)
    r = sum("rare" in e["tags"] for e in entries)
    return {"users": users, "pool": pool_n, "pool_by_type": pool_types or {}, "uniform": u, "rare": r,
            "both": sum(len(e["tags"]) == 2 for e in entries), "total": len(entries),
            "by_type": dict(Counter(e["true"] for e in entries))}


def build_sample(split: dict, seed: int = SAMPLE_SEED, *, data_dir=None, write: bool = True, check: bool = True) -> dict:
    """The pre-registered Test 1 sample for the test users, and the same procedure for the tuning users.

    <= 20 uniformly random mapped steps per user (all if fewer), plus every ``leave``, ``click_purchase`` and ``back`` step,
    de-duplicated and tagged. Deterministic given ``split``. Also stores the baselines' fit (tuning users' whole step
    pool). Written to ``<data_dir>/test1_sample.json`` (local, labelled, hashed). With 44 test users the A4 counts are
    asserted (pool 21,565; rare 692 = 249 leave + 312 purchase + 131 back; uniform <= 880)."""
    d = Path(data_dir) if data_dir else _loader.default_data_dir()
    by_user = _sessions_by_user(data_dir)
    result: dict[str, Any] = {"licence": LICENCE, "label": LABEL, "seed": seed, "split_hash": split["hash"]}
    counts = {}
    for name in ("test", "tuning"):
        entries, pool_n, seqs, pool_types = [], 0, [], Counter()
        for uid in split[name]:
            pool = user_pool(uid, by_user.get(uid, []), data_dir)
            pool_n += len(pool)
            pool_types.update(e["true"] for e in pool)
            entries += _sample_for(pool, uid, seed)
            if name == "tuning":
                cur: dict[str, list[str]] = {}
                for e in pool:
                    cur.setdefault(e["session_id"], []).append(e["true"])
                seqs += list(cur.values())
        result[name] = entries
        counts[name] = _counts(entries, pool_n, len(split[name]), dict(pool_types))
        if name == "tuning":
            result["baseline_fit"] = _bl.fit(seqs).to_dict()
    result["counts"] = counts
    if check and counts["test"]["users"] == 44:
        t = counts["test"]
        assert t["pool"] == A4_TEST["pool"], f"A4 says a test pool of {A4_TEST['pool']}, got {t['pool']}"
        assert t["rare"] == A4_TEST["rare"], f"A4 says {A4_TEST['rare']} rare steps, got {t['rare']}"
        assert t["uniform"] <= A4_TEST["uniform_max"], f"A4 says <= {A4_TEST['uniform_max']} uniform, got {t['uniform']}"
    body = json.dumps({"test": result["test"], "tuning": result["tuning"]}, sort_keys=True)
    result["hash"] = hashlib.sha256(body.encode()).hexdigest()
    if write:
        (d / "test1_sample.json").write_text(json.dumps(result))
    return result


def load_sample(data_dir=None) -> dict:
    p = (Path(data_dir) if data_dir else _loader.default_data_dir()) / "test1_sample.json"
    s = json.loads(p.read_text())
    body = json.dumps({"test": s["test"], "tuning": s["tuning"]}, sort_keys=True)
    if hashlib.sha256(body.encode()).hexdigest() != s["hash"]:
        raise AssertionError(f"{p} does not match its own hash")
    return s


# =============================================================================================== one step


_UNSET: Any = object()


@dataclass
class Prepared:
    entry: dict
    messages: list
    schema: dict
    obs: Any
    match_ids: list | None  # element ids that count as the true target; None when the step has no target to match
    truncated: bool


def _survey_map(data_dir=None) -> dict:
    return {u["user_id"]: u["survey"] for u in _loader.users(data_dir)}


def _persona(survey, user_id):
    if not survey:
        return None
    try:
        return from_survey(survey, user_id=user_id)
    except ValueError:
        return None


def _prompt_history(items) -> list[PromptItem]:
    """History lines: a scroll reads ``scroll_to page "down 300px"``; a click with no recorded name says what kind of
    element it was (``click unnamed product option``); a search with no recorded term shows none (no ``= ""``)."""
    out = []
    for h in items:
        name, role = h.name or None, h.role or None
        if h.kind == "scroll":
            d = h.detail or {}
            name = f"{d.get('direction', 'down')} {d.get('pixels', 0)}px"
        elif h.action.type == "click" and not name:
            role = unnamed_phrase(h.kind)
        out.append(PromptItem(action=h.action, target_role=role, target_name=name))
    return out


def prepare_step(entry: dict, mapped, history, persona, variant: str) -> Prepared:
    obs = _adapter.observation(mapped.row)
    ids = None
    if entry["true"] in TARGET_TYPES:
        ids = list(_adapter.matching_ids(mapped.row, obs))
    msgs = build_messages(obs, persona, _prompt_history(history), None, variant=variant)
    return Prepared(entry, msgs, step_schema(obs, can_go_back=entry["index"] > 0), obs, ids, bool(obs.truncated))


def call_step(p: Prepared, *, llm, model: str, variant: str, meter=None, allocation: str | None = None,
              prompt_commit: str | None = None) -> dict:
    """Ask the model; return the result row. Invalid output (bad JSON, bad action, a click on an element that is not
    on the page) is a row with ``pred`` None: wrong, never excluded. ``BudgetExceeded`` and transport failures
    (``LLMRequestError``) propagate: they are not outputs."""
    row = blank_row(p.entry)
    row["model"], row["variant"], row["prompt_commit"], row["truncated"] = model, variant, prompt_commit, p.truncated
    row["matchable"] = (bool(p.match_ids) if p.match_ids is not None else None)
    try:
        out, usage = llm.complete(p.messages, p.schema, max_tokens=MAX_TOKENS, temperature=0.0, name="step",
                                  meter=meter, allocation=allocation, seed=DECODE_SEED)
        row.update(prompt_tokens=usage.prompt_tokens, cached_tokens=usage.cached_tokens,
                   completion_tokens=usage.completion_tokens, latency_s=round(usage.latency_s, 3))
        row["usd"] = (meter.prices if meter is not None else Prices.from_env()).cost(usage)
        _, action = parse_step(out)
        row["pred"] = predicted_type(action, p.obs)
        row["pred_target"] = action.target
    except (LLMOutputError, StepOutputError, ValueError) as e:
        row["invalid"], row["error"], row["pred"], row["pred_target"] = True, type(e).__name__, None, None
    if row["matchable"]:
        row["matched"] = bool(not row["invalid"] and row["pred"] == row["true"] and row["pred_target"] in p.match_ids)
    return row


def replay_step(entry: dict, *, llm, model: str, variant: str, meter=None, allocation: str | None = None,
                prompt_commit: str | None = None, mapped=None, history=_UNSET, persona=_UNSET, data_dir=None) -> dict:
    """One teacher-forced prediction for one sample entry (see the module doc). ``mapped``, ``history`` and
    ``persona`` can be passed when the caller already has them (``run_replay`` does)."""
    if mapped is None:
        mapped = next(s for s in mapped_steps(entry["session_id"], data_dir=data_dir) if s.index == entry["index"])
    if history is _UNSET:
        history = history_items(entry["session_id"], entry["index"], data_dir=data_dir)
    if persona is _UNSET:
        persona = _persona(_survey_map(data_dir).get(entry["user_id"]), entry["user_id"]) if variant == "full" else None
    return call_step(prepare_step(entry, mapped, history, persona, variant), llm=llm, model=model, variant=variant,
                     meter=meter, allocation=allocation, prompt_commit=prompt_commit)


# =============================================================================================== many steps


def load_rows(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # a torn last line from a crash: that step is simply not done
    return rows


def _append(path: Path, obj: dict) -> None:
    line = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
    with open(path.with_name(path.name + ".lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
            fcntl.flock(lk, fcntl.LOCK_UN)


def default_out_path(model: str, variant: str, root="results/test1") -> Path:
    return Path(root) / f"{model.replace('/', '_')}-{variant}.jsonl"


def run_replay(sample: Sequence[dict], *, llm, model: str, variant: str, out_path, concurrency: int = 32, meter=None,
               allocation: str | None = None, prompt_commit: str | None = None, data_dir=None,
               allow_low_concurrency: bool = False, max_consecutive_failures: int = 20, gpu_type: str | None = None,
               gpu_usd_per_second: float | None = None, sample_hash: str | None = None) -> dict:
    """Replay ``sample`` entries, appending one JSON line per step to ``out_path``.

    Refuses to start without ``prompt_commit`` (a git hash; the lead records it in the pre-registration section 9
    first) and, unless ``allow_low_concurrency``, with ``concurrency`` < 16 (A2). Resumes: step keys already in
    ``out_path`` are skipped. Stops cleanly on ``BudgetExceeded`` or after ``max_consecutive_failures`` transport
    failures; returns {"total", "done_before", "written", "failed", "remaining", "stopped", "failures"}. Every start is
    logged to ``<out_path>.log.jsonl``. The run's wall seconds, steps and mean calls in flight accumulate in the
    sidecar ``<out_path stem>.meta.json`` (with the GPU type and $/GPU-second the caller passes): ``score_replay``
    turns them into the measured $/step of decision rule 4. Resuming under a different prompt commit or sample is
    refused."""
    if not prompt_commit or not _COMMIT.match(prompt_commit):
        raise ValueError("pass --prompt-commit: the git hash of the frozen prompt (7-40 hex digits)")
    if concurrency < 16 and not allow_low_concurrency:
        raise ValueError("A2: keep at least 16 calls in flight (concurrency >= 16)")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_name(out.name + ".log.jsonl")
    meta_path = out.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if meta and (meta.get("prompt_commit") != prompt_commit or meta.get("sample_hash") != sample_hash):
        raise ValueError(f"{meta_path} was written under another prompt commit or sample: prompts and settings are "
                         "frozen for a run. Start a new output file (move the old one aside).")
    done = {r["key"] for r in load_rows(out)}
    todo = [e for e in sample if e["key"] not in done]
    _append(log, {"event": "resume" if done else "start", "t": time.time(), "prompt_commit": prompt_commit,
                  "model": model, "variant": variant, "allocation": allocation, "total": len(sample),
                  "done": len(done), "todo": len(todo), "concurrency": concurrency, "licence": LICENCE})
    state = {"written": 0, "failed": 0, "consec": 0, "stopped": None, "failures": []}
    fl = {"cur": 0, "t": time.monotonic(), "area": 0.0}

    def flight(delta: int) -> None:  # time-weighted calls in flight (event loop thread only)
        now = time.monotonic()
        fl["area"] += fl["cur"] * (now - fl["t"])
        fl["t"], fl["cur"] = now, fl["cur"] + delta

    t_start = time.monotonic()
    surveys = _survey_map(data_dir) if variant == "full" and todo else {}
    by_session: dict[str, list[dict]] = {}
    for e in todo:
        by_session.setdefault(e["session_id"], []).append(e)

    def prep_session(sid: str, entries: list[dict]) -> list[Prepared]:
        mapped = {s.index: s for s in mapped_steps(sid, data_dir=data_dir)}
        persona = _persona(surveys.get(entries[0]["user_id"]), entries[0]["user_id"]) if variant == "full" else None
        hist = {e["index"]: history_items(sid, e["index"], data_dir=data_dir) for e in entries}  # back to back: cached
        return [prepare_step(e, mapped[e["index"]], hist[e["index"]], persona, variant) for e in entries]

    async def main():
        loop = asyncio.get_running_loop()
        prep_pool, call_pool = ThreadPoolExecutor(4), ThreadPoolExecutor(concurrency)
        q: asyncio.Queue = asyncio.Queue(maxsize=concurrency * 2)
        stop = asyncio.Event()

        async def producer():
            try:
                for sid, entries in by_session.items():
                    if stop.is_set():
                        break
                    try:
                        items = await loop.run_in_executor(prep_pool, prep_session, sid, entries)
                    except Exception as e:  # a session that cannot be prepared: its steps stay undone
                        state["failed"] += len(entries)
                        state["failures"].append(f"prepare {sid}: {type(e).__name__}")
                        continue
                    for it in items:
                        if stop.is_set():
                            break
                        await q.put(it)
            finally:
                for _ in range(concurrency):
                    await q.put(None)

        async def consumer():
            while True:
                it = await q.get()
                if it is None:
                    return
                if stop.is_set():
                    continue
                flight(+1)
                try:
                    row = await loop.run_in_executor(call_pool, lambda: call_step(
                        it, llm=llm, model=model, variant=variant, meter=meter, allocation=allocation,
                        prompt_commit=prompt_commit))
                    await loop.run_in_executor(call_pool, _append, out, row)
                    state["written"] += 1
                    state["consec"] = 0
                except BudgetExceeded as e:
                    state["stopped"] = f"budget: {e}"
                    stop.set()
                except Exception as e:  # transport failure or a bug: the step stays undone, the run goes on
                    state["failed"] += 1
                    state["consec"] += 1
                    state["failures"].append(f"{it.entry['key']}: {type(e).__name__}")
                    if state["consec"] >= max_consecutive_failures:
                        state["stopped"] = state["stopped"] or "infrastructure: too many consecutive failures"
                        stop.set()
                finally:
                    flight(-1)

        try:
            await asyncio.gather(producer(), *(consumer() for _ in range(concurrency)))
        finally:
            prep_pool.shutdown(wait=False)
            call_pool.shutdown(wait=True)

    asyncio.run(main())
    wall = time.monotonic() - t_start
    run = {"t": time.time(), "wall_seconds": wall, "steps": state["written"],
           "mean_in_flight": fl["area"] / wall if wall > 0 else 0.0, "concurrency": concurrency,
           "stopped": state["stopped"]}
    runs = (meta["runs"] if meta else []) + [run]
    tw = sum(r["wall_seconds"] for r in runs)
    new_meta = {"licence": LICENCE, "model": model, "variant": variant, "prompt_commit": prompt_commit,
                "sample_hash": sample_hash, "gpu_type": gpu_type, "gpu_usd_per_second": gpu_usd_per_second,
                "wall_seconds": tw, "steps": sum(r["steps"] for r in runs),
                "mean_in_flight": (sum(r["mean_in_flight"] * r["wall_seconds"] for r in runs) / tw) if tw else 0.0,
                "runs": runs}
    tmp = meta_path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(new_meta, indent=1))
    os.replace(tmp, meta_path)
    summary = {"total": len(sample), "done_before": len(done), "written": state["written"], "failed": state["failed"],
               "remaining": len(todo) - state["written"], "stopped": state["stopped"],
               "failures": state["failures"][:20]}
    _append(log, {"event": "end", "t": time.time(), **{k: v for k, v in summary.items() if k != "failures"}})
    return summary


# =============================================================================================== scoring


def _align(preds: dict[str, list[dict]]):
    """Keys present in every predictor, per-user order. Returns (users: {uid: [key]}, by: {name: {key: row}}, dropped)."""
    by = {n: {r["key"]: r for r in rows} for n, rows in preds.items()}
    common = set.intersection(*(set(d) for d in by.values())) if by else set()
    dropped = max((len(d) for d in by.values()), default=0) - len(common)
    ref = next(iter(by.values()), {})
    users: dict[str, list[str]] = {}
    for k in sorted(common):
        users.setdefault(ref[k]["user_id"], []).append(k)
    return users, by, dropped


def _macro_from(items: Sequence) -> float:
    """Macro recall from per-user (hits, support) vectors over the merged classes: the same definition as
    ``stats.macro_recall`` (classes with no true steps are left out), computed from counts so bootstraps are fast."""
    k = len(items[0][0]) if items else 0
    hit, sup = [0] * k, [0] * k
    for h, s in items:
        for i in range(k):
            hit[i] += h[i]
            sup[i] += s[i]
    rec = [hit[i] / sup[i] for i in range(k) if sup[i]]
    return sum(rec) / len(rec) if rec else math.nan


def _user_items(rows_by_user: dict[str, list[dict]], users: Sequence[str], mapping: dict, merged: list[str]) -> list:
    idx = {m: i for i, m in enumerate(merged)}
    out = []
    for u in users:
        hit, sup = [0] * len(merged), [0] * len(merged)
        for r in rows_by_user.get(u, []):
            mt = mapping[r["true"]]
            sup[idx[mt]] += 1
            if mapping.get(r["pred"]) == mt:
                hit[idx[mt]] += 1
        out.append((tuple(hit), tuple(sup)))
    return out


def _acc_stat(items):
    n = sum(i[1] for i in items)
    return sum(i[0] for i in items) / n if n else math.nan


def _prf(rows: list[dict], positive: str) -> dict:
    uni = [r for r in rows if "uniform" in r["tags"]]
    prec = _st.precision_recall_f1([r["true"] for r in uni], [r["pred"] for r in uni], positive).precision
    rec = _st.precision_recall_f1([r["true"] for r in rows], [r["pred"] for r in rows], positive).recall
    return {"precision_uniform": prec, "recall_all": rec, "f1": (2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
            "n_true_all": sum(r["true"] == positive for r in rows),
            "n_predicted_uniform": sum(r["pred"] == positive for r in uni)}


def _exact(rows: list[dict]) -> dict:
    elig = [r for r in rows if r["true"] in TARGET_TYPES]
    known = [r for r in elig if r["matchable"] is not None]
    if not known:
        return {"available": False}
    mt = [r for r in known if r["matchable"]]
    by = {}
    for t in TARGET_TYPES:
        e = [r for r in known if r["true"] == t]
        m = [r for r in e if r["matchable"]]
        by[t] = {"eligible": len(e), "matchable": len(m), "share": len(m) / len(e) if e else math.nan,
                 "exact": sum(bool(r["matched"]) for r in m) / len(m) if m else math.nan}
    return {"available": True, "eligible": len(known), "matchable": len(mt), "matchable_share": len(mt) / len(known),
            "exact_match": sum(bool(r["matched"]) for r in mt) / len(mt) if mt else math.nan, "by_type": by}


def _quartiles(vals: list[float]) -> dict:
    v = sorted(x for x in vals if x == x)
    if not v:
        return {}
    q = statistics.quantiles(v, n=4) if len(v) >= 2 else [v[0]] * 3
    return {"min": v[0], "q1": q[0], "median": q[1], "q3": q[2], "max": v[-1], "n_users": len(v)}


def _predictor_metrics(name, rows_by_key, users, mapping, merged, n_boot, seed) -> dict:
    ukeys = {u: ks for u, ks in users.items()}
    rows_u = {u: [rows_by_key[k] for k in ks] for u, ks in ukeys.items()}
    names = sorted(rows_u)
    allrows = [r for u in names for r in rows_u[u]]
    uni = [r for r in allrows if "uniform" in r["tags"]]
    items = _user_items(rows_u, names, mapping, merged)
    macro = _macro_from(items)
    mr = _st.macro_recall([r["true"] for r in allrows], [r["pred"] for r in allrows], list(CLASSES), 20, mapping)
    iv = _st.cluster_bootstrap_bca(items, _macro_from, level=0.95, n=n_boot, seed=seed)
    acc_items = [(sum(r["pred"] == r["true"] for r in rows_u[u] if "uniform" in r["tags"]),
                  sum("uniform" in r["tags"] for r in rows_u[u])) for u in names]
    aiv = _st.cluster_bootstrap_bca(acc_items, _acc_stat, level=0.95, n=n_boot, seed=seed + 1)
    per_user_acc = [(h / n) for h, n in acc_items if n]
    n = len(allrows)
    return {
        "name": name, "n_steps": n, "n_uniform": len(uni), "n_users": len(names),
        "macro_recall": macro, "macro_recall_check": mr.value, "macro_recall_ci95": (iv.lower, iv.upper),
        "recall_by_class": {c: {"recall": mr.recall.get(c, math.nan), "support": mr.support.get(c, 0)} for c in merged},
        "merged_classes": merged,
        "uniform_accuracy": _acc_stat(acc_items), "uniform_accuracy_ci95": (aiv.lower, aiv.upper),
        "per_user_uniform_accuracy": _quartiles(per_user_acc),
        "leave": _prf(allrows, "leave"), "click_purchase": _prf(allrows, "click_purchase"),
        "exact": _exact(allrows),
        "invalid_rate": sum(bool(r["invalid"]) for r in allrows) / n if n else math.nan,
        "usd_per_step": sum(r["usd"] for r in allrows) / n if n else math.nan,
        "seconds_per_step": sum(r["latency_s"] for r in allrows) / n if n else math.nan,
        "truncated_share": (sum(bool(r["truncated"]) for r in allrows if r["truncated"] is not None)
                            / max(1, sum(r["truncated"] is not None for r in allrows))),
        "_items": items, "_names": names,
    }


def _compare(items_a, items_b, n_perm, seed, alternative="greater") -> dict:
    est = _macro_from(items_a) - _macro_from(items_b)
    p = _st.paired_swap_permutation_test(list(zip(items_a, items_b)), lambda a, b: _macro_from(a) - _macro_from(b),
                                         n=n_perm, seed=seed, alternative=alternative)
    return {"estimate": est, "p": p}


def score_replay(rows_by_model: dict[str, list[dict]], baselines: dict[str, list[dict]], *, n_boot: int = 10000,
                 n_perm: int = 10000, seed: int = SAMPLE_SEED, alpha: float = 0.05, margin: float = 0.03,
                 decision_level: float = 0.975, merge_counts: dict | None = None,
                 meta_by_model: dict[str, dict] | None = None) -> dict:
    """Score every predictor on the steps they all have, and apply the section 3 decision rule (with A3's levels).

    ``rows_by_model``: LLM replay rows keyed by model name. ``baselines``: B0-B3 rows (``baselines.baseline_rows``) and,
    when it has been run, ``"B4"`` (the picked model with variant ``no_persona``). Macro recall is over the six
    classes, pooled over uniform plus rare steps; intervals are cluster-BCa over users; model comparisons are the
    paired-swap permutation test; the decision rule uses a one-sided ``decision_level`` BCa bound (A3: 97.5%).

    ``meta_by_model`` is each model's run sidecar (``run_replay``). Rule 4's cost is the measured GPU cost per step,
    ``gpu_usd_per_second x wall_seconds / steps``; it is refused (and reported) for a model with no sidecar, no GPU
    rate, or a mean in-flight below 16 (A2). The token-price $/step stays as a secondary column.

    ``merge_counts`` ({type: true steps}) decides the rare-type merge (fewer than 20 -> ``other``). A4 reports it on
    the whole test step pool (no class under 20); the sample itself has fewer ``back`` steps. Pass the pool counts
    (``sample["counts"]["test"]["pool_by_type"]``) to follow A4; default: the scored steps' own counts."""
    allp = {**rows_by_model, **baselines}
    users, by, dropped = _align(allp)
    truth = [by[next(iter(by))][k]["true"] for ks in users.values() for k in ks] if by else []
    basis = [c for c, n in merge_counts.items() for _ in range(n)] if merge_counts else truth
    mapping, merged = _st.merge_rare_labels(basis, list(CLASSES), 20)
    met = {n: _predictor_metrics(n, by[n], users, mapping, merged, n_boot, seed) for n in allp}
    out: dict[str, Any] = {"label": LABEL, "licence": LICENCE, "n_steps": len(truth), "n_users": len(users),
                           "dropped_unaligned": dropped, "merged_classes": merged, "mapping": mapping,
                           "merge_basis": "pool counts" if merge_counts else "scored steps",
                           "models": list(rows_by_model), "baselines": list(baselines),
                           "prompt_commits": sorted({r.get("prompt_commit") for rows in rows_by_model.values()
                                                     for r in rows if r.get("prompt_commit")}),
                           "predictors": {n: {k: v for k, v in m.items() if not k.startswith("_")}
                                          for n, m in met.items()}}
    gpu = {m: gpu_cost(meta_by_model.get((m)) if meta_by_model else None) for m in rows_by_model}
    for m in rows_by_model:
        out["predictors"][m]["gpu_usd_per_step"] = gpu[m]["usd_per_step"]
        out["predictors"][m]["mean_in_flight"] = gpu[m]["mean_in_flight"]
    out["decision"] = _decide(list(rows_by_model), met, baselines, n_boot, n_perm, seed, alpha, margin, decision_level,
                              gpu)
    return out


def gpu_cost(meta: dict | None) -> dict:
    """{"usd_per_step", "mean_in_flight", "problem"} from a run sidecar. ``usd_per_step`` is None (and ``problem``
    says why) when the sidecar is missing or incomplete, or the run kept fewer than 16 calls in flight on average."""
    if not meta:
        return {"usd_per_step": None, "mean_in_flight": None, "problem": "no run sidecar (.meta.json)"}
    flight = meta.get("mean_in_flight")
    rate, wall, steps = meta.get("gpu_usd_per_second"), meta.get("wall_seconds"), meta.get("steps")
    if rate is None or not wall or not steps:
        return {"usd_per_step": None, "mean_in_flight": flight, "problem": "sidecar lacks the GPU rate, wall time or steps"}
    if flight is None or flight < 16:
        return {"usd_per_step": None, "mean_in_flight": flight,
                "problem": f"mean calls in flight {flight if flight is None else round(flight, 1)} is below 16 (A2)"}
    return {"usd_per_step": rate * wall / steps, "mean_in_flight": flight, "problem": None}


def _decide(models, met, baselines, n_boot, n_perm, seed, alpha, margin, level, gpu) -> dict:
    d: dict[str, Any] = {"alpha": alpha, "margin": margin, "level": level, "steps": []}
    if not models:
        d["result"] = "no model rows given"
        return d
    if "B1" not in baselines or "B3" not in baselines:
        raise ValueError("the decision rule needs baselines B1 and B3")
    tests = []
    for m in models:
        for b in ("B1", "B3"):
            c = _compare(met[m]["_items"], met[b]["_items"], n_perm, seed)
            tests.append({"model": m, "vs": b, **c})
    rej = _st.holm([t["p"] for t in tests], alpha)
    for t, r in zip(tests, rej):
        t["holm_reject"] = bool(r)
    usable = [m for m in models if all(t["holm_reject"] for t in tests if t["model"] == m)]
    d["usable_tests"], d["usable"] = tests, usable
    d["steps"].append(f"1 usable: beat B1 and B3 on macro recall, Holm over {len(tests)} tests at alpha {alpha}: "
                      f"{usable or 'none'}")
    d["macro_recall"] = {m: met[m]["macro_recall"] for m in models}
    d["usd_per_step"] = {m: gpu[m]["usd_per_step"] for m in models}
    d["token_usd_per_step"] = {m: met[m]["usd_per_step"] for m in models}
    if not usable:
        d["result"] = "stop and report: no model is usable"
        return d
    cost = lambda m: gpu[m]["usd_per_step"] if gpu[m]["usd_per_step"] is not None else met[m]["usd_per_step"]
    best = max(usable, key=lambda m: (round(met[m]["macro_recall"], 12), -cost(m)))
    d["best"] = best
    d["steps"].append(f"2 best: {best} (highest macro recall among usable; a tie goes to the cheaper)")
    ni = {}
    for m in usable:
        if m == best:
            ni[m] = {"noninferior": True, "note": "best is always eligible"}
            continue
        r = _st.noninferior(met[m]["_items"], met[best]["_items"], _macro_from, margin=margin, level=level,
                            n=n_boot, seed=seed)
        ni[m] = {"noninferior": bool(r.noninferior), "lower_bound": r.lower_bound, "estimate": r.estimate}
    d["noninferiority"] = ni
    eligible = [m for m in usable if ni[m]["noninferior"]]
    d["eligible"] = eligible
    d["steps"].append(f"3 eligible: lower {level:.1%} one-sided BCa bound of (model - best) above -{margin:.0%}: "
                      f"{eligible}")
    problems = {m: gpu[m]["problem"] for m in eligible if gpu[m]["problem"]}
    if problems:
        d["pick"] = None
        d["cost_problems"] = problems
        d["steps"].append("4 pick: NOT applied, no valid measured cost: "
                          + "; ".join(f"{m}: {p}" for m, p in problems.items()))
        d["steps"].append("5 persona check: pending (no pick)")
        d["persona_check"] = None
        d["result"] = f"rules 1-3 done (eligible: {eligible}); rule 4 not applied: no valid measured cost"
        return d
    pick = min(eligible, key=lambda m: (gpu[m]["usd_per_step"], -met[m]["macro_recall"]))
    d["pick"] = pick
    d["steps"].append(f"4 pick: cheapest eligible by measured GPU $/step: {pick}")
    if "B4" in baselines:
        c = _compare(met[pick]["_items"], met["B4"]["_items"], n_perm, seed)
        c["keep_persona"] = bool(c["p"] < alpha)
        d["persona_check"] = c
        d["steps"].append(f"5 persona check: {pick} vs B4 (no persona), p={c['p']:.4f}: "
                          + ("persona kept" if c["keep_persona"] else "personas did not help on OPeRA"))
    else:
        d["persona_check"] = None
        d["steps"].append("5 persona check: pending (no B4 rows: replay the pick with variant no_persona)")
    d["result"] = f"pick {pick}"
    return d


# =============================================================================================== report


def _f(x, pct=True, nd=1):
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def _usd(x):
    return "n/a" if x is None or x != x else f"${x:.5f}"


def render_markdown(score: dict, title: str = "Test 1 report") -> str:
    P = score["predictors"]
    names = score["models"] + score["baselines"]
    L = [f"# {title}", "", f"**{score['label']}**", "",
         f"Licence: {score['licence']}", "",
         f"Steps scored: {score['n_steps']} (uniform sample plus rare set), {score['n_users']} users; "
         f"{score['dropped_unaligned']} steps dropped because a predictor lacked them. No previous state is given to the "
         "model (each step is predicted independently under the true history). One greedy prediction per step. "
         "Invalid output counts as wrong. Intervals: " + INTERVAL_NOTE + ".",
         f"Prompt commit(s): {', '.join(score['prompt_commits']) or 'n/a (baselines only)'}", "",
         "## Primary: macro recall over six classes", "",
         "| Predictor | Macro recall | 95% CI | Uniform accuracy | 95% CI | Invalid | GPU $/step (rule 4) | token-price $/step | mean in flight | s/step |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        p = P[n]
        L.append(f"| {n} | {_f(p['macro_recall'])} | {_f(p['macro_recall_ci95'][0])} to {_f(p['macro_recall_ci95'][1])} | "
                 f"{_f(p['uniform_accuracy'])} | {_f(p['uniform_accuracy_ci95'][0])} to {_f(p['uniform_accuracy_ci95'][1])} | "
                 f"{_f(p['invalid_rate'])} | {_usd(p.get('gpu_usd_per_step'))} | {_usd(p['usd_per_step'])} | "
                 f"{_f(p.get('mean_in_flight'), False, 1)} | {_f(p['seconds_per_step'], False, 2)} |")
    thin = [f"{c} (n={v['support']})" for c, v in P[names[0]]["recall_by_class"].items() if v["support"] < 20] if names else []
    L += ["", f"Merged into `other` (fewer than 20 true steps, counted on the {score['merge_basis']}): "
          + (", ".join(c for c, m in score["mapping"].items() if m != c) or "none"),
          ("Classes with fewer than 20 scored steps (their recall is noisy): " + ", ".join(thin)) if thin else "", "",
          "## Per-class recall (uniform plus rare steps)", "",
          "| Predictor | " + " | ".join(f"{c} (n={P[names[0]]['recall_by_class'][c]['support']})" for c in score["merged_classes"]) + " |",
          "|---|" + "---|" * len(score["merged_classes"])] if names else []
    for n in names:
        L.append(f"| {n} | " + " | ".join(_f(P[n]["recall_by_class"][c]["recall"]) for c in score["merged_classes"]) + " |")
    L += ["", "## Leave and purchase (precision on the uniform sample only; recall on uniform plus rare)", "",
          "| Predictor | leave P | leave R | leave F1 | purchase P | purchase R | purchase F1 |", "|---|---|---|---|---|---|---|"]
    for n in names:
        a, b = P[n]["leave"], P[n]["click_purchase"]
        L.append(f"| {n} | {_f(a['precision_uniform'])} | {_f(a['recall_all'])} | {_f(a['f1'])} | "
                 f"{_f(b['precision_uniform'])} | {_f(b['recall_all'])} | {_f(b['f1'])} |")
    L += ["", f"Purchase recall ceiling: {_f(PURCHASE_CEILING)} of true purchase clicks have no element in the observation "
          "(A4), so no model can select them.", "",
          "## Exact match (type and target), on the matchable subset only (A3)", "",
          "Not comparable with other papers' figures. Matchable = the recorded target resolves to a listed element.", "",
          "| Predictor | Matchable share | Exact match | click_other (share / exact) | click_purchase | search |",
          "|---|---|---|---|---|---|"]
    for n in score["models"]:
        e = P[n]["exact"]
        if not e.get("available"):
            continue
        bt = e["by_type"]
        cell = lambda t: f"{_f(bt[t]['share'])} / {_f(bt[t]['exact'])}"
        L.append(f"| {n} | {_f(e['matchable_share'])} (n={e['matchable']} of {e['eligible']}) | {_f(e['exact_match'])} | "
                 f"{cell('click_other')} | {cell('click_purchase')} | {cell('search')} |")
    L += ["", "Share of steps whose page was cut by the 8,000-token cap: "
          + ", ".join(f"{n} {_f(P[n]['truncated_share'])}" for n in score["models"]), "",
          "Spread of per-user uniform accuracy (min / Q1 / median / Q3 / max): "
          + "; ".join(f"{n} " + " / ".join(_f(P[n]["per_user_uniform_accuracy"].get(k)) for k in ("min", "q1", "median", "q3", "max"))
                      for n in names)]
    d = score["decision"]
    L += ["", "## Decision rule (section 3 with A3: 97.5% one-sided level, 3-point margin)", ""]
    if "usable_tests" in d:
        L += ["| Model | vs | macro-recall difference | p (paired-swap permutation) | Holm reject |", "|---|---|---|---|---|"]
        L += [f"| {t['model']} | {t['vs']} | {_f(t['estimate'])} | {t['p']:.4f} | {t['holm_reject']} |" for t in d["usable_tests"]]
        L += [""]
    if "noninferiority" in d:
        L += ["| Model | non-inferior to best | lower bound of (model - best) | estimate |", "|---|---|---|---|"]
        L += [f"| {m} | {v['noninferior']} | {_f(v.get('lower_bound'))} | {_f(v.get('estimate'))} |"
              for m, v in d["noninferiority"].items()]
        L += [""]
    if d.get("usd_per_step"):
        L += ["Measured GPU $/step (wall seconds x GPU rate / steps): "
              + ", ".join(f"{m} {_usd(c)}" for m, c in d["usd_per_step"].items()), ""]
    L += [f"- {s}" for s in d["steps"]] + ["", f"**Result: {d['result']}**", ""]
    return "\n".join(L)
