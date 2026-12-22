"""OPeRA replay harness and Test 1 scorer (micro-phase 5.4). Runbook: docs/test1.md. Rules: docs/PREREGISTRATION.md
section 3 and amendments A1-A6.

OPeRA is research-only data. Nothing written from here holds page content: a result row has ids, types and numbers.

    build_sample(split)      the pre-registered sample (<= 20 uniform steps per user + every leave / purchase / back step)
    replay_step(entry, ...)  one teacher-forced prediction -> one result row
    run_replay(sample, ...)  prompts built first, then >= 16 calls in flight; resumable, stops on BudgetExceeded
    check_runs(...)          refuses to score a run that is incomplete, mixed, stopped or (as Test 1) a dev run
    score_replay(...)        every number section 3 / A3 / A4 ask for, plus the decision rule with its inputs
    render_markdown(score)   the report, with the mandatory label

SAMPLE ENTRY  {"key": "<session>:<row index>", "session_id", "index", "user_id", "true": <type>, "prev": <type|None>,
"tags": ["uniform" and/or "rare"]}. ``prev`` is the previous mapped step's true type in the session (for B2 and B3).

RESULT ROW (``baselines.blank_row``): key, session_id, index, user_id, tags, true, pred (a type, or None when the
output was invalid: counted wrong, never excluded), pred_target, matchable (the true step's target resolves to a
listed element; None for scroll / back / leave), matched (type and target both right; None unless matchable),
invalid, error (the exception class name), token counts, latency_s, usd, truncated (the 8,000-token cap cut the page),
prompt_commit, model, variant, attempts (replies received: 1), transport_retried (the same request was re-sent after
a timeout or a 5xx), transport_failed (the call still failed: counted wrong; the only kind of row a resume redoes),
served_model (the model id the server reported).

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
import contextlib
import fcntl
import hashlib
import json
import math
import os
import pickle
import random
import re
import resource
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

from ecosim.cognition.mental_state import StepOutputError
from ecosim.cognition.prompts import HistoryItem as PromptItem
from ecosim.cognition.prompts import PROMPT_VARIANTS, build_messages, parse_step, step_schema
from ecosim.evaluation import baselines as _bl
from ecosim.evaluation import stats as _st
from ecosim.evaluation.baselines import CLASSES, blank_row
from ecosim.infrastructure.llm_client import LLMDeadlineError, LLMOutputError, LLMRequestError
from ecosim.infrastructure.spend import BudgetExceeded, Prices
from ecosim.profile import opera_adapter as _adapter
from ecosim.profile import opera_loader as _loader
from ecosim.profile.opera_actions import history_items, map_rows, mapped_steps, predicted_type, unnamed_phrase
from ecosim.profile.profile_sampler import from_survey

LABEL = "OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history"
# Section 6's sentence says "51 Amazon shoppers"; A1 found 54 users in the files and keeps this label otherwise verbatim.
LABEL_NOTE = ("Label as in pre-registration section 6, with the user count as amended by A1 (54; section 6 says 51).")
LICENCE = _loader.LICENCE
SAMPLE_SEED = 20261222
UNIFORM_PER_USER = 20
RARE_TYPES = ("leave", "click_purchase", "back")  # A5: `back` joins the rare set (5 sampled steps carried 1/6 of macro recall)
TARGET_TYPES = ("click_other", "click_purchase", "search")  # true steps that name an element
MAX_TOKENS = 700
# The frozen replay prompt: one of ``prompts.PROMPT_VARIANTS`` (docs/prompt-dev.md). Test 1 (every non-dev run) uses
# this one only; prompt development sets it to the chosen candidate before the freeze.
PROMPT_VARIANT = "control"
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
        entries, pool_n, seqs, pool_types, fit_sessions = [], 0, [], Counter(), []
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
                fit_sessions += list(cur)
        result[name] = entries
        counts[name] = _counts(entries, pool_n, len(split[name]), dict(pool_types))
        if name == "tuning":
            result["baseline_fit"] = _bl.fit(seqs).to_dict()
            result["fit_users"] = sorted(split[name])  # the users the baselines were fit on (hashed, A6)
            result["fit_sessions"] = sorted(fit_sessions)  # and their sessions
    result["counts"] = counts
    if check and counts["test"]["users"] == 44:
        t = counts["test"]
        assert t["pool"] == A4_TEST["pool"], f"A4 says a test pool of {A4_TEST['pool']}, got {t['pool']}"
        assert t["rare"] == A4_TEST["rare"], f"A4 says {A4_TEST['rare']} rare steps, got {t['rare']}"
        assert t["uniform"] <= A4_TEST["uniform_max"], f"A4 says <= {A4_TEST['uniform_max']} uniform, got {t['uniform']}"
    result["hash"] = compute_sample_hash(result)
    if write:
        (d / "test1_sample.json").write_text(json.dumps(result))
    return result


def compute_sample_hash(s: dict) -> str:
    """SHA-256 over everything that decides what is scored and what the baselines predict: the test and tuning
    entries, the baselines' fit (counts, and the users and sessions they were fit on), the sample seed and the
    split's hash (A6)."""
    keys = ("test", "tuning", "baseline_fit", "fit_users", "fit_sessions", "seed", "split_hash")
    return hashlib.sha256(json.dumps({k: s[k] for k in keys}, sort_keys=True).encode()).hexdigest()


def limit_sample(entries: Sequence[dict], limit: int | None) -> list[dict]:
    """A tiny dev subset: ``limit`` steps drawn at random (seed 0), in sample order. ``None`` keeps everything."""
    if limit is None:
        return list(entries)
    pick = set(random.Random(0).sample(range(len(entries)), min(limit, len(entries))))
    return [e for i, e in enumerate(entries) if i in pick]


def load_sample(data_dir=None) -> dict:
    p = (Path(data_dir) if data_dir else _loader.default_data_dir()) / "test1_sample.json"
    s = json.loads(p.read_text())
    if "fit_sessions" not in s or "fit_users" not in s:
        raise AssertionError(f"{p} was built before the hash covered the baselines' fit, seed and split: "
                             "rebuild it with `ecosim_replay.py sample`")
    if compute_sample_hash(s) != s["hash"]:
        raise AssertionError(f"{p} does not match its own hash")
    return s


# =============================================================================================== one step


_UNSET: Any = object()


class _El(NamedTuple):
    id: str
    role: str
    name: str


@dataclass(frozen=True)
class LightObs:
    """The part of an observation a prediction needs after the prompt is built: the listed elements' id, role, name."""
    elements: tuple


@dataclass
class Prepared:
    entry: dict
    messages: list
    schema: dict
    obs: Any  # the page's Observation from ``prepare_step`` (callers such as ecosim/train/data.py validate against
    #           it); ``light()`` swaps it for a ``LightObs``, small and picklable, for worker processes and the files
    match_ids: list | None  # element ids that count as the true target; None when the step has no target to match
    truncated: bool
    prompt_variant: str = PROMPT_VARIANT

    def light(self) -> "Prepared":
        if isinstance(self.obs, LightObs):
            return self
        return dataclasses.replace(self, obs=LightObs(tuple(_El(e.id, e.role, e.name) for e in self.obs.elements)))


def _survey_map(data_dir=None) -> dict:
    return {u["user_id"]: u["survey"] for u in _loader.users(data_dir)}


def _persona(survey, user_id):
    if not survey:
        return None
    try:
        return from_survey(survey, user_id=user_id)
    except ValueError:
        return None


def survey_user_ids(data_dir=None) -> set[str]:
    """Users whose survey gives a persona (A1: the others are scored with "persona not available")."""
    return {u for u, sv in _survey_map(data_dir).items() if _persona(sv, u) is not None}


def _prompt_history(items) -> list[PromptItem]:
    """History lines: a scroll reads ``scroll_to page "down 300px"``; a click with no recorded name says what kind of
    element it was (``click unnamed product option``); a search with no recorded term shows none (no ``= ""``).
    A scroll also carries ``scroll_px`` (signed pixels, positive is down), which only the ``scroll_runs`` rendering
    reads (one line for a run of scrolls)."""
    out = []
    for h in items:
        name, role, px = h.name or None, h.role or None, None
        if h.kind == "scroll":
            d = h.detail or {}
            name = f"{d.get('direction', 'down')} {d.get('pixels', 0)}px"
            if "pixels" in d:
                px = -int(d["pixels"]) if d.get("direction") == "up" else int(d["pixels"])
        elif h.action.type == "click" and not name:
            role = unnamed_phrase(h.kind)
        out.append(PromptItem(action=h.action, target_role=role, target_name=name, scroll_px=px))
    return out


def prepare_step(entry: dict, mapped, history, persona, variant: str, prompt_variant=PROMPT_VARIANT):
    """The prepared prompt of one step. ``prompt_variant`` is one name (returns a ``Prepared``) or a sequence of names
    (returns {name: Prepared}): the page is converted once, which is the slow part, and only the messages differ.
    ``Prepared.obs`` is the full observation here; ``prepare_session`` keeps the light form."""
    obs = _adapter.observation(mapped.row)
    ids = None
    if entry["true"] in TARGET_TYPES:
        ids = list(_adapter.matching_ids(mapped.row, obs))
    items = _prompt_history(history)
    schema = step_schema(obs, can_go_back=entry["index"] > 0)
    names = [prompt_variant] if isinstance(prompt_variant, str) else list(prompt_variant)
    out = {n: Prepared(entry, build_messages(obs, persona, items, None, variant=variant, prompt_variant=n), schema,
                       obs, ids, bool(obs.truncated), n) for n in names}
    return out[prompt_variant] if isinstance(prompt_variant, str) else out


def call_step(p: Prepared, *, llm, model: str, variant: str, meter=None, allocation: str | None = None,
              prompt_commit: str | None = None) -> dict:
    """Ask the model once, greedily; return the result row. There is exactly one prediction per step: an invalid reply
    (bad JSON, bad action, a click on an element that is not on the page) is a row with ``pred`` None, wrong, never
    excluded, and is NOT retried (``content_retry=False``). The client resends the same request after a timeout or a
    5xx; a call that still fails in transport (``LLMRequestError`` / ``LLMDeadlineError``) is a row with
    ``transport_failed`` true, ``pred`` None: also wrong, and the only kind of row a resume tries again. ``attempts``
    is the number of replies (1), ``transport_retried`` whether a resend happened. ``BudgetExceeded`` propagates: it is
    not an output."""
    row = blank_row(p.entry)
    row["model"], row["variant"], row["prompt_commit"], row["truncated"] = model, variant, prompt_commit, p.truncated
    row["prompt_variant"] = p.prompt_variant
    row["matchable"] = (bool(p.match_ids) if p.match_ids is not None else None)

    def account(usage) -> None:
        row.update(prompt_tokens=usage.prompt_tokens, cached_tokens=usage.cached_tokens,
                   completion_tokens=usage.completion_tokens, latency_s=round(usage.latency_s, 3),
                   attempts=usage.attempts, transport_retried=usage.transport_retries > 0,
                   served_model=usage.served_model)
        row["usd"] = (meter.prices if meter is not None else Prices.from_env()).cost(usage)

    try:
        out, usage = llm.complete(p.messages, p.schema, max_tokens=MAX_TOKENS, temperature=0.0, name="step",
                                  meter=meter, allocation=allocation, seed=DECODE_SEED, content_retry=False)
        account(usage)
        _, action = parse_step(out)
        row["pred"] = predicted_type(action, p.obs)
        row["pred_target"] = action.target
    except (LLMOutputError, StepOutputError, ValueError) as e:
        row["invalid"], row["error"], row["pred"], row["pred_target"] = True, type(e).__name__, None, None
        if getattr(e, "usage", None) is not None:  # the reply was billed even though it was unusable
            account(e.usage)
        row["transport_retried"] = row["transport_retried"] or getattr(e, "transport_retries", 0) > 0
    except (LLMRequestError, LLMDeadlineError) as e:
        row["transport_failed"], row["error"] = True, type(e).__name__
        row["transport_retried"] = getattr(e, "transport_retries", 0) > 0
        if getattr(e, "usage", None) is not None:
            account(e.usage)
    if row["matchable"]:
        row["matched"] = bool(not row["invalid"] and not row["transport_failed"] and row["pred"] == row["true"]
                              and row["pred_target"] in p.match_ids)
    return row


def replay_step(entry: dict, *, llm, model: str, variant: str, meter=None, allocation: str | None = None,
                prompt_commit: str | None = None, mapped=None, history=_UNSET, persona=_UNSET, data_dir=None,
                prompt_variant: str = PROMPT_VARIANT) -> dict:
    """One teacher-forced prediction for one sample entry (see the module doc). ``mapped``, ``history`` and
    ``persona`` can be passed when the caller already has them (``run_replay`` does)."""
    if mapped is None:
        mapped = next(s for s in mapped_steps(entry["session_id"], data_dir=data_dir) if s.index == entry["index"])
    if history is _UNSET:
        history = history_items(entry["session_id"], entry["index"], data_dir=data_dir)
    if persona is _UNSET:
        persona = _persona(_survey_map(data_dir).get(entry["user_id"]), entry["user_id"]) if variant == "full" else None
    return call_step(prepare_step(entry, mapped, history, persona, variant, prompt_variant), llm=llm, model=model,
                     variant=variant,
                     meter=meter, allocation=allocation, prompt_commit=prompt_commit)


# =============================================================================================== many steps


def _read_rows(path) -> tuple[list[dict], int]:
    """(valid rows in file order, number of unreadable lines). A torn last line from a crash is not a row."""
    p = Path(path)
    if not p.exists():
        return [], 0
    rows, bad = [], 0
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            bad += 1
    return rows, bad


def load_rows(path) -> list[dict]:
    return _read_rows(path)[0]


def _lock(path: Path):
    return open(path.with_name(path.name + ".lock"), "a")


def _append(path: Path, obj: dict) -> None:
    line = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
    with _lock(path) as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
            fcntl.flock(lk, fcntl.LOCK_UN)


def _rewrite(path: Path, rows: Sequence[dict]) -> None:
    """Replace the file by exactly ``rows`` (atomically, under the lock): a resume drops the rows it is about to redo
    and any torn line, so a key never appears twice."""
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with _lock(path) as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fcntl.flock(lk, fcntl.LOCK_UN)


def default_out_path(model: str, variant: str, root="results/test1", prompt_variant: str = "control") -> Path:
    """``<label>-<variant>.jsonl`` for the ``control`` prompt, ``<label>-<variant>-<prompt_variant>.jsonl`` otherwise."""
    tail = "" if prompt_variant == "control" else f"-{prompt_variant}"
    return Path(root) / f"{model.replace('/', '_')}-{variant}{tail}.jsonl"


# Everything that shapes the prompt, the parsing or the request. A real (non-dev) run needs these clean at HEAD.
FROZEN_FILES = ("ecosim/cognition/prompts.py", "ecosim/cognition/mental_state.py", "ecosim/config/action_config.py",
                "ecosim/profile/opera_actions.py", "ecosim/profile/opera_adapter.py", "ecosim/profile/profile_sampler.py",
                "ecosim/world/page_reader.py", "ecosim/evaluation/opera_replay.py",
                "ecosim/infrastructure/llm_client.py")


FREEZE_RECORD = "docs/frozen_prompt.json"
FREEZE_TOOL = "tools/freeze_prompt.py"


def verify_frozen_prompt(commit: str, repo_root) -> str:
    """Refuse (ValueError) unless the run is at the frozen prompt. Returns the full hash of the prompt commit.

    The files that shape the prompt must have no uncommitted change, and:
    - with no freeze record (``docs/frozen_prompt.json``): ``commit`` must be HEAD (a prefix of it);
    - with a freeze record: ``tools/freeze_prompt.py verify`` must exit 0 (nothing that decides the prompt or the
      request drifted since the freeze), and ``commit`` must be the commit the record names (the one entered in the
      pre-registration section 9), which must be HEAD or an ancestor of it. HEAD itself cannot be the rule here:
      committing the record moves HEAD past the commit it names.
    A dev run skips all of this and is labelled ``dev``."""
    def git(*a, ok=(0,)):
        r = subprocess.run(["git", *a], cwd=repo_root, capture_output=True, text=True)
        if r.returncode not in ok:
            raise ValueError(f"cannot verify the prompt commit: git {' '.join(a[:2])} failed")
        return r.stdout.strip() if ok == (0,) else r.returncode
    head = git("rev-parse", "HEAD")
    dev_hint = "or pass --dev for a development run (it cannot be scored as Test 1)"
    record = Path(repo_root) / FREEZE_RECORD
    if record.is_file():
        v = subprocess.run([sys.executable, str(Path(repo_root) / FREEZE_TOOL), "--root", str(repo_root), "verify"],
                           capture_output=True, text=True)
        if v.returncode != 0:
            raise ValueError(f"{FREEZE_TOOL} verify failed (exit {v.returncode}): "
                             + " ".join((v.stderr or v.stdout).split())[:600])
        frozen = str(json.loads(record.read_text()).get("commit") or "")
        if not frozen or not frozen.startswith(commit.lower()):
            raise ValueError(f"--prompt-commit {commit} is not the frozen commit in {FREEZE_RECORD} ({frozen[:10]}), "
                             + dev_hint)
        if git("merge-base", "--is-ancestor", frozen, head, ok=(0, 1)) != 0:
            raise ValueError(f"the frozen commit {frozen[:10]} is not HEAD or an ancestor of it ({head[:10]})")
        then = subprocess.run(["git", "show", f"{frozen}:ecosim/evaluation/opera_replay.py"], cwd=repo_root,
                              capture_output=True, text=True).stdout
        m = re.search(r'^PROMPT_VARIANT = "([a-z_]+)"', then, re.M)  # absent in a commit from before the constant
        if (m.group(1) if m else "control") != PROMPT_VARIANT:
            raise ValueError(f"PROMPT_VARIANT is {PROMPT_VARIANT!r} but the frozen commit {frozen[:10]} has "
                             f"{(m.group(1) if m else 'control')!r}")
        head = frozen
    elif not head.startswith(commit.lower()):
        raise ValueError(f"--prompt-commit {commit} is not HEAD ({head[:10]}): check out the frozen commit, " + dev_hint)
    dirty = [l[3:] for l in git("status", "--porcelain", "--", *FROZEN_FILES).splitlines()]
    if dirty:
        raise ValueError("prompt files differ from the commit: " + ", ".join(dirty))
    return head


def _peak_rss_mb(who: int) -> float:
    r = resource.getrusage(who).ru_maxrss
    return round(r / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)  # macOS reports bytes, Linux KB


def prepare_session(sid: str, entries: list[dict], survey, variant: str, data_dir=None,
                    prompt_variants: Sequence[str] = (PROMPT_VARIANT,)) -> list[dict]:
    """Every prepared prompt of one session (the slow part: reading and converting each step's page), as one
    {prompt variant: Prepared} per entry. Top level so a worker process can run it; what it returns is small
    (messages, schema, element ids)."""
    mapped = {s.index: s for s in mapped_steps(sid, data_dir=data_dir)}
    persona = _persona(survey, entries[0]["user_id"]) if variant == "full" else None
    hist = {e["index"]: history_items(sid, e["index"], data_dir=data_dir) for e in entries}  # back to back: cached
    out = []
    for e in entries:
        per = prepare_step(e, mapped[e["index"]], hist[e["index"]], persona, variant, tuple(prompt_variants))
        out.append({n: p.light() for n, p in per.items()})
    return out


def prepare_all(by_session: dict[str, list[dict]], surveys: dict, variant: str, data_dir=None, workers: int = 4,
                prompt_variants: Sequence[str] = (PROMPT_VARIANT,)):
    """Prepare every session's prompts with no model call, each page converted once for all ``prompt_variants``.
    ``workers`` processes (0: in this process). Returns ({prompt variant: {step key: Prepared}}, failures, info)."""
    names = tuple(prompt_variants)
    got: dict[str, list[dict]] = {}
    failed: list[str] = []
    t0 = time.monotonic()
    jobs = {sid: (sid, es, surveys.get(es[0]["user_id"]), variant, data_dir, names) for sid, es in by_session.items()}
    if workers <= 0 or not jobs:
        for sid, a in jobs.items():
            try:
                got[sid] = prepare_session(*a)
            except Exception as e:
                failed.append(f"prepare {sid}: {type(e).__name__}")
    else:
        import multiprocessing
        with ProcessPoolExecutor(max_workers=min(workers, 4, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = {ex.submit(prepare_session, *a): sid for sid, a in jobs.items()}
            for f in as_completed(futs):
                try:
                    got[futs[f]] = f.result()
                except Exception as e:  # a session that cannot be prepared: its steps stay never-attempted
                    failed.append(f"prepare {futs[f]}: {type(e).__name__}")
    out: dict[str, dict[str, Prepared]] = {n: {} for n in names}
    for sid in by_session:  # sample order
        for per in got.get(sid, []):
            for n in names:
                out[n][per[n].entry["key"]] = per[n]
    info = {"prep_seconds": time.monotonic() - t0, "prep_workers": workers,
            "peak_rss_mb_parent": _peak_rss_mb(resource.RUSAGE_SELF),
            "peak_rss_mb_worker": _peak_rss_mb(resource.RUSAGE_CHILDREN) if workers > 0 else None}
    return out, failed, info


# ---- prepared prompts on disk (local, under the OPeRA data directory: they hold page text, never commit them)


class StaleCache(ValueError):
    """A prepared-prompt file exists for this sample, commit and variant but was built from other code or steps."""


def prompt_fingerprint(repo_root=None) -> str:
    """SHA-256 over the content of the files that shape the prompt (``FROZEN_FILES``): a prepared-prompt file built
    under another fingerprint is stale."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for rel in FROZEN_FILES:
        f = root / rel
        h.update(rel.encode() + b"\0" + (f.read_bytes() if f.is_file() else b"<missing>") + b"\0")
    return h.hexdigest()


def _entries_hash(entries: Sequence[dict]) -> str:
    return hashlib.sha256("\n".join(e["key"] for e in entries).encode()).hexdigest()


def cache_path(entries: Sequence[dict], *, sample_hash: str, prompt_commit: str, variant: str, prompt_variant: str,
               data_dir=None) -> Path:
    d = Path(data_dir) if data_dir else _loader.default_data_dir()
    return d / "prepared" / (f"{str(sample_hash)[:16]}-{prompt_commit}-{_entries_hash(entries)[:12]}-{variant}-"
                             f"{prompt_variant}.pkl")


def _cache_header(entries, sample_hash, prompt_commit, variant, prompt_variant, repo_root) -> dict:
    return {"licence": LICENCE, "sample_hash": sample_hash, "prompt_commit": prompt_commit, "variant": variant,
            "prompt_variant": prompt_variant, "entries_hash": _entries_hash(entries), "n": len(entries),
            "fingerprint": prompt_fingerprint(repo_root)}


def load_prepared(path: Path, header: dict) -> dict[str, Prepared] | None:
    """The prepared prompts in ``path`` ({step key: Prepared}), None when there is no file; ``StaleCache`` when the
    file was built for another sample, commit, variant, set of steps or version of the prompt code."""
    if not Path(path).is_file():
        return None
    with open(path, "rb") as f:
        blob = pickle.load(f)
    diff = sorted(k for k in header if blob.get("header", {}).get(k) != header[k])
    if diff or set(blob.get("prepared", {})) != set(blob.get("keys", [])) or len(blob["prepared"]) != header["n"]:
        raise StaleCache(f"stale prepared prompts in {Path(path).name} (differs in: {', '.join(diff) or 'its steps'}): "
                         "rebuild them with `ecosim_replay.py prepare --rebuild`")
    return blob["prepared"]


def save_prepared(path: Path, header: dict, prepared: dict[str, Prepared]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump({"header": header, "keys": sorted(prepared), "prepared": prepared}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def ensure_prepared(entries: Sequence[dict], *, variant: str, prompt_variants: Sequence[str] = (PROMPT_VARIANT,),
                    sample_hash: str | None, prompt_commit: str, data_dir=None, workers: int = 4, cache: bool = True,
                    rebuild: bool = False, repo_root=None):
    """Every prompt of ``entries`` for every name in ``prompt_variants``, with no model call and no GPU time: read
    from the prepared-prompt files when they are there and current (``StaleCache`` otherwise, unless ``rebuild``),
    built once for all missing names otherwise (and written, when nothing failed). The files are keyed by the sample
    hash, the prompt commit, the steps, the persona variant and the prompt variant, and checked against the current
    prompt code. Returns ({name: {step key: Prepared}}, failures, info)."""
    names = list(dict.fromkeys(prompt_variants))
    out: dict[str, dict[str, Prepared]] = {}
    t0 = time.monotonic()
    heads = {n: _cache_header(entries, sample_hash, prompt_commit, variant, n, repo_root) for n in names}
    paths = {n: cache_path(entries, sample_hash=str(sample_hash), prompt_commit=prompt_commit, variant=variant,
                           prompt_variant=n, data_dir=data_dir) for n in names}
    if cache and not rebuild:
        for n in names:
            got = load_prepared(paths[n], heads[n])
            if got is not None:
                out[n] = got
    missing = [n for n in names if n not in out]
    failed: list[str] = []
    info = {"prep_workers": 0, "peak_rss_mb_parent": None, "peak_rss_mb_worker": None}
    if missing:
        by_session: dict[str, list[dict]] = {}
        for e in entries:
            by_session.setdefault(e["session_id"], []).append(e)
        surveys = _survey_map(data_dir) if variant == "full" else {}
        built, failed, info = prepare_all(by_session, surveys, variant, data_dir, workers, missing)
        out.update(built)
        if cache and not failed:
            for n in missing:
                save_prepared(paths[n], heads[n], built[n])
    info = {**info, "prep_seconds": time.monotonic() - t0, "prompts_from_cache": [n for n in names if n not in missing],
            "prompts_built": missing}
    return {n: out[n] for n in names}, failed, info


def run_replay(sample: Sequence[dict], *, llm, model: str, variant: str, out_path, concurrency: int = 32, meter=None,
               allocation: str | None = None, prompt_commit: str | None = None, data_dir=None,
               allow_low_concurrency: bool = False, max_consecutive_failures: int = 20, gpu_type: str | None = None,
               gpu_usd_per_second: float | None = None, sample_hash: str | None = None, prep_workers: int = 4,
               dev: bool = False, repo_root=None, subset_limit: int | None = None, code_commit: str | None = None,
               sample_name: str | None = None, prompt_variant: str = PROMPT_VARIANT,
               prepared: dict[str, Prepared] | None = None, prep_info: dict | None = None,
               billed_before: float = 0.0, warm_seconds: float = 0.0) -> dict:
    """Replay ``sample`` entries (one pass, one prompt variant), appending one JSON line per step to ``out_path``.

    Order of work: (1) the prepared prompts, with no model call and **before any GPU time is billed**: those given in
    ``prepared`` ({step key: Prepared}, from ``ensure_prepared``), else built here in up to ``prep_workers`` (<= 4)
    processes; (2) the GPU clock for the budget starts (``meter.gpu_clock``, when a meter, an allocation and a GPU
    rate are given): a server scaled to zero bills nothing until the first request; (3) the timed **inference
    window**: ``concurrency`` calls in flight, one greedy prediction per step. Rule 4's $/step uses the inference
    window only (``score_replay``). The sidecar's ``wall_seconds`` is the billed time: ``billed_before`` (seconds the
    caller's own clock already ran for this pass: the warm-up, a gate) plus the inference window. ``run_passes`` is
    the caller that warms the server and runs several prompt variants under one clock.

    ``prompt_variant`` must be ``PROMPT_VARIANT`` (the frozen prompt) unless the run is ``dev``.

    Refuses to start without ``prompt_commit`` (a git hash; the lead records it in the pre-registration section 9
    first), with ``concurrency`` < 16 unless ``allow_low_concurrency`` (A2), and, when ``repo_root`` is given and the
    run is not ``dev``, unless the commit is HEAD with clean prompt files. A ``dev`` run is labelled so in the sidecar
    and cannot be scored as Test 1.

    Resumes: a step that has a row is done, except a row marked ``transport_failed`` (the call failed in transport after
    the client's retries: it counts as wrong if left, and a resume tries it again, replacing that row). Steps never
    attempted are tried. The resume says how many of each. Stops cleanly on ``BudgetExceeded`` or after
    ``max_consecutive_failures`` transport failures in a row. Returns {"total", "done_before", "retry_transport",
    "never_attempted", "written", "transport_failed", "failed", "remaining", "stopped", "failures", ...}. Every start is
    logged to ``<out_path>.log.jsonl``. The sidecar ``<out_path stem>.meta.json`` accumulates over resumes: server-up
    seconds, prep seconds, inference seconds, steps, mean calls in flight (inference window), the GPU type and rate,
    the served model ids, the ``extra_body``, the decoding settings, the commit and sample hash. Resuming under
    another commit, sample, mode or setting is refused. ``code_commit`` (the commit of the code that ran, which can
    be later than the prompt commit) is recorded per start, and ``sample_name`` ("test" / "tuning") once, so the final
    report can check them without the rows. ``subset_limit`` records that ``sample`` is a ``limit_sample`` dev
    subset (dev runs only)."""
    if subset_limit is not None and not dev:
        raise ValueError("a subset run is a dev run: pass dev=True")
    if not prompt_commit or not _COMMIT.match(prompt_commit):
        raise ValueError("pass --prompt-commit: the git hash of the frozen prompt (7-40 hex digits)")
    if concurrency < 16 and not allow_low_concurrency:
        raise ValueError("A2: keep at least 16 calls in flight (concurrency >= 16)")
    if not 0 <= prep_workers <= 4:
        raise ValueError("prep_workers must be between 0 and 4")
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"prompt_variant must be one of {list(PROMPT_VARIANTS)}")
    if prompt_variant != PROMPT_VARIANT and not dev:
        raise ValueError(f"only the frozen prompt variant ({PROMPT_VARIANT!r}) runs outside dev: {prompt_variant!r} "
                         "needs dev=True and cannot be scored as Test 1")
    if repo_root is not None and not dev:
        verify_frozen_prompt(prompt_commit, repo_root)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_name(out.name + ".log.jsonl")
    meta_path = out.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    cfg = getattr(llm, "config", None)
    settings = {"extra_body": getattr(cfg, "extra_body", None), "configured_model": getattr(cfg, "model", None),
                "gpu_type": gpu_type, "gpu_usd_per_second": gpu_usd_per_second,  # one rate per run: rule 4 multiplies by it
                "prompt_variant": prompt_variant,
                "decoding": {"temperature": 0.0, "max_tokens": MAX_TOKENS, "seed": DECODE_SEED, "content_retry": False,
                             "response_format": "json_schema (strict)"}}
    if meta and (meta.get("prompt_commit") != prompt_commit or meta.get("sample_hash") != sample_hash
                 or bool(meta.get("dev")) != dev or meta.get("subset_limit") != subset_limit or any(meta.get(k) != v for k, v in settings.items())):
        raise ValueError(f"{meta_path} was written under another prompt commit, sample, mode or setting: prompts and "
                         "settings are frozen for a run. Start a new output file (move the old one aside).")
    rows0, torn = _read_rows(out)
    keys0 = [r["key"] for r in rows0]
    if len(keys0) != len(set(keys0)):
        raise ValueError(f"{out} has a step twice: refusing to resume a corrupt result file")
    retry = [r for r in rows0 if r.get("transport_failed")]
    done = {r["key"] for r in rows0 if not r.get("transport_failed")}
    todo = [e for e in sample if e["key"] not in done]
    retry_keys = {r["key"] for r in retry}
    n_retry = sum(e["key"] in retry_keys for e in todo)
    n_never = len(todo) - n_retry
    if retry or torn:
        _rewrite(out, [r for r in rows0 if not r.get("transport_failed")])
    _append(log, {"event": "resume" if rows0 else "start", "t": time.time(), "prompt_commit": prompt_commit,
                  "model": model, "variant": variant, "prompt_variant": prompt_variant, "allocation": allocation,
                  "total": len(sample),
                  "done": len(done), "retry_transport": n_retry, "never_attempted": n_never, "torn_lines": torn,
                  "todo": len(todo), "concurrency": concurrency, "dev": dev, "licence": LICENCE})
    state = {"written": 0, "transport_failed": 0, "failed": 0, "consec": 0, "stopped": None, "failures": [],
             "served": set()}
    fl = {"cur": 0, "t": 0.0, "area": 0.0}

    def flight(delta: int) -> None:  # time-weighted calls in flight (event loop thread only)
        now = time.monotonic()
        fl["area"] += fl["cur"] * (now - fl["t"])
        fl["t"], fl["cur"] = now, fl["cur"] + delta

    by_session: dict[str, list[dict]] = {}
    for e in todo:
        by_session.setdefault(e["session_id"], []).append(e)
    clock = (meter.gpu_clock(allocation, gpu_usd_per_second)
             if meter is not None and allocation and gpu_usd_per_second else contextlib.nullcontext())

    async def main(items: list[Prepared]):
        loop = asyncio.get_running_loop()
        call_pool = ThreadPoolExecutor(concurrency)
        q: asyncio.Queue = asyncio.Queue()
        for it in items:
            q.put_nowait(it)
        for _ in range(concurrency):
            q.put_nowait(None)
        stop = asyncio.Event()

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
                    if row.get("served_model"):
                        state["served"].add(row["served_model"])
                    if row["transport_failed"]:  # a row, counted wrong; a resume tries it again
                        state["transport_failed"] += 1
                        state["consec"] += 1
                        state["failures"].append(f"{it.entry['key']}: {row['error']}")
                        if state["consec"] >= max_consecutive_failures:
                            state["stopped"] = state["stopped"] or "infrastructure: too many consecutive failures"
                            stop.set()
                    else:
                        state["written"] += 1
                        state["consec"] = 0
                except BudgetExceeded as e:
                    state["stopped"] = f"budget: {e}"
                    stop.set()
                except Exception as e:  # a bug, not an output: no row, the step stays never-attempted
                    state["failed"] += 1
                    state["failures"].append(f"{it.entry['key']}: {type(e).__name__}")
                finally:
                    flight(-1)

        try:
            await asyncio.gather(*(consumer() for _ in range(concurrency)))
        finally:
            call_pool.shutdown(wait=True)

    # (1) prompts first: no model call, and the budget clock has not started
    none = {"prep_seconds": 0.0, "prep_workers": 0, "peak_rss_mb_parent": None, "peak_rss_mb_worker": None}
    if prepared is not None:
        got, prep_failed = {e["key"]: prepared[e["key"]] for e in todo if e["key"] in prepared}, []
        prep = {**none, **{k: v for k, v in (prep_info or {}).items() if k in none}}  # the caller built them: its timing
        if any(p.prompt_variant != prompt_variant for p in got.values()):
            raise ValueError("the prepared prompts given are of another prompt variant")
    elif todo:
        surveys = _survey_map(data_dir) if variant == "full" else {}
        built, prep_failed, prep = prepare_all(by_session, surveys, variant, data_dir, prep_workers, (prompt_variant,))
        got = built[prompt_variant]
    else:
        got, prep_failed, prep = {}, [], dict(none)
    state["failed"] += sum(e["key"] not in got for e in todo)
    state["failures"] += prep_failed
    items = [got[e["key"]] for e in todo if e["key"] in got]
    # (2) the clock, (3) the inference window: nothing but model calls and row writes
    with clock:
        t_inf, t_real = time.monotonic(), time.time()
        fl["t"] = t_inf
        if items:
            asyncio.run(main(items))
        inf = time.monotonic() - t_inf
    # The monotonic clock (ours and the meter's) stands still while this machine sleeps; the GPU does not. A gap
    # between the two clocks means the server was billed for time nothing here counted: recorded, never hidden.
    gap = max(0.0, (time.time() - t_real) - inf)
    gap = gap if gap > 5.0 else 0.0
    wall = billed_before + inf
    run = {"t": time.time(), "wall_seconds": wall, "inference_seconds": inf, "warm_seconds": warm_seconds,
           "steps": state["written"],
           "transport_failed": state["transport_failed"], "retried_transport_rows": n_retry,
           "mean_in_flight": fl["area"] / inf if inf > 0 else 0.0, "concurrency": concurrency, "stopped": state["stopped"],
           "code_commit": code_commit, "uncounted_sleep_seconds": gap, **{k: prep.get(k) for k in none}}
    runs = (meta["runs"] if meta else []) + [run]
    tw, ti = sum(r["wall_seconds"] for r in runs), sum(r["inference_seconds"] for r in runs)
    new_meta = {"licence": LICENCE, "model": model, "variant": variant, "prompt_commit": prompt_commit,
                "sample_hash": sample_hash, "sample_name": sample_name, "dev": dev, "subset_limit": subset_limit,
                "code_commits": sorted({r.get("code_commit") for r in runs if r.get("code_commit")}),
                "gpu_usd_per_hour": gpu_usd_per_second * 3600 if gpu_usd_per_second else None, **settings,
                "served_models": sorted(set((meta or {}).get("served_models", [])) | state["served"]),
                "wall_seconds": tw, "prep_seconds": sum(r["prep_seconds"] for r in runs), "inference_seconds": ti,
                "warm_seconds": sum(r.get("warm_seconds") or 0.0 for r in runs),
                "uncounted_sleep_seconds": sum(r.get("uncounted_sleep_seconds") or 0.0 for r in runs),
                "steps": sum(r["steps"] for r in runs),
                "mean_in_flight": (sum(r["mean_in_flight"] * r["inference_seconds"] for r in runs) / ti) if ti else 0.0,
                "stopped": state["stopped"], "runs": runs}
    tmp = meta_path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(new_meta, indent=1))
    os.replace(tmp, meta_path)
    summary = {"total": len(sample), "done_before": len(done), "retry_transport": n_retry, "never_attempted": n_never,
               "written": state["written"], "transport_failed": state["transport_failed"], "failed": state["failed"],
               "remaining": len(todo) - state["written"], "stopped": state["stopped"],
               "failures": state["failures"][:20], "prep_seconds": prep["prep_seconds"], "inference_seconds": inf,
               "wall_seconds": wall, "warm_seconds": warm_seconds, "prompt_variant": prompt_variant,
               "mean_in_flight": run["mean_in_flight"], "uncounted_sleep_seconds": gap,
               "peak_rss_mb_parent": prep["peak_rss_mb_parent"],
               "peak_rss_mb_worker": prep["peak_rss_mb_worker"]}
    _append(log, {"event": "end", "t": time.time(), **{k: v for k, v in summary.items() if k != "failures"}})
    return summary


WARM_SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
               "additionalProperties": False}
GATE_MARGIN = 1.3  # docs/prompt-dev.md section 4: a pass runs only if 1.3 x what it needs still fits the allocation


def warm_up(llm, meter=None, allocation: str | None = None) -> float:
    """One small request that is waited for: it pays the cold start so the inference window does not. Not a
    prediction and never scored. Returns the seconds it took. A reply that is not valid JSON still means the server is
    up; a transport failure propagates (the caller stops)."""
    t0 = time.monotonic()
    try:
        llm.complete([{"role": "user", "content": 'Reply with the JSON object {"ok": true}.'}], WARM_SCHEMA,
                     max_tokens=16, temperature=0.0, name="warm", meter=meter, allocation=allocation,
                     content_retry=False)
    except LLMOutputError:
        pass
    return time.monotonic() - t0


def _spent_now(meter, allocation: str) -> float:
    """Dollars spent on the allocation, including the GPU time accrued up to now (``totals`` records the accrual)."""
    return meter.totals()[allocation]["spent"]


def run_passes(sample: Sequence[dict], *, llm, model: str, variant: str, prompt_variants: Sequence[str] | None = None,
               results_root, out_path=None, meter=None, allocation: str | None = None,
               gpu_usd_per_second: float | None = None, prompt_commit: str | None = None, sample_hash: str | None = None,
               dev: bool = False, repo_root=None, data_dir=None, prep_workers: int = 4, cache: bool = True,
               rebuild: bool = False, warm_llm=None, gate_keep_usd: float | None = None, smoke: int | None = None,
               thinking_check: Callable[[], bool] | None = None, subset_limit: int | None = None,
               log: Callable[[str], None] = lambda s: None, **run_kw) -> dict:
    """One invocation of the runner (docs/prompt-dev.md section 6): every prompt first, then the server.

    1. **Before any GPU time**: the prepared prompts of ``sample`` for every name in ``prompt_variants`` (default: the
       frozen ``PROMPT_VARIANT``), from the prepared-prompt files or built once for all names (``ensure_prepared``).
    2. The budget's GPU clock starts. With ``warm_llm``: one small request that is waited for (``warm_seconds`` in
       the sidecar, outside the inference window). With ``thinking_check``: it is called next; False stops the run.
    3. With ``smoke`` = N (dev only): the first two names on an N-step subset, into ``<results_root>/smoke/``.
    4. One pass per name, in order (``run_replay``), each with its own rows and sidecar (``default_out_path``).
       With ``gate_keep_usd`` = X, a pass after the first (or after a smoke) runs only if
       ``spent + 1.3 x (expected inference dollars of this pass + X) <= cap``, where the expectation is the last
       finished pass's inference dollars (for the first pass: the smoke's seconds per step x the steps x the rate);
       otherwise it and the rest are skipped and listed. A pass that stops (budget, failures) ends the invocation.

    Outside ``dev`` only the single frozen name is accepted, and there is no smoke. Returns {"passes": [summary per
    pass run], "smoke": [...], "skipped": [names], "stopped", "warm_seconds", "prep": info}."""
    names = list(dict.fromkeys(prompt_variants or [PROMPT_VARIANT]))
    bad = [n for n in names if n not in PROMPT_VARIANTS]
    if bad:
        raise ValueError(f"unknown prompt variant(s) {bad}: choose from {list(PROMPT_VARIANTS)}")
    if not dev and (names != [PROMPT_VARIANT] or smoke):
        raise ValueError(f"outside --dev only the frozen prompt variant ({PROMPT_VARIANT!r}) runs, with no smoke: "
                         "a prompt-variant override cannot be scored as Test 1")
    if out_path is not None and len(names) > 1:
        raise ValueError("--out names one file: give one prompt variant, or let the files be named by variant")
    if not prompt_commit or not _COMMIT.match(prompt_commit):
        raise ValueError("pass --prompt-commit: the git hash of the frozen prompt (7-40 hex digits)")
    if repo_root is not None and not dev:
        verify_frozen_prompt(prompt_commit, repo_root)
    sample = list(sample)
    prepared, prep_failed, prep = ensure_prepared(sample, variant=variant, prompt_variants=names, sample_hash=sample_hash,
                                                  prompt_commit=prompt_commit, data_dir=data_dir, workers=prep_workers,
                                                  cache=cache, rebuild=rebuild, repo_root=repo_root)
    log(f"prompts ready in {prep['prep_seconds']:.1f}s (from files: {prep['prompts_from_cache'] or 'none'}; built: "
        f"{prep['prompts_built'] or 'none'}); {len(prep_failed)} sessions could not be prepared")
    res: dict[str, Any] = {"passes": [], "smoke": [], "skipped": [], "stopped": None, "warm_seconds": 0.0, "prep": prep}
    metered = meter is not None and allocation and gpu_usd_per_second
    clock = meter.gpu_clock(allocation, gpu_usd_per_second) if metered else contextlib.nullcontext()
    kw = dict(llm=llm, model=model, variant=variant, meter=meter, allocation=allocation, prompt_commit=prompt_commit,
              sample_hash=sample_hash, dev=dev, gpu_usd_per_second=gpu_usd_per_second, data_dir=data_dir, **run_kw)

    def one(name, entries, path, t_mark, **over):
        first = not res["passes"] and not res["smoke"]  # the invocation's prep time goes in its first sidecar only
        return run_replay(entries, out_path=path, prompt_variant=name, prepared=prepared[name],
                          prep_info=prep if first else None, billed_before=time.monotonic() - t_mark, **{**kw, **over})

    with clock:
        t_mark = time.monotonic()
        try:
            if warm_llm is not None:
                res["warm_seconds"] = warm_up(warm_llm, meter, allocation)
                log(f"warm-up request answered after {res['warm_seconds']:.1f}s")
            if thinking_check is not None and not thinking_check():
                res["stopped"] = "the thinking-off check failed"
                return res
            expected = None  # inference dollars the next full pass is expected to cost
            for name in (names[:2] if smoke else []):
                sub = limit_sample(sample, smoke)
                s = one(name, sub, default_out_path(model, variant, Path(results_root) / "smoke", name), t_mark,
                        subset_limit=smoke, allow_low_concurrency=True, warm_seconds=res["warm_seconds"])
                t_mark = time.monotonic()
                res["smoke"].append(s)
                if s["stopped"]:
                    res["stopped"] = s["stopped"]
                    return res
                if s["written"] and gpu_usd_per_second:
                    expected = gpu_usd_per_second * s["inference_seconds"] / s["written"] * len(sample)
            for i, name in enumerate(names):
                if gate_keep_usd is not None and metered and expected is not None:
                    spent, cap = _spent_now(meter, allocation), meter.allocations[allocation]
                    if spent + GATE_MARGIN * (expected + gate_keep_usd) > cap:
                        res["skipped"] = names[i:]
                        log(f"gate: ${spent:.4f} spent + {GATE_MARGIN} x (${expected:.4f} expected + ${gate_keep_usd:.3f} "
                            f"to keep) is over the ${cap:.2f} cap: skipped {names[i:]}")
                        break
                path = Path(out_path) if out_path is not None else default_out_path(model, variant, results_root, name)
                s = one(name, sample, path, t_mark, subset_limit=subset_limit,
                        warm_seconds=res["warm_seconds"] if not res["passes"] and not res["smoke"] else 0.0)
                t_mark = time.monotonic()
                s["out_path"] = str(path)
                res["passes"].append(s)
                if s["stopped"]:
                    res["stopped"], res["skipped"] = s["stopped"], names[i + 1:]
                    break
                if s["remaining"] == 0 and s["written"] and gpu_usd_per_second:
                    expected = gpu_usd_per_second * s["inference_seconds"] * len(sample) / s["written"]
        except BudgetExceeded as e:
            res["stopped"] = f"budget: {e}"
        except (LLMRequestError, LLMDeadlineError) as e:
            res["stopped"] = f"the warm-up request failed in transport ({type(e).__name__})"
    return res


# =============================================================================================== scoring


class IncompleteRun(ValueError):
    """A predictor's rows cannot be scored as a Test 1 run: the message names the predictor and the counts."""


def check_runs(sample: Sequence[dict], runs: dict[str, dict], *, sample_hash: str, allow_dev: bool = False) -> None:
    """Refuse (``IncompleteRun``) unless every predictor in ``runs`` ({name: {"rows", "meta", "variant"}}) has exactly one
    row per sample key and no other, a sidecar whose last run was not stopped, one prompt commit (the sidecar's), the
    same sample hash, one served model id, rows of the expected variant, one prompt variant (the same for every run,
    and the frozen ``PROMPT_VARIANT`` unless ``allow_dev``), and (unless ``allow_dev``) no ``dev`` label.
    Baselines (no sidecar) are checked on keys only. Counts only in the message: no ids."""
    want = {e["key"] for e in sample}
    bad = []
    pvs: set[str] = set()
    for name, r in runs.items():
        rows, meta = r["rows"], r.get("meta")
        got = [x["key"] for x in rows]
        uniq = set(got)
        if len(got) != len(want) or uniq != want:
            bad.append(f"{name}: {len(got)} rows for {len(want)} sample steps ({len(want - uniq)} missing, "
                       f"{len(uniq - want)} not in the sample, {len(got) - len(uniq)} duplicated)")
        if not r.get("needs_meta", True):
            continue
        if meta is None:
            bad.append(f"{name}: no run sidecar (.meta.json)")
            continue
        if meta.get("stopped"):
            bad.append(f"{name}: its last run was stopped ({str(meta['stopped'])[:40]}); resume it to the end")
        if (meta.get("dev") or meta.get("subset_limit")) and not allow_dev:
            bad.append(f"{name}: a dev run, which cannot be scored as Test 1")
        commits = {x.get("prompt_commit") for x in rows}
        if len(commits) != 1 or None in commits or commits != {meta.get("prompt_commit")}:
            bad.append(f"{name}: rows carry {len(commits)} prompt commit values and the sidecar one (need the same single commit)")
        if meta.get("sample_hash") != sample_hash:
            bad.append(f"{name}: its sample hash differs from the sample being scored")
        served = {x.get("served_model") for x in rows if x.get("served_model")}
        if len(served) > 1:
            bad.append(f"{name}: {len(served)} different served model ids in one run")
        if r.get("variant") and {x.get("variant") for x in rows} != {r["variant"]}:
            bad.append(f"{name}: rows are not all variant {r['variant']}")
        pv = meta.get("prompt_variant") or "control"
        pvs.add(pv)
        if {x.get("prompt_variant") or "control" for x in rows} != {pv}:
            bad.append(f"{name}: rows are not all of the sidecar's prompt variant ({pv})")
        if pv != PROMPT_VARIANT and not allow_dev:
            bad.append(f"{name}: prompt variant {pv!r} is not the frozen one ({PROMPT_VARIANT!r})")
    if len(pvs) > 1:
        bad.append(f"the runs mix prompt variants ({', '.join(sorted(pvs))})")
    if bad:
        raise IncompleteRun("refusing to score: " + "; ".join(bad))


def _align(preds: dict[str, list[dict]]):
    """Keys present in every predictor, per-user order. Returns (users: {uid: [key]}, by: {name: {key: row}}, dropped)."""
    by = {n: {r["key"]: r for r in rows} for n, rows in preds.items()}
    for n, rows in preds.items():  # no last-one-wins: a key twice means a corrupt or mixed result file
        if len(rows) != len(by[n]):
            raise IncompleteRun(f"{n}: {len(rows) - len(by[n])} duplicated step keys in {len(rows)} rows")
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
    n_pred = sum(r["pred"] == positive for r in uni)
    prec = _st.precision_recall_f1([r["true"] for r in uni], [r["pred"] for r in uni], positive).precision if n_pred else None
    rec = _st.precision_recall_f1([r["true"] for r in rows], [r["pred"] for r in rows], positive).recall
    f1 = None if prec is None else ((2 * prec * rec / (prec + rec)) if prec + rec else 0.0)  # n/a: never predicted
    return {"precision_uniform": prec, "recall_all": rec, "f1": f1,
            "n_true_all": sum(r["true"] == positive for r in rows), "n_predicted_uniform": n_pred}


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
        "transport_failed_rate": sum(bool(r.get("transport_failed")) for r in allrows) / n if n else math.nan,
        "transport_retried_rate": sum(bool(r.get("transport_retried")) for r in allrows) / n if n else math.nan,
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
                 decision_level: float = 0.975, meta_by_model: dict[str, dict] | None = None,
                 sample: Sequence[dict] | None = None, sample_hash: str | None = None, allow_dev: bool = False,
                 b4: dict | None = None, survey_users=None, sample_name: str | None = None,
                 code_commit: str | None = None) -> dict:
    """Score every predictor on the steps they all have, and apply the section 3 decision rule (with A3's levels).

    ``rows_by_model``: LLM replay rows keyed by model name. ``baselines``: B0-B3 rows (``baselines.baseline_rows``) and,
    when it has been run, ``"B4"`` (the picked model with variant ``no_persona``). Macro recall is over the six
    classes, pooled over uniform plus rare steps; intervals are cluster-BCa over users; model comparisons are the
    paired-swap permutation test; the decision rule uses a one-sided ``decision_level`` BCa bound (A3: 97.5%).

    ``sample`` (the sample entries being scored) switches on ``check_runs``: every LLM predictor and B4 must be a
    complete, single-commit run of that sample (``sample_hash``) or the call raises ``IncompleteRun``. The CLI always
    passes it; without it only duplicate keys are refused (synthetic tests).

    ``meta_by_model`` is each model's run sidecar (``run_replay``). Rule 4's cost is the measured GPU cost per step,
    ``gpu_usd_per_second x inference_seconds / steps`` (the inference window only; prep time is before the clock and
    shown separately, with the all-in billed figure); it is refused (and reported) for a model with no sidecar, no GPU
    rate, or a mean in-flight below 16 (A2). The token-price $/step stays as a secondary column.

    ``b4`` = {"model": label, "meta": sidecar} says where the B4 rows came from. The persona check (rule 5) is applied
    only if B4 is the pick's own ``no_persona`` run under the same prompt commit, sample hash, served model and
    ``extra_body``; otherwise it is refused, with the reason. ``survey_users`` (user ids with a survey) adds the
    secondary breakdown restricted to those users (A1).

    The rare-type merge (fewer than 20 true steps -> ``other``) is decided on the scored sample, as A5 says.

    For the go/no-go report, which has no access to the local sidecars: the output carries the levels used (``alpha``,
    ``margin``, ``decision_level``, ``interval_level``, ``n_boot``, ``n_perm``), the ``sample_hash`` and ``sample_name``,
    the scorer's ``code_commit``, and per predictor a ``provenance`` block (``_provenance``). No ids."""
    allp = {**rows_by_model, **baselines}
    if sample is not None:
        runs = {m: {"rows": rows, "meta": (meta_by_model or {}).get(m), "variant": "full"}
                for m, rows in rows_by_model.items()}
        for n, rows in baselines.items():
            runs[n] = {"rows": rows, "meta": (b4 or {}).get("meta") if n == "B4" else None,
                       "variant": "no_persona" if n == "B4" else None, "needs_meta": n == "B4"}
        check_runs(sample, runs, sample_hash=sample_hash, allow_dev=allow_dev)
    users, by, dropped = _align(allp)
    truth = [by[next(iter(by))][k]["true"] for ks in users.values() for k in ks] if by else []
    mapping, merged = _st.merge_rare_labels(truth, list(CLASSES), 20)
    met = {n: _predictor_metrics(n, by[n], users, mapping, merged, n_boot, seed) for n in allp}
    out: dict[str, Any] = {"label": LABEL, "licence": LICENCE, "n_steps": len(truth), "n_users": len(users),
                           "dropped_unaligned": dropped, "merged_classes": merged, "mapping": mapping,
                           "merge_basis": "scored steps",
                           "models": list(rows_by_model), "baselines": list(baselines),
                           "prompt_commits": sorted({r.get("prompt_commit") for rows in rows_by_model.values()
                                                     for r in rows if r.get("prompt_commit")}),
                           "dev": any((meta_by_model or {}).get(m, {}).get("dev") for m in rows_by_model),
                           "predictors": {n: {k: v for k, v in m.items() if not k.startswith("_")}
                                          for n, m in met.items()}}
    out["prompt_variants"] = sorted({(m or {}).get("prompt_variant") or "control" for m in (meta_by_model or {}).values()})
    out.update(alpha=alpha, margin=margin, decision_level=decision_level, interval_level=0.95, n_boot=n_boot,
               n_perm=n_perm, sample_hash=sample_hash, sample_name=sample_name, code_commit=code_commit)
    for n in allp:
        meta = (meta_by_model or {}).get(n) if n in rows_by_model else ((b4 or {}).get("meta") if n == "B4" else None)
        out["predictors"][n]["provenance"] = _provenance(meta, by[n].values(), sample_hash, sample_name, code_commit)
    gpu = {m: gpu_cost(meta_by_model.get((m)) if meta_by_model else None) for m in rows_by_model}
    for m in rows_by_model:
        out["predictors"][m].update(gpu_usd_per_step=gpu[m]["usd_per_step"], mean_in_flight=gpu[m]["mean_in_flight"],
                                    gpu_usd_per_step_all_in=gpu[m]["all_in_usd_per_step"],
                                    prep_seconds=gpu[m]["prep_seconds"], inference_seconds=gpu[m]["inference_seconds"],
                                    wall_seconds=gpu[m]["wall_seconds"])
    out["decision"] = _decide(list(rows_by_model), met, baselines, n_boot, n_perm, seed, alpha, margin, decision_level,
                              gpu, b4, meta_by_model or {})
    if survey_users is not None:
        out["survey_subset"] = _survey_subset(allp, by, users, set(survey_users), mapping, merged, n_boot, n_perm, seed,
                                              out["decision"], alpha)
    return out


def _provenance(meta: dict | None, rows, sample_hash, sample_name, code_commit) -> dict:
    """Where one predictor's rows came from, for a reader without the sidecars. A model run (and B4): from its
    sidecar, plus the served model ids and prompt commits its rows carry. A computed baseline (B0-B3): the sample it was
    computed on and the scorer's commit; the run fields are None. ``starts`` counts every start of the run, ``resumes``
    the starts after the first (section 3: every restart is logged)."""
    if not meta:
        return {"kind": "computed baseline", "code_commits": [code_commit] if code_commit else [], "prompt_commit": None,
                "prompt_commits_in_rows": [], "sample_hash": sample_hash, "sample_name": sample_name, "variant": None,
                "prompt_variant": None, "warm_seconds": None,
                "served_models": [], "configured_model": None, "gpu_type": None, "gpu_usd_per_second": None,
                "gpu_usd_per_hour": None, "starts": 0, "resumes": 0, "dev": False, "extra_body": None, "decoding": None}
    runs = meta.get("runs") or []
    return {"kind": "model run", "code_commits": meta.get("code_commits") or [],
            "prompt_commit": meta.get("prompt_commit"),
            "prompt_commits_in_rows": sorted({r.get("prompt_commit") for r in rows if r.get("prompt_commit")}),
            "sample_hash": meta.get("sample_hash"), "sample_name": meta.get("sample_name"), "variant": meta.get("variant"),
            "prompt_variant": meta.get("prompt_variant") or "control", "warm_seconds": meta.get("warm_seconds"),
            "served_models": sorted({r.get("served_model") for r in rows if r.get("served_model")}
                                    | set(meta.get("served_models") or [])),
            "configured_model": meta.get("configured_model"), "gpu_type": meta.get("gpu_type"),
            "gpu_usd_per_second": meta.get("gpu_usd_per_second"), "gpu_usd_per_hour": meta.get("gpu_usd_per_hour"),
            "starts": len(runs), "resumes": max(0, len(runs) - 1), "dev": bool(meta.get("dev")),
            "extra_body": meta.get("extra_body"), "decoding": meta.get("decoding")}


def _survey_subset(allp, by, users, survey_users, mapping, merged, n_boot, n_perm, seed, decision, alpha) -> dict | None:
    """A1's secondary breakdown: the same metrics on the users who have a survey (a persona to give)."""
    sub = {u: ks for u, ks in users.items() if u in survey_users}
    if not sub:
        return None
    met = {n: _predictor_metrics(n, by[n], sub, mapping, merged, n_boot, seed) for n in allp}
    out: dict[str, Any] = {"secondary": True, "n_users": len(sub), "n_steps": sum(len(k) for k in sub.values()),
                           "n_users_without_survey": len(users) - len(sub),
                           "predictors": {n: {k: m[k] for k in ("macro_recall", "macro_recall_ci95", "uniform_accuracy",
                                                                 "uniform_accuracy_ci95", "n_steps")}
                                          for n, m in met.items()},
                           "persona_check": None}
    pc, pick = decision.get("persona_check"), decision.get("pick")
    if pick and pc and "B4" in met and "p" in pc:
        c = _compare(met[pick]["_items"], met["B4"]["_items"], n_perm, seed)
        c["keep_persona"] = bool(c["p"] < alpha)
        out["persona_check"] = {"model": pick, **c}
    return out


def gpu_cost(meta: dict | None) -> dict:
    """Rule 4's measured cost from a run sidecar. ``usd_per_step`` = GPU $/s x the **inference window** / steps (prep
    time is outside it); ``all_in_usd_per_step`` = GPU $/s x billed seconds (warm-up plus inference) / steps, shown
    alongside.
    ``usd_per_step`` is None (and ``problem`` says why) when the sidecar is missing or incomplete, or the run kept fewer
    than 16 calls in flight on average over the inference window."""
    none = {"usd_per_step": None, "all_in_usd_per_step": None, "mean_in_flight": None, "prep_seconds": None,
            "inference_seconds": None, "wall_seconds": None}
    if not meta:
        return {**none, "problem": "no run sidecar (.meta.json)"}
    flight = meta.get("mean_in_flight")
    rate, inf, steps, wall = (meta.get("gpu_usd_per_second"), meta.get("inference_seconds"), meta.get("steps"),
                              meta.get("wall_seconds"))
    shown = {"mean_in_flight": flight, "prep_seconds": meta.get("prep_seconds"), "inference_seconds": inf,
             "wall_seconds": wall, "all_in_usd_per_step": (rate * wall / steps) if rate and wall and steps else None}
    if rate is None or not inf or not steps:
        return {**none, **shown, "usd_per_step": None,
                "problem": "sidecar lacks the GPU rate, the inference window or steps"}
    if meta.get("uncounted_sleep_seconds"):
        return {**none, **shown, "problem": f"this machine slept for {meta['uncounted_sleep_seconds']:.0f}s during the "
                                            "inference window: the measured seconds undercount the GPU time"}
    if flight is None or flight < 16:
        return {**none, **shown,
                "problem": f"mean calls in flight {flight if flight is None else round(flight, 1)} is below 16 (A2)"}
    return {**shown, "usd_per_step": rate * inf / steps, "problem": None}


def _b4_problem(pick: str, b4: dict | None, metas: dict) -> str | None:
    """Why B4 is not the picked model's own no-persona run (None when it is): label, variant, prompt commit, sample
    hash, served model and ``extra_body`` must all match the pick's full run."""
    if not b4 or not b4.get("meta"):
        return "no B4 provenance given (its label and run sidecar)"
    m4, mp = b4["meta"], metas.get(pick) or {}
    if b4.get("model") != pick or m4.get("model") != pick:
        return f"B4 is a run of {b4.get('model')!r}, not of the pick {pick!r}"
    if m4.get("variant") != "no_persona":
        return "B4's run is not variant no_persona"
    for k, what in (("prompt_commit", "prompt commit"), ("sample_hash", "sample hash"), ("extra_body", "extra_body"),
                    ("prompt_variant", "prompt variant"),
                    ("served_models", "served model id"), ("decoding", "decoding settings")):
        if m4.get(k) != mp.get(k):
            return f"B4's {what} differs from the pick's full run"
    return None


def _decide(models, met, baselines, n_boot, n_perm, seed, alpha, margin, level, gpu, b4=None, metas=None) -> dict:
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
        why = _b4_problem(pick, b4, metas or {})
        if why:
            d["persona_check"] = None
            d["persona_check_refused"] = why
            d["steps"].append(f"5 persona check: REFUSED, {why}")
        else:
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
    lab = f"*{score['label']}*"
    L = [f"# {title}", "", f"**{score['label']}**", "",
         LABEL_NOTE, "",
         f"Licence: {score['licence']}", "",
         f"Steps scored: {score['n_steps']} (uniform sample plus rare set), {score['n_users']} users; "
         f"{score['dropped_unaligned']} steps dropped because a predictor lacked them. No previous state is given to the "
         "model (each step is predicted independently under the true history). One greedy prediction per step. "
         "Invalid output counts as wrong. Intervals: " + INTERVAL_NOTE + ".",
         f"Prompt commit(s): {', '.join(score['prompt_commits']) or 'n/a (baselines only)'}", "",
         ] + (["**DEV RUN: scored on development data, not a Test 1 result.**", ""] if score.get("dev") else []) + [
         "## Primary: macro recall over six classes", "", lab, "",
         "| Predictor | Macro recall | 95% CI | Uniform accuracy | 95% CI | Invalid output | Transport failed | Resent after a transport error | GPU $/step (rule 4: inference window) | GPU $/step all-in (billed: warm-up + inference) | token-price $/step | mean in flight | s/step |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        p = P[n]
        L.append(f"| {n} | {_f(p['macro_recall'])} | {_f(p['macro_recall_ci95'][0])} to {_f(p['macro_recall_ci95'][1])} | "
                 f"{_f(p['uniform_accuracy'])} | {_f(p['uniform_accuracy_ci95'][0])} to {_f(p['uniform_accuracy_ci95'][1])} | "
                 f"{_f(p['invalid_rate'])} | {_f(p.get('transport_failed_rate'))} | {_f(p.get('transport_retried_rate'))} | "
                 f"{_usd(p.get('gpu_usd_per_step'))} | {_usd(p.get('gpu_usd_per_step_all_in'))} | {_usd(p['usd_per_step'])} | "
                 f"{_f(p.get('mean_in_flight'), False, 1)} | {_f(p['seconds_per_step'], False, 2)} |")
    thin = [f"{c} (n={v['support']})" for c, v in P[names[0]]["recall_by_class"].items() if v["support"] < 20] if names else []
    L += ["", f"Merged into `other` (fewer than 20 true steps, counted on the {score['merge_basis']}): "
          + (", ".join(c for c, m in score["mapping"].items() if m != c) or "none"),
          ("Classes with fewer than 20 scored steps (their recall is noisy): " + ", ".join(thin)) if thin else "", "",
          "## Per-class recall (uniform plus rare steps)", "", lab, "",
          "| Predictor | " + " | ".join(f"{c} (n={P[names[0]]['recall_by_class'][c]['support']})" for c in score["merged_classes"]) + " |",
          "|---|" + "---|" * len(score["merged_classes"])] if names else []
    for n in names:
        L.append(f"| {n} | " + " | ".join(_f(P[n]["recall_by_class"][c]["recall"]) for c in score["merged_classes"]) + " |")
    L += ["", "## Leave and purchase (precision on the uniform sample only; recall on uniform plus rare)", "", lab, "",
          "n/a = the predictor never predicted that class on the uniform sample, so precision (and F1) is undefined.", "",
          "| Predictor | leave P | leave R | leave F1 | purchase P | purchase R | purchase F1 |", "|---|---|---|---|---|---|---|"]
    for n in names:
        a, b = P[n]["leave"], P[n]["click_purchase"]
        L.append(f"| {n} | {_f(a['precision_uniform'])} | {_f(a['recall_all'])} | {_f(a['f1'])} | "
                 f"{_f(b['precision_uniform'])} | {_f(b['recall_all'])} | {_f(b['f1'])} |")
    L += ["", f"Purchase recall ceiling: {_f(PURCHASE_CEILING)} of true purchase clicks have no element in the observation "
          "(A4), so no model can select them.", "",
          "## Exact match (type and target), on the matchable subset only (A3)", "", lab, "",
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
    prep = [f"{m} prompts built in {P[m]['prep_seconds']:.0f}s (before the clock), inference window "
            f"{P[m]['inference_seconds']:.0f}s, billed {P[m]['wall_seconds']:.0f}s"
            for m in score["models"] if P[m].get("inference_seconds")]
    if prep:
        L += ["", "Run timing (rule 4's $/step uses the inference window only; the GPU budget clock runs from the first "
              "request, warm-up included, to the last reply; prompts are built before it starts): " + "; ".join(prep)]
    L += ["", "## Decision rule (section 3 with A3: 97.5% one-sided level, 3-point margin)", "", lab, ""]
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
        L += ["Measured GPU $/step for rule 4 (inference-window seconds x GPU rate / steps): "
              + ", ".join(f"{m} {_usd(c)}" for m, c in d["usd_per_step"].items()), ""]
    L += [f"- {s}" for s in d["steps"]] + ["", f"**Result: {d['result']}**", ""]
    ss = score.get("survey_subset")
    if ss:
        L += ["## Secondary (A1): users who have a survey", "", lab, "",
              f"{ss['n_users']} users, {ss['n_steps']} steps; the other {ss['n_users_without_survey']} users were given "
              "\"persona not available\". Secondary breakdown only: no decision uses it.", "",
              "| Predictor | Macro recall | 95% CI | Uniform accuracy | 95% CI |", "|---|---|---|---|---|"]
        for n in names:
            q = ss["predictors"][n]
            L.append(f"| {n} | {_f(q['macro_recall'])} | {_f(q['macro_recall_ci95'][0])} to {_f(q['macro_recall_ci95'][1])} | "
                     f"{_f(q['uniform_accuracy'])} | {_f(q['uniform_accuracy_ci95'][0])} to {_f(q['uniform_accuracy_ci95'][1])} |")
        pc = ss.get("persona_check")
        if pc:
            L += ["", f"Persona check on these users only: {pc['model']} vs B4, difference {_f(pc['estimate'])}, p={pc['p']:.4f}"
                  + (" (persona kept)" if pc["keep_persona"] else " (not significant)") + ". Secondary."]
        L += [""]
    return "\n".join(L)
