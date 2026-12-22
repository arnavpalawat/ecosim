"""SFT data builder (micro-phase 6.1, speculative). Design and numbers: docs/training.md.

RESEARCH ONLY. The examples are built from OPeRA (research data, CC BY 4.0, research purposes only). A model trained
on them is research-only and can never ship. Nothing written here may be committed: output goes only under
``<data dir>/train/`` (``data/`` is git-ignored). No model is called; nothing here trains anything.

    build_examples(users, *, variant="actions_only", ...)      -> [example]          (in memory; small user sets)
    iter_examples(users, ...)                                  -> generator of example dicts (streaming)
    write_dataset(name, users, ...)                            -> manifest dict      (JSONL + meta + manifest on disk)
    leakage_check(examples, held_out_users)                    -> number checked, or LeakageError
    make_fold_file(path, train_users, held_out_users, test1_reported=...)   the only way past the Test 1 guard
    kfold_users(users, k, seed)                                -> [(train_users, held_out_users)]
    schema_valid(value, schema)                                -> bool (the repo's schema subset)

EXAMPLE  ``{"messages": [system, user(page), user(persona/history/instruction), assistant(JSON)], "meta": {...}}``.
The first three messages are exactly what ``opera_replay.prepare_step`` builds for the same step (it is called, not
copied), so a training prompt and a Test 1 prompt cannot drift. The assistant message is ``{"state", "action"}`` in
the shopper's output format (``prompts.parse_step`` accepts it and the step's ``step_schema`` validates it).

GUARD. The 44 Test 1 test users must not appear in training data. Without a fold file, ``build_examples`` accepts only
the 10 tuning users of the pre-registered split. A fold file (``make_fold_file``) is accepted only if it records
``test1_reported: true``; it is created only with that acknowledgement. This is a procedural guard (a file can be
forged by hand): its job is to make using test users a deliberate act, which the human must authorise first.

TARGETS (``unresolved=``). OPeRA records what was clicked; only some clicks resolve to an element we list (about half
of clicks), and scrolls carry pixels, never a section.
  ``"drop"`` (default): keep a step only when its true action can be written exactly: a click or search whose target
      resolves to a legal element, a ``back``, a ``leave``. Scroll steps are dropped (no truthful ``scroll_to`` target).
  ``"type_only"``: as ``drop``, plus keep scroll steps with a PLACEHOLDER target (first legal section, document order),
      flagged ``meta.target_placeholder`` so training can mask the target tokens. Unresolved clicks/searches are
      still dropped: a fake element would teach wrong clicks.
No class is reweighted or duplicated. The manifest reports the class mix before (every mapped step) and after.

Standard library plus the repo; deterministic (sorted users and sessions, recorded step order, no timestamps in the
examples).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from ecosim.cognition.mental_state import MentalState
from ecosim.cognition.prompts import (INSTRUCTION, MAX_HISTORY, SYSTEM_TEXT, SYSTEM_TEXT_NO_PERSONA, parse_step)
from ecosim.config.action_config import (BACK, CLICK, LEAVE, SCROLL_TO, SEARCH, SEARCH_MAX, Action, IllegalAction,
                                         legal_actions, validate)
from ecosim.evaluation import opera_replay as _replay
from ecosim.profile import opera_adapter as _adapter
from ecosim.profile import opera_loader as _loader
from ecosim.profile.opera_actions import history_items, mapped_steps

__all__ = [
    "build_examples", "iter_examples", "write_dataset", "leakage_check", "LeakageChecker", "LeakageError",
    "TestUserRefused", "make_fold_file", "load_fold_file", "kfold_users", "schema_valid", "VARIANTS", "UNRESOLVED",
    "LABEL", "RESEARCH_ONLY_NOTICE", "BuildReport",
]

VARIANTS = ("actions_only",)          # target style; a mental-state variant is 6.2's job
UNRESOLVED = ("drop", "type_only")
LABEL = "OPeRA, 54 Amazon shoppers, research data; training examples (research-only, cannot ship)"
RESEARCH_ONLY_NOTICE = ("RESEARCH ONLY: built from OPeRA. Any model trained on this data is research-only and "
                        "must not ship. Do not commit this data or anything derived from it.")
FOLD_KIND = "ecosim.phase6.fold"
_TRAIN_SUBDIR = "train"


class TestUserRefused(Exception):
    """Training data was requested for a Test 1 test user (or an unlisted user) without a valid fold file."""
    __test__ = False  # not a pytest class


class LeakageError(AssertionError):
    """An example would let a held-out user, or the target itself, into the training input."""


# ------------------------------------------------------------------------------------------- the split guard


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _body(fold: dict) -> dict:
    return {k: v for k, v in fold.items() if k != "body_sha256"}


def make_fold_file(path, train_users: Sequence[str], held_out_users: Sequence[str], *, test1_reported: bool,
                   split: dict | None = None, data_dir=None, note: str = "") -> dict:
    """Write a fold file. Refuses unless ``test1_reported`` is True (the caller's acknowledgement that Test 1 is
    finished and reported). Users must be known (in the pre-registered split), non-empty and disjoint."""
    if test1_reported is not True:
        raise TestUserRefused("a fold file may be created only after Test 1 is finished and reported "
                              "(pass test1_reported=True / --test1-reported)")
    sp = split or _loader.split(data_dir)
    known = set(sp["tuning"]) | set(sp["test"])
    train, held = sorted(set(train_users)), sorted(set(held_out_users))
    if not train or not held:
        raise ValueError("a fold needs training users and held-out users")
    if set(train) & set(held):
        raise ValueError("train and held-out users overlap")
    if not (set(train) | set(held)) <= known:
        raise ValueError("a fold names users that are not in the pre-registered split")
    fold = {"kind": FOLD_KIND, "test1_reported": True, "train_users": train, "held_out_users": held,
            "base_split_hash": sp["hash"], "licence": _loader.LICENCE, "note": note}
    fold["body_sha256"] = _sha(_body(fold))
    Path(path).write_text(json.dumps(fold, indent=1))
    return fold


def load_fold_file(path, *, split: dict | None = None, data_dir=None) -> dict:
    """Read and verify a fold file (kind, acknowledgement, hash, disjointness, same base split)."""
    try:
        fold = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise TestUserRefused(f"unreadable fold file: {type(e).__name__}") from e
    if not isinstance(fold, dict) or fold.get("kind") != FOLD_KIND:
        raise TestUserRefused("not a fold file")
    if fold.get("test1_reported") is not True:
        raise TestUserRefused("fold file does not record the Test 1 acknowledgement")
    if fold.get("body_sha256") != _sha(_body(fold)):
        raise TestUserRefused("fold file does not match its own hash")
    train, held = fold.get("train_users"), fold.get("held_out_users")
    if not (isinstance(train, list) and isinstance(held, list) and train and held) or set(train) & set(held):
        raise TestUserRefused("fold file lists overlapping or empty user sets")
    sp = split or _loader.split(data_dir)
    if fold.get("base_split_hash") != sp["hash"]:
        raise TestUserRefused("fold file was made for a different split")
    return fold


def kfold_users(users: Sequence[str], k: int, seed: int = _loader.SPLIT_SEED) -> list[tuple[list[str], list[str]]]:
    """Leave-users-out folds: every user is held out in exactly one fold. Deterministic."""
    ids = sorted(set(users))
    if not 2 <= k <= len(ids):
        raise ValueError("k must be between 2 and the number of users")
    random.Random(f"{seed}|kfold|{k}").shuffle(ids)
    folds = [sorted(ids[i::k]) for i in range(k)]
    return [(sorted(set(ids) - set(f)), f) for f in folds]


def _authorise(users: Sequence[str], split: dict, fold_file) -> tuple[list[str], set[str], dict]:
    """(users to build, held-out users, provenance). Raises TestUserRefused."""
    ids = sorted(set(users))
    if not ids or len(ids) != len(list(users)):
        raise ValueError("users must be a non-empty list without duplicates")
    if fold_file is None:
        bad = [u for u in ids if u not in set(split["tuning"])]
        if bad:
            raise TestUserRefused(
                f"{len(bad)} of {len(ids)} users are not pre-registered tuning users (Test 1 test users are never "
                "used for training without a fold file made after Test 1 was reported)")
        return ids, set(split["test"]), {"source": "tuning_split", "split_hash": split["hash"]}
    fold = load_fold_file(fold_file, split=split)
    bad = [u for u in ids if u not in set(fold["train_users"])]
    if bad:
        raise TestUserRefused(f"{len(bad)} of {len(ids)} users are not training users of the fold file")
    return ids, set(fold["held_out_users"]), {"source": "fold_file", "fold_sha256": fold["body_sha256"],
                                              "split_hash": split["hash"], "n_held_out": len(fold["held_out_users"])}


# ------------------------------------------------------------------------------------------- schema subset check


def schema_valid(v: Any, s: dict) -> bool:
    """The subset of JSON Schema the repo uses (oneOf, type, enum, const, properties, required, additionalProperties,
    integer min/max, string length, array items and length). No third-party validator is installed."""
    if "oneOf" in s:
        return sum(schema_valid(v, b) for b in s["oneOf"]) == 1
    if "const" in s and v != s["const"]:
        return False
    if "enum" in s and v not in s["enum"]:
        return False
    t = s.get("type")
    if t == "object":
        if not isinstance(v, dict):
            return False
        props = s.get("properties", {})
        if any(k not in v for k in s.get("required", [])):
            return False
        if s.get("additionalProperties") is False and set(v) - set(props):
            return False
        return all(schema_valid(v[k], p) for k, p in props.items() if k in v)
    if t == "array":
        return (isinstance(v, list) and s.get("minItems", 0) <= len(v) <= s.get("maxItems", 10**9)
                and all(schema_valid(x, s.get("items", {})) for x in v))
    if t == "string":
        return isinstance(v, str) and s.get("minLength", 0) <= len(v) <= s.get("maxLength", 10**9)
    if t == "integer":
        return (isinstance(v, int) and not isinstance(v, bool)
                and s.get("minimum", -10**18) <= v <= s.get("maximum", 10**18))
    return True


# ------------------------------------------------------------------------------------------- leakage check


class LeakageChecker:
    """Incremental form of ``leakage_check`` (the writer streams). Raises ``LeakageError`` on the first violation."""

    def __init__(self, held_out_users: Iterable[str]):
        self.held = set(held_out_users)
        self.seen: set[tuple] = set()
        self.n = 0

    def check(self, ex: dict) -> None:
        m = ex.get("meta") or {}
        uid, key = m.get("user_id"), (m.get("session_id"), m.get("index"))
        if uid is None or key[0] is None or key[1] is None:
            raise LeakageError("example has no user/session/step in its meta, so it cannot be checked")
        if uid in self.held:
            raise LeakageError("an example comes from a held-out user")
        if key in self.seen:
            raise LeakageError("the same step appears twice")
        self.seen.add(key)
        # the history may only hold rows before the target's own row
        last, n_hist = m.get("history_last_index"), m.get("n_history", 0)
        if last is not None and last >= m["index"]:
            raise LeakageError("the history reaches the target step")
        # and the prompt must show exactly that history: its last numbered line is the n_history-th
        msgs = ex.get("messages") or []
        if len(msgs) < 3:
            raise LeakageError("example has no prompt messages")
        lines = [ln for ln in msgs[2]["content"].split("\n") if _is_hist_line(ln)]
        if n_hist == 0 and lines:
            raise LeakageError("the prompt shows history that the meta does not record")
        if n_hist:
            if not lines or int(lines[-1].split(".", 1)[0]) != n_hist or len(lines) > MAX_HISTORY:
                raise LeakageError("the prompt's history does not match the recorded history (an extra or missing step)")
        self.n += 1


def _is_hist_line(ln: str) -> bool:
    head = ln.split(". ", 1)
    return len(head) == 2 and head[0].isdigit()


def leakage_check(examples: Iterable[dict], held_out_users: Iterable[str]) -> int:
    """Assert that no held-out user's session contributes, that no step appears twice, and that no example's input
    contains its own target step through the history. Returns the number of examples checked."""
    c = LeakageChecker(held_out_users)
    for ex in examples:
        c.check(ex)
    return c.n


# ------------------------------------------------------------------------------------------- one step -> target


class BuildReport:
    """Aggregates only: no ids, no content."""

    def __init__(self) -> None:
        self.before: Counter = Counter()      # every mapped step of the requested users, by true type
        self.after: Counter = Counter()       # examples emitted, by true type
        self.dropped: Counter = Counter()     # (reason) -> n
        self.dropped_by_type: Counter = Counter()
        self.placeholder = 0
        self.truncated = 0
        self.in_tokens: list[int] = []
        self.out_tokens: list[int] = []
        self.per_user: dict[str, int] = {}

    def to_dict(self) -> dict:
        def mix(c: Counter) -> dict:
            n = sum(c.values())
            return {"n": n, "by_type": dict(sorted(c.items())),
                    "share": {k: round(v / n, 4) for k, v in sorted(c.items())} if n else {}}
        return {"before": mix(self.before), "after": mix(self.after), "dropped": dict(sorted(self.dropped.items())),
                "dropped_by_type": dict(sorted(self.dropped_by_type.items())),
                "examples_with_placeholder_target": self.placeholder, "examples_with_truncated_page": self.truncated,
                "input_tokens_est": _dist(self.in_tokens), "target_tokens_est": _dist(self.out_tokens),
                "examples_per_user": _dist(sorted(self.per_user.values())),
                "token_note": "estimate: characters / 4, the page reader's own estimate (no tokenizer is loaded)"}


def _dist(xs: Sequence[int]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]
    return {"n": len(s), "min": s[0], "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "p95": q(0.95),
            "max": s[-1], "mean": round(sum(s) / len(s), 1), "total": sum(s)}


def _tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def _first_legal(action_for, p, can_go_back: bool):
    for eid in (p.match_ids or []):
        a = action_for(eid)
        try:
            validate(a, p.obs, can_go_back=can_go_back)
            return a
        except IllegalAction:
            continue
    return None


def _target_action(p, mapped, unresolved: str, data_dir) -> tuple[Action | None, str | None, bool]:
    """(action, drop reason, placeholder). The action is the true step written as our Action, or None."""
    true, idx = mapped.truth, mapped.index
    can_back = idx > 0
    if true == "leave":
        return Action(LEAVE), None, False
    if true == "back":
        return (Action(BACK), None, False) if can_back else (None, "back_without_history", False)
    if true == "scroll_to":
        if unresolved != "type_only":
            return None, "scroll_has_no_section_target", False
        secs = legal_actions(p.obs, can_go_back=can_back).scroll_to
        return (Action(SCROLL_TO, target=secs[0]), None, True) if secs else (None, "no_section_to_scroll_to", False)
    # click_purchase / click_other / search name an element of the page
    if not p.match_ids:
        status, _ = _adapter.diagnose(mapped.row, p.obs)
        return None, f"unresolved_{status}", False
    if true == "search":
        items = history_items(mapped.session_id, idx + 1, data_dir=data_dir)
        item = items[-1] if items and items[-1].index == idx else None
        text = (item.action.text or "").strip() if item is not None else ""
        if not 1 <= len(text) <= SEARCH_MAX:
            return None, "search_text_unknown", False
        a = _first_legal(lambda eid: Action(SEARCH, target=eid, text=text), p, can_back)
    else:
        a = _first_legal(lambda eid: Action(CLICK, target=eid), p, can_back)
    return (a, None, False) if a is not None else (None, "target_not_a_legal_action", False)


def _state_json() -> dict:
    return MentalState.initial().to_dict()   # variant "actions_only": the minimal valid state, constant


def _prompt_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _prompt_hash(prompt_variant: str) -> str:
    text = SYSTEM_TEXT if prompt_variant == "full" else SYSTEM_TEXT_NO_PERSONA
    return hashlib.sha256((text + "\n" + INSTRUCTION).encode()).hexdigest()


# ------------------------------------------------------------------------------------------- building


def iter_examples(users: Sequence[str], *, variant: str = "actions_only", prompt_variant: str = "full",
                  unresolved: str = "drop", split: dict | None = None, fold_file=None, data_dir=None,
                  report: BuildReport | None = None) -> Iterator[dict]:
    """Yield one example per kept step, users in sorted order, sessions in sorted id order, steps in recorded order.
    Refuses (``TestUserRefused``) before reading any step if a user is not allowed. ``report`` collects aggregates."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}")
    if unresolved not in UNRESOLVED:
        raise ValueError(f"unresolved must be one of {list(UNRESOLVED)}")
    sp = split or _loader.split(data_dir)
    ids, _, _ = _authorise(users, sp, fold_file)          # the guard: nothing below runs for a refused user
    rep = report if report is not None else BuildReport()
    by_user: dict[str, list[str]] = {}
    for s in _loader.sessions(data_dir):
        by_user.setdefault(s["user_id"], []).append(s["session_id"])
    surveys = _replay._survey_map(data_dir)
    state = _state_json()
    for uid in ids:
        persona = _replay._persona(surveys.get(uid), uid) if prompt_variant == "full" else None
        for sid in sorted(by_user.get(uid, [])):
            for m in mapped_steps(sid, data_dir=data_dir):
                rep.before[m.truth] += 1
                if not (m.row.get("simplified_html") or "").strip():
                    rep.dropped["no_page_recorded"] += 1
                    rep.dropped_by_type[m.truth] += 1
                    continue
                history = history_items(sid, m.index, data_dir=data_dir)
                entry = {"key": f"{sid}:{m.index}", "session_id": sid, "index": m.index, "user_id": uid, "true": m.truth}
                p = _replay.prepare_step(entry, m, history, persona, prompt_variant)   # THE replay prompt
                action, reason, placeholder = _target_action(p, m, unresolved, data_dir)
                if action is None:
                    rep.dropped[reason] += 1
                    rep.dropped_by_type[m.truth] += 1
                    continue
                payload = {"state": state, "action": action.to_dict()}
                _, parsed = parse_step(payload)                                   # same parser as inference
                assert parsed == action
                validate(action, p.obs, can_go_back=m.index > 0)
                if not schema_valid(payload, p.schema):
                    raise AssertionError("built target does not satisfy step_schema")  # a builder bug, never data
                target = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
                rep.after[m.truth] += 1
                rep.placeholder += placeholder
                rep.truncated += bool(p.truncated)
                rep.in_tokens.append(sum(_tokens(x["content"]) for x in p.messages))
                rep.out_tokens.append(_tokens(target))
                rep.per_user[uid] = rep.per_user.get(uid, 0) + 1
                yield {
                    "messages": [*p.messages, {"role": "assistant", "content": target}],
                    "meta": {"user_id": uid, "session_id": sid, "index": m.index, "true": m.truth,
                             "n_history": len(history), "history_last_index": history[-1].index if history else None,
                             "target_placeholder": placeholder, "truncated": bool(p.truncated),
                             "prompt_variant": prompt_variant, "variant": variant},
                }


def build_examples(users: Sequence[str], *, variant: str = "actions_only", prompt_variant: str = "full",
                   unresolved: str = "drop", split: dict | None = None, fold_file=None, data_dir=None,
                   report: BuildReport | None = None) -> list[dict]:
    """All examples for ``users`` in memory (a tuning-sized set is about 100 MB; use ``write_dataset`` for more).
    Leakage-checked against the held-out users before it returns."""
    sp = split or _loader.split(data_dir)
    _, held, _ = _authorise(users, sp, fold_file)
    out = list(iter_examples(users, variant=variant, prompt_variant=prompt_variant, unresolved=unresolved, split=sp,
                             fold_file=fold_file, data_dir=data_dir, report=report))
    leakage_check(out, held)
    return out


# ------------------------------------------------------------------------------------------- writing


def _train_dir(data_dir) -> Path:
    return (Path(data_dir) if data_dir else _loader.default_data_dir()) / _TRAIN_SUBDIR


def write_dataset(name: str, users: Sequence[str], *, variant: str = "actions_only", prompt_variant: str = "full",
                  unresolved: str = "drop", split: dict | None = None, fold_file=None, data_dir=None) -> dict:
    """Stream the examples to ``<data dir>/train/<name>/`` (``messages.jsonl``: chat messages only, the format
    fine-tuning tools take; ``meta.jsonl``: line-aligned audit fields; ``manifest.json``). Leakage-checked as it goes.
    Returns the manifest (aggregates only)."""
    if not name or name != Path(name).name or name.startswith("."):
        raise ValueError("name must be a plain directory name")
    sp = split or _loader.split(data_dir)
    ids, held, prov = _authorise(users, sp, fold_file)
    out_dir = _train_dir(data_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rep, chk = BuildReport(), None
    chk = LeakageChecker(held)
    tmp = {k: out_dir / f".{k}.tmp{os.getpid()}" for k in ("messages.jsonl", "meta.jsonl")}
    hashes = {k: hashlib.sha256() for k in tmp}
    try:
        with open(tmp["messages.jsonl"], "wb") as fm, open(tmp["meta.jsonl"], "wb") as fx:
            for ex in iter_examples(ids, variant=variant, prompt_variant=prompt_variant, unresolved=unresolved,
                                    split=sp, fold_file=fold_file, data_dir=data_dir, report=rep):
                chk.check(ex)
                for f, key, obj in ((fm, "messages.jsonl", {"messages": ex["messages"]}), (fx, "meta.jsonl", ex["meta"])):
                    line = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                    hashes[key].update(line)
                    f.write(line)
        for k, t in tmp.items():
            os.replace(t, out_dir / k)
    finally:
        for t in tmp.values():
            t.unlink(missing_ok=True)
    manifest = {
        "research_only": True, "notice": RESEARCH_ONLY_NOTICE, "label": LABEL, "licence": _loader.LICENCE,
        "variant": variant, "prompt_variant": prompt_variant, "unresolved": unresolved,
        "prompt_commit": _prompt_commit(), "prompt_sha256": _prompt_hash(prompt_variant),
        "page_cap_tokens": _adapter.CAP_TOKENS, "provenance": prov,
        "n_users": len(ids), "users_sha256": _sha(ids), "n_held_out_users": len(held),
        "n_examples": chk.n, "leakage_checked": chk.n, "report": rep.to_dict(),
        "files": {k: {"sha256": h.hexdigest()} for k, h in hashes.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


# ------------------------------------------------------------------------------------------- CLI (counts only)


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="6.1 SFT data builder. RESEARCH ONLY (OPeRA). Prints counts only.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write a dataset under <data dir>/train/<name>/")
    b.add_argument("--name", required=True)
    b.add_argument("--fold-file", help="a fold file made after Test 1 was reported; builds its training users")
    b.add_argument("--unresolved", choices=UNRESOLVED, default="drop")
    f = sub.add_parser("make-fold", help="write leave-users-out fold files (needs --test1-reported)")
    f.add_argument("--out-dir", required=True)
    f.add_argument("--k", type=int, default=6)
    f.add_argument("--test1-reported", action="store_true",
                   help="acknowledge that Test 1 is finished and reported (the human has authorised Phase 6)")
    a = ap.parse_args(argv)
    sp = _loader.split()
    if a.cmd == "make-fold":
        if not a.test1_reported:
            ap.error("refusing: pass --test1-reported only after Test 1 is finished and reported")
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, (tr, ho) in enumerate(kfold_users(sp["tuning"] + sp["test"], a.k)):
            make_fold_file(out / f"fold{i}.json", tr, ho, test1_reported=True, split=sp)
        print(f"wrote {a.k} fold files")
        return 0
    if a.fold_file:
        fold = load_fold_file(a.fold_file, split=sp)
        users_ = fold["train_users"]
    else:
        users_ = sp["tuning"]
    m = write_dataset(a.name, users_, unresolved=a.unresolved, split=sp, fold_file=a.fold_file)
    print(json.dumps({"n_examples": m["n_examples"], "after": m["report"]["after"], "before": m["report"]["before"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
