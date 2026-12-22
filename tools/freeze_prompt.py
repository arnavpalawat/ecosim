#!/usr/bin/env python3
"""Freeze and verify the prompt and decoding settings (pre-registration section 3: "frozen by commit hash").

    python3 tools/freeze_prompt.py freeze [--model-setting LABEL=JSON ...]   write docs/frozen_prompt.json
    python3 tools/freeze_prompt.py verify                                    exit 0 if nothing drifted, 1 otherwise

What is frozen (everything that decides what the model sees or may output; standard library only):
  FILES    whole files, hashed by content: prompts, state and action schemas, the page reader, the OPeRA page
           adapter and action mapping (history lines, ``can_go_back``), the persona sampler and its prior tables,
           the live shopper loop, the Test 2 goal list.
  SYMBOLS  single functions, classes, methods or module-level assignments (hashed by their source text) inside
           files that also hold scoring or run code, so a scorer fix after the freeze does not count as drift but a
           change to the prompt-building or request code does:
           ``opera_replay.py``  the replay path from a sampled step to the request: the persona (``_persona``), the
                                history lines (``_prompt_history``), the messages and schema (``prepare_step``,
                                ``prepare_session``, ``Prepared``), the call (``call_step``, ``replay_step``);
           ``llm_client.py``    the request body and what counts as a valid reply (``Config``, ``Client._post``,
                                ``Client.complete``, ``validate``, ``_TYPES``) and the per-step seed (``stable_hash``);
           ``transitions.py``   ``can_go_back`` (whether the live schema offers ``back``);
           ``baseline.py``      ``_history_item`` (the history line of a replayed step in a forked session).
  SETTINGS constants read from source with ``ast`` (never imported): Test 1 ``MAX_TOKENS``, ``DECODE_SEED``,
           ``PROMPT_VARIANT``, ``CAP_TOKENS``; the shopper session defaults and which of them a baseline pins
           (``_DEFAULT_SESSION``, ``SESSION_KEYS``); the Test 2 ``PERSONA_SEED``; plus any ``--model-setting`` you
           pass, e.g. ``qwen3-8b={"chat_template_kwargs":{"enable_thinking":false}}``.
Every name in these lists must exist: a missing file, symbol or constant is an error (``freeze`` exits 2, ``verify``
reports it as drift), never a silent skip. Not covered: the browser world (what a click does), the checker tier, and
the run machinery around the calls (concurrency, resume, the prepared-prompt files, which carry their own fingerprint).
``freeze`` refuses when any of those files (or the files' directories' tracked/untracked changes) is dirty. It records
the HEAD commit, so run it on the integrated ``main`` after the lead's merge (a merge that rewrites commits would
change the hash). It does not edit docs/PREREGISTRATION.md; it prints the line for section 9.
Test runners can call ``python3 tools/freeze_prompt.py verify`` first and refuse to start on a non-zero exit, or load
this file and call ``verify(root)``: the list of what drifted, empty when nothing did (``FreezeError`` when there is
no readable freeze record).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

FILES = [
    "ecosim/cognition/prompts.py",
    "ecosim/cognition/mental_state.py",
    "ecosim/config/action_config.py",
    "ecosim/world/page_reader.py",
    "stores/tamsin-hollow/goals.json",
    "ecosim/profile/opera_adapter.py",
    "ecosim/profile/opera_actions.py",
    "ecosim/profile/profile_sampler.py",
    "ecosim/policy/llm_policy.py",
]
FILE_GLOBS = ["ecosim/profile/priors/*.json"]
SYMBOLS = {
    "ecosim/evaluation/opera_replay.py": ["Prepared", "_persona", "_prompt_history", "prepare_step", "call_step",
                                          "replay_step", "prepare_session"],
    "ecosim/infrastructure/llm_client.py": ["stable_hash", "Config", "_TYPES", "validate", "Client._post",
                                            "Client.complete"],
    "ecosim/world/transitions.py": ["can_go_back"],
    "ecosim/simulation/baseline.py": ["_history_item"],
}
CONSTANTS = {
    "ecosim/evaluation/opera_replay.py": ["MAX_TOKENS", "DECODE_SEED", "PROMPT_VARIANT"],
    "ecosim/profile/opera_adapter.py": ["CAP_TOKENS"],
    "ecosim/simulation/baseline.py": ["SESSION_KEYS", "_DEFAULT_SESSION"],
    "ecosim/evaluation/test2.py": ["PERSONA_SEED"],
}
FROZEN_PATH = "docs/frozen_prompt.json"


class FreezeError(Exception):
    pass


def _git(root: Path, *args: str) -> str:
    p = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if p.returncode != 0:
        raise FreezeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_list(root: Path) -> list[str]:
    out = list(FILES)
    for g in FILE_GLOBS:
        out += sorted(str(p.relative_to(root)) for p in root.glob(g))
    return out


def _names(n: ast.AST) -> list[str]:
    """The names a statement binds: a def or class, or the plain targets of an assignment."""
    if getattr(n, "name", None):
        return [n.name]
    targets = [n.target] if isinstance(n, ast.AnnAssign) else getattr(n, "targets", []) if isinstance(n, ast.Assign) else []
    return [t.id for t in targets if isinstance(t, ast.Name)]


def _find(tree: ast.AST, dotted: str):
    nodes = list(getattr(tree, "body", []))
    node = None
    for part in dotted.split("."):
        node = next((n for n in nodes if part in _names(n)), None)
        if node is None:
            return None
        nodes = list(getattr(node, "body", []))
    return node


def _source(root: Path, rel: str) -> str:
    p = root / rel
    if not p.is_file():
        raise FreezeError(f"missing prompt file: {rel}")
    return p.read_text()


def _symbol_hash(root: Path, rel: str, dotted: str) -> str:
    src = _source(root, rel)
    node = _find(ast.parse(src), dotted)
    if node is None:
        raise FreezeError(f"{rel}: symbol {dotted} not found")
    return _sha(ast.get_source_segment(src, node).encode())


def _constant(root: Path, rel: str, name: str):
    """A module-level constant's value; names bound earlier in the same file (``DECODE_SEED = SAMPLE_SEED``) resolve."""
    known: dict = {}

    def ev(node):
        if isinstance(node, ast.Name) and node.id in known:
            return known[node.id]
        if isinstance(node, ast.Dict):
            return {ev(k): ev(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, (ast.Tuple, ast.List)):
            return [ev(e) for e in node.elts]
        return ast.literal_eval(node)

    for n in ast.parse(_source(root, rel)).body:
        targets = [n.target] if isinstance(n, ast.AnnAssign) else getattr(n, "targets", [])
        for t in targets:
            if isinstance(getattr(t, "id", None), str) and getattr(n, "value", None) is not None:
                try:
                    known[t.id] = ev(n.value)
                except ValueError:
                    continue
    if name not in known:
        raise FreezeError(f"{rel}: constant {name} not found or not a literal")
    return known[name]


def compute(root: Path, model_settings: dict | None = None) -> dict:
    """Content hashes, symbol hashes and settings, from the working tree."""
    files = {}
    for rel in _file_list(root):
        p = root / rel
        if not p.is_file():
            raise FreezeError(f"missing prompt file: {rel}")
        files[rel] = _sha(p.read_bytes())
    symbols = {f"{rel}::{s}": _symbol_hash(root, rel, s) for rel, names in SYMBOLS.items() for s in names}
    settings = {f"{rel}::{n}": _constant(root, rel, n) for rel, names in CONSTANTS.items() for n in names}
    settings["model_settings"] = model_settings or {}
    return {"files": files, "symbols": symbols, "settings": settings}


def content_hash(c: dict) -> str:
    return _sha(json.dumps(c, sort_keys=True, separators=(",", ":")).encode())


def _dirty(root: Path) -> list[str]:
    paths = _file_list(root) + list(SYMBOLS) + list(CONSTANTS)
    out = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *dict.fromkeys(paths))
    return [line[3:] for line in out.splitlines()]


def cmd_freeze(root: Path, model_settings: dict) -> int:
    dirty = _dirty(root)
    if dirty:
        print("REFUSED: uncommitted changes in prompt files: " + ", ".join(dirty), file=sys.stderr)
        return 1
    c = compute(root, model_settings)
    record = {"commit": _git(root, "rev-parse", "HEAD").strip(), "content_hash": content_hash(c), **c,
              "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (root / FROZEN_PATH).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"wrote {FROZEN_PATH} (commit it; it is not part of the hash)")
    print("Add to docs/PREREGISTRATION.md section 9:")
    print(f"- **Prompt freeze ({record['time'][:10]}):** prompt and settings frozen at commit `{record['commit'][:12]}`, "
          f"content hash `{record['content_hash'][:16]}`; `tools/freeze_prompt.py verify` checks it. "
          f"Settings: max_tokens {c['settings']['ecosim/evaluation/opera_replay.py::MAX_TOKENS']}, greedy, seed "
          f"{c['settings']['ecosim/evaluation/opera_replay.py::DECODE_SEED']}, page cap "
          f"{c['settings']['ecosim/profile/opera_adapter.py::CAP_TOKENS']} tokens.")
    return 0


def load_record(root: Path) -> dict:
    """The freeze record. ``FreezeError`` when it is missing, not JSON, or not a record this tool wrote."""
    path = Path(root) / FROZEN_PATH
    if not path.is_file():
        raise FreezeError(f"{FROZEN_PATH} not found (run freeze)")
    try:
        rec = json.loads(path.read_text())
    except ValueError as e:
        raise FreezeError(f"{FROZEN_PATH} is not JSON: {e}") from None
    ok = isinstance(rec, dict) and all(isinstance(rec.get(k), dict) for k in ("files", "symbols", "settings")) \
        and all(isinstance(rec.get(k), str) and rec[k] for k in ("commit", "content_hash"))
    if not ok:
        raise FreezeError(f"{FROZEN_PATH} is not a freeze record (commit, content_hash, files, symbols, settings)")
    return rec


def verify(root) -> list[str]:
    """What drifted since the freeze: one line per file, symbol or setting that changed, was added to the tool's
    lists or was removed from them, or that the tool names but the tree no longer has. Empty: nothing drifted.
    ``FreezeError`` when there is no readable freeze record."""
    root = Path(root)
    rec = load_record(root)
    try:
        now = compute(root, rec["settings"].get("model_settings"))
    except FreezeError as e:
        return [str(e)]
    bad = []
    for section in ("files", "symbols", "settings"):
        old, new = rec[section], now[section]
        for k in sorted(set(old) | set(new)):
            if old.get(k) != new.get(k):
                bad.append(f"{section[:-1] if section != 'settings' else 'setting'} {k}: "
                           f"{'changed' if k in old and k in new else 'added' if k in new else 'removed'}")
    return bad


def cmd_verify(root: Path) -> int:
    try:
        rec = load_record(root)
    except FreezeError as e:
        print(f"DRIFT: {e}", file=sys.stderr)
        return 1
    bad = verify(root)
    if bad:
        print("DRIFT since the freeze at commit " + rec["commit"][:12] + ":\n  " + "\n  ".join(bad), file=sys.stderr)
        return 1
    print(f"OK: prompt and settings match the freeze (commit {rec['commit'][:12]}, hash {rec['content_hash'][:16]})")
    return 0


def main(argv=None, root: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", help="repository root (default: the repo this script lives in)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--model-setting", action="append", default=[], metavar="LABEL=JSON")
    sub.add_parser("verify")
    a = ap.parse_args(argv)
    root = root or (Path(a.root) if a.root else None) or Path(_git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel").strip())
    try:
        if a.cmd == "verify":
            return cmd_verify(root)
        ms = {}
        for item in a.model_setting:
            label, _, raw = item.partition("=")
            ms[label] = json.loads(raw)
        return cmd_freeze(root, ms)
    except (FreezeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
