#!/usr/bin/env python3
"""ctx: shared context for coding agents (spec: docs/ctx.md). Python 3.11 stdlib only."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

AGENT_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,63}$")
TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"
STAMP_FMT = "%Y%m%dT%H%M%SZ"
BRIEF_CAP = 40_000
TRUNC_MARKER = "[truncated: run ctx brief --handoffs 1 or read .context/handoffs/]"
DEFAULT_TTL = 120
PATH_SUFFIXES = (".py", ".md", ".json", ".toml", ".ts", ".js", ".html")


class CtxError(Exception):
    """Usage or environment error (exit 2)."""


# --------------------------------------------------------------------------- helpers

def now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def fmt(dt: datetime) -> str:
    return dt.strftime(TIME_FMT)


def parse_time(s: str) -> datetime:
    return datetime.strptime(s, TIME_FMT).replace(tzinfo=timezone.utc)


def git(*args: str) -> str | None:
    """Run a read-only git command in the cwd; stdout stripped, or None on failure."""
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True)
    except (OSError, ValueError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip()


def context_root() -> Path:
    env = os.environ.get("CTX_DIR")
    if env:
        return Path(env)
    common = git("rev-parse", "--path-format=absolute", "--git-common-dir")
    if not common:
        raise CtxError("not inside a git repository (and CTX_DIR is not set)")
    p = Path(common)
    if p.name != ".git":
        raise CtxError("bare or unusual git repository; cannot locate main checkout (set CTX_DIR)")
    return p.parent / ".context"


def worktree_top() -> str:
    """Absolute worktree top ('' if there is no git worktree)."""
    return git("rev-parse", "--show-toplevel") or ""


def base_dir() -> str:
    return worktree_top() or os.getcwd()


def one_line(s: str | None) -> str:
    """Collapse whitespace (incl. newlines) so user text can't inject header lines or break tables."""
    return " ".join((s or "").split())


def normalise_path(raw: str) -> str:
    if not raw.strip():
        # An unset shell variable ("$FILE") must not silently become a whole-repo claim; use "." for that.
        raise CtxError("empty path (use '.' to mean the whole repo)")
    top = os.path.realpath(base_dir())
    full = os.path.realpath(os.path.join(os.getcwd(), raw))
    rel = os.path.relpath(full, top)
    parts = rel.replace(os.sep, "/").split("/")
    if parts[0] == "..":
        raise CtxError(f"path escapes the worktree: {raw}")
    if rel == ".":
        return ""
    return "/".join(p for p in parts if p not in ("", "."))


def same_path(a: str, b: str) -> bool:
    # Case-folded: on case-insensitive filesystems (macOS APFS default) Foo.py and foo.py are one file.
    # On case-sensitive ones this can only produce a false conflict, never a missed one.
    return a.casefold() == b.casefold()


def overlaps(a: str, b: str) -> bool:
    a, b = a.casefold(), b.casefold()
    return a == b or a == "" or b == "" or b.startswith(a + "/") or a.startswith(b + "/")


def display(p: str) -> str:
    return p if p else "."


def resolve_agent(arg: str | None) -> str:
    agent = arg if arg else os.environ.get("CTX_AGENT")
    if not agent:
        raise CtxError("agent id required: pass --as ID or set CTX_AGENT")
    if not AGENT_RE.match(agent):
        raise CtxError(f"invalid agent id {agent!r} (must match {AGENT_RE.pattern})")
    return agent


def branch_name() -> str:
    return git("rev-parse", "--abbrev-ref", "HEAD") or ""


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


@contextlib.contextmanager
def locked(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "a") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


# --------------------------------------------------------------------------- claims store

class MalformedClaims(Exception):
    pass


def load_claims(root: Path) -> list[dict]:
    """Missing/empty file -> []. Malformed -> MalformedClaims (never reset)."""
    p = root / "claims.json"
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as e:
        raise MalformedClaims(str(e)) from e
    if not text.strip():
        return []
    try:
        data = json.loads(text)
    except ValueError as e:
        raise MalformedClaims(str(e)) from e
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        raise MalformedClaims("expected {'version': 1, 'claims': [...]}")
    for c in data["claims"]:
        if not isinstance(c, dict):
            raise MalformedClaims("claim is not an object")
        for k in ("path", "agent", "expires_at"):
            if not isinstance(c.get(k), str):
                raise MalformedClaims(f"claim missing string field {k!r}")
        try:
            parse_time(c["expires_at"])
        except ValueError as e:
            raise MalformedClaims(f"bad expires_at {c['expires_at']!r}") from e
    return data["claims"]


def load_claims_or_exit(root: Path) -> list[dict]:
    try:
        return load_claims(root)
    except MalformedClaims as e:
        raise CtxError(f"claims.json is malformed: {e}") from e


def save_claims(root: Path, claims: list[dict]) -> None:
    atomic_write(root / "claims.json",
                 json.dumps({"version": 1, "claims": claims}, indent=2) + "\n")


def is_expired(c: dict, now: datetime) -> bool:
    return parse_time(c["expires_at"]) <= now


# --------------------------------------------------------------------------- commands

def cmd_claim(args) -> int:
    agent = resolve_agent(args.agent)
    ttl = args.ttl
    if not 1 <= ttl <= 1440:
        raise CtxError("--ttl must be between 1 and 1440 minutes")
    paths = list(dict.fromkeys(normalise_path(p) for p in args.paths))
    root = context_root()
    now = now_utc()
    expires = fmt(now + timedelta(minutes=ttl))
    branch, wt = branch_name(), worktree_top()
    with locked(root):
        claims = [c for c in load_claims_or_exit(root) if not is_expired(c, now)]
        conflicts = []
        for p in paths:
            for c in claims:
                if c["agent"] != agent and overlaps(p, c["path"]):
                    conflicts.append(
                        f"CONFLICT {display(p)} held by {c['agent']} on "
                        f"{display(c['path'])} until {c['expires_at']}")
        if conflicts:
            for line in conflicts:
                print(line, file=sys.stderr)
            return 1
        claims = [c for c in claims
                  if not (c["agent"] == agent and any(same_path(c["path"], p) for p in paths))]
        for p in paths:
            claims.append({"path": p, "agent": agent, "branch": branch, "worktree": wt,
                           "note": one_line(args.note), "claimed_at": fmt(now),
                           "expires_at": expires})
        save_claims(root, claims)
    for p in paths:
        print(f"CLAIMED {display(p)} until {expires}")
    return 0


def cmd_release(args) -> int:
    agent = resolve_agent(args.agent)
    if args.force and not args.paths:
        raise CtxError("--force requires at least one PATH")
    paths = list(dict.fromkeys(normalise_path(p) for p in args.paths))
    root = context_root()
    out: list[str] = []
    with locked(root):
        claims = load_claims_or_exit(root)
        keep = []
        for c in claims:
            named = any(same_path(c["path"], p) for p in paths)
            if args.force:
                hit = named
            elif paths:
                hit = c["agent"] == agent and named
            else:
                hit = c["agent"] == agent
            if hit:
                if args.force:
                    out.append(f"FORCED {display(c['path'])} (previously held by {c['agent']})")
                out.append(f"RELEASED {display(c['path'])}")
            else:
                keep.append(c)
        if len(keep) != len(claims):
            save_claims(root, keep)
    for line in out:
        print(line)
    return 0


def cmd_claims(args) -> int:
    root = context_root()
    claims = load_claims_or_exit(root)
    print(render_claims(claims, args.all, []))
    return 0


def render_claims(claims: list[dict], show_all: bool, files: list[str]) -> str:
    now = now_utc()
    rows = []
    for c in claims:
        expired = is_expired(c, now)
        if expired and not show_all:
            continue
        mark = "!! " if (files and any(overlaps(f, c["path"]) for f in files)) else ""
        exp = c["expires_at"] + ("  EXPIRED" if expired else "")
        rows.append((mark + display(c["path"]), c["agent"], str(c.get("branch", "")),
                     exp, one_line(str(c.get("note", "")))))
    if not rows:
        return "(none)"
    head = ("path", "agent", "branch", "expires_at", "note")
    table = [head, *rows]
    widths = [max(len(r[i]) for r in table) for i in range(4)]
    lines = []
    for r in table:
        lines.append("  ".join(r[i].ljust(widths[i]) for i in range(4)) + "  " + r[4])
    return "\n".join(line.rstrip() for line in lines)


def read_stdin() -> str:
    return sys.stdin.read()


def cmd_handoff(args) -> int:
    agent = resolve_agent(args.agent)
    body = read_stdin()
    if not body.strip():
        raise CtxError("handoff body (stdin) is empty")
    root = context_root()
    now = now_utc()
    branch, wt = branch_name(), worktree_top()
    commit = git("rev-parse", "--short", "HEAD") or ""
    with locked(root):
        try:
            live = [display(c["path"]) for c in load_claims(root)
                    if c["agent"] == agent and not is_expired(c, now)]
            held = ", ".join(live) if live else "none"
        except MalformedClaims:
            # Never lose an agent's end-of-session notes over an unrelated broken file.
            held = "unknown (claims.json malformed)"
        hdir = root / "handoffs"
        hdir.mkdir(parents=True, exist_ok=True)
        base = f"{now.strftime(STAMP_FMT)}-{agent}"
        target, n = hdir / f"{base}.md", 1
        while target.exists():
            n += 1
            target = hdir / f"{base}-{n}.md"
        text = (f"# Handoff: {one_line(args.title) or 'untitled'}\n"
                f"- agent: {agent}\n"
                f"- time: {fmt(now)}\n"
                f"- branch: {branch}\n"
                f"- commit: {commit}\n"
                f"- worktree: {wt}\n"
                f"- claims held: {held}\n"
                f"\n{body}")
        if not text.endswith("\n"):
            text += "\n"
        atomic_write(target, text)
    print(target)
    return 0


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50].strip("-")


def cmd_decide(args) -> int:
    agent = resolve_agent(args.agent)
    title = one_line(args.title)
    if not title:
        raise CtxError("decision title is empty")
    slug = slugify(title) or "untitled"
    body = read_stdin()
    root = context_root()
    now = now_utc()
    with locked(root):
        ddir = root / "decisions"
        ddir.mkdir(parents=True, exist_ok=True)
        nums = [int(m.group(1)) for f in ddir.iterdir()
                if (m := re.match(r"^(\d{4})-", f.name))]
        num = f"{max(nums, default=0) + 1:04d}"
        target = ddir / f"{num}-{slug}.md"
        text = (f"# {num}. {title}\n- status: accepted\n- date: {fmt(now)}\n- agent: {agent}\n"
                f"\n{body}")
        if not text.endswith("\n"):
            text += "\n"
        atomic_write(target, text)
    print(target)
    return 0


# --------------------------------------------------------------------------- check / brief

def run_check(root: Path) -> list[str]:
    problems: list[str] = []
    now = now_utc()
    try:
        for c in load_claims(root):
            if is_expired(c, now):
                problems.append(f"EXPIRED_CLAIM {display(c['path'])} {c['agent']} {c['expires_at']}")
    except MalformedClaims:
        problems.append("MALFORMED claims.json")
    topo = root / "topology.md"
    if topo.is_file():
        top = base_dir()
        text = topo.read_text(encoding="utf-8", errors="replace")
        seen = set()
        for tok in re.findall(r"`([^`\n]+)`", text):
            if tok in seen:
                continue
            seen.add(tok)
            if not ("/" in tok or tok.endswith(PATH_SUFFIXES)):
                continue
            if tok.startswith("/") or tok.startswith(".context"):
                continue
            if re.search(r"[\s<>*]", tok):
                continue
            if not os.path.exists(os.path.join(top, tok)):
                problems.append(f"MISSING_PATH topology.md {tok}")
    return problems


def cmd_check(args) -> int:
    problems = run_check(context_root())
    for p in problems:
        print(p)
    return 1 if problems else 0


def read_text(p: Path) -> str | None:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def handoff_files(root: Path) -> list[Path]:
    hdir = root / "handoffs"
    if not hdir.is_dir():
        return []
    files = [f for f in hdir.iterdir() if f.is_file() and f.suffix == ".md"
             and not f.name.startswith(".")]

    def key(f: Path):
        try:
            mt = f.stat().st_mtime_ns
        except OSError:
            mt = 0
        return (f.name[:16], mt, f.name)
    return sorted(files, key=key, reverse=True)


def _safe(fn) -> str:
    """One section's text, or a one-line placeholder: a broken section must not cost the whole brief."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return f"(unavailable: {type(e).__name__}: {one_line(str(e))[:200]})"


def _decisions_text(root: Path) -> str:
    dlines = []
    ddir = root / "decisions"
    if ddir.is_dir():
        for f in sorted(ddir.iterdir()):
            m = re.match(r"^(\d{4})-(.*)\.md$", f.name)
            if not m:
                continue
            title = m.group(2)
            for line in (read_text(f) or "").splitlines():
                if line.startswith("#"):
                    title = re.sub(r"^#+\s*(\d{4}\.\s*)?", "", line).strip()
                    break
            dlines.append(f"{m.group(1)}. {title}")
    return "\n".join(dlines) if dlines else "(none yet)"


def _claims_text(root: Path, files: list[str]) -> str:
    try:
        return render_claims(load_claims(root), False, files)
    except MalformedClaims:
        return "(claims.json is malformed; see Check)"


def _handoffs_text(root: Path, files: list[str], n: int) -> str:
    hfiles = handoff_files(root)
    recent = hfiles[:n]
    parts = []
    if recent:
        for f in recent:
            parts.append(f"### {f.name}\n" + (read_text(f) or "").rstrip())
    else:
        parts.append("(none yet)")
    related = []
    needles = [f for f in files if f]
    if needles and n:
        for f in hfiles[n:]:
            txt = read_text(f) or ""
            if any(x in txt for x in needles):
                related.append(f"### {f.name}\n" + txt.rstrip())
            if len(related) >= n:
                break
    if related:
        parts.append("### Related to your files")
        parts.extend(related)
    return "\n\n".join(parts)


def cmd_brief(args) -> str:
    root = context_root()
    files = [normalise_path(p) for p in (args.files or [])]
    n = max(args.handoffs, 0)
    sections: list[str] = []

    sections.append("## Project\n" + _safe(lambda: (read_text(root / "project.md") or "(none yet)").rstrip()))
    sections.append("## Topology\n" + _safe(lambda: (read_text(root / "topology.md") or "(none yet)").rstrip()))
    sections.append("## Decisions\n" + _safe(lambda: _decisions_text(root)))
    sections.append("## Active claims\n" + _safe(lambda: _claims_text(root, files)))

    handoffs_txt = "## Recent handoffs\n\n" + _safe(lambda: _handoffs_text(root, files, n))

    def check_body() -> str:
        problems = run_check(root)
        return "\n".join(problems) if problems else "ok"
    check_txt = "## Check\n" + _safe(check_body)

    head = "\n\n".join(sections)
    total = head + "\n\n" + handoffs_txt + "\n\n" + check_txt + "\n"
    if len(total) > BRIEF_CAP:
        fixed = len(head) + len(check_txt) + len(TRUNC_MARKER) + 8
        room = max(BRIEF_CAP - fixed, 0)
        handoffs_txt = handoffs_txt[:room].rstrip() + "\n" + TRUNC_MARKER
        total = head + "\n\n" + handoffs_txt + "\n\n" + check_txt + "\n"
        if len(total) > BRIEF_CAP:
            total = total[:BRIEF_CAP]
    return total


def brief_main(args) -> int:
    if args.hook:
        # The agent id comes first and is flushed before anything that can fail, so it survives errors.
        try:
            raw = "" if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()
            data = json.loads(raw) if raw.strip() else {}
            sid = data.get("session_id") if isinstance(data, dict) else None
            if isinstance(sid, str) and sid.strip():
                sys.stdout.write(f"Your ctx agent id: claude-{sid.strip()[:8].lower()}\n")
                sys.stdout.flush()
        except Exception:  # noqa: BLE001 - the hook must never fail
            pass
    sys.stdout.write(cmd_brief(args))
    return 0


# --------------------------------------------------------------------------- CLI

class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)  # "--hoo" must not silently mean "--hook"
        super().__init__(*args, **kwargs)

    def error(self, message):
        raise CtxError(message)


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="ctx", description="Shared context for coding agents.")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    c = sub.add_parser("claim", help="claim paths")
    c.add_argument("--as", dest="agent")
    c.add_argument("--ttl", type=int, default=DEFAULT_TTL, help="minutes (1-1440)")
    c.add_argument("--note", default="")
    c.add_argument("paths", nargs="+", metavar="PATH")
    c.set_defaults(func=cmd_claim)

    r = sub.add_parser("release", help="release claims")
    r.add_argument("--as", dest="agent")
    r.add_argument("--force", action="store_true")
    r.add_argument("paths", nargs="*", metavar="PATH")
    r.set_defaults(func=cmd_release)

    cl = sub.add_parser("claims", help="list claims")
    cl.add_argument("--all", action="store_true")
    cl.set_defaults(func=cmd_claims)

    h = sub.add_parser("handoff", help="write a handoff (body on stdin)")
    h.add_argument("--as", dest="agent")
    h.add_argument("--title")
    h.set_defaults(func=cmd_handoff)

    d = sub.add_parser("decide", help="record a decision (body on stdin)")
    d.add_argument("--as", dest="agent")
    d.add_argument("title", metavar="TITLE")
    d.set_defaults(func=cmd_decide)

    b = sub.add_parser("brief", help="print the session brief")
    b.add_argument("--files", nargs="+", metavar="PATH")
    b.add_argument("--handoffs", type=int, default=3)
    b.add_argument("--hook", action="store_true")
    b.set_defaults(func=brief_main)

    k = sub.add_parser("check", help="report problems")
    k.set_defaults(func=cmd_check)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    hook = "brief" in argv and "--hook" in argv
    # Never fail (or, worse, fail after a write) because the terminal can't encode a path or note.
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")
    try:
        args = build_parser().parse_args(argv)
        return args.func(args)
    except CtxError as e:
        if hook:
            print(f"ctx: {e}")
            return 0
        print(f"ctx: {e}", file=sys.stderr)
        return 2
    except SystemExit as e:  # argparse --help etc.
        if hook:
            return 0
        return e.code if isinstance(e.code, int) else 2
    except BrokenPipeError:
        return 0
    except Exception as e:  # noqa: BLE001 - never a traceback
        if hook:
            print(f"ctx: {type(e).__name__}: {e}")
            return 0
        print(f"ctx: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
