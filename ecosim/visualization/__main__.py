"""python3 -m ecosim.visualization validate DIR | serve [--data DIR] [--port N] | capture --store S --out DIR V=PATH..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import server
from .schema import check_pages, validate_dir


def _validate(path: Path) -> int:
    errors, warnings = validate_dir(path)
    for e in errors:
        print(f"error: {e}")
    for w in warnings:
        print(f"warning: {w}")
    print(f"{len(errors)} error(s), {len(warnings)} warning(s) in {path}")
    return 1 if errors else 0


def _pairs(items, what):
    out = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not k or not v:
            raise SystemExit(f"error: {what} must look like VERSION=VALUE, got {it!r}")
        out[k] = v
    return out


def _capture(args) -> int:
    paths = _pairs(args.pages, "page")
    bad = [p for p in paths.values() if not p.startswith("/") or "://" in p or p.startswith("//")]
    if bad:
        print(f"error: page paths must be site paths like /index.html, got {bad}")
        return 1
    from .capture import capture
    doc = capture(args.store, paths, args.out, hashes=_pairs(args.hash, "--hash"))
    print(f"wrote {args.out}/pages.json with page versions {', '.join(doc['pages'])}")
    if (args.out / "sessions.jsonl").exists():
        return _validate(args.out)  # the folder already has sessions: check them against the new pages too
    problems = check_pages(doc)
    for p in problems:
        print(f"error: {p}")
    return 1 if problems else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m ecosim.visualization")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check a data folder against the viewer contract")
    v.add_argument("dir", type=Path)
    s = sub.add_parser("serve", help="serve the viewer on localhost")
    s.add_argument("--data", type=Path, default=server.DEFAULT_DATA)
    s.add_argument("--port", type=int, default=8000)
    c = sub.add_parser("capture", help="read local store pages (1.3 reader) into pages.json with screenshots")
    c.add_argument("--store", required=True, help="store slug under stores/, e.g. tamsin-hollow")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--hash", action="append", default=[], metavar="VERSION=HASH", help="page_hash per version")
    c.add_argument("pages", nargs="+", metavar="VERSION=PATH", help="e.g. A=/products/dune-gradient-print.html")
    args = ap.parse_args(argv)
    if args.cmd == "validate":
        return _validate(args.dir)
    if args.cmd == "capture":
        return _capture(args)
    try:
        _validate(args.data)
    except Exception as e:  # the viewer should still start; the validator is advisory here
        print(f"error: validator crashed: {type(e).__name__}: {e}")
    try:
        server.main(["--data", str(args.data), "--port", str(args.port)])
    except OSError as e:
        print(f"error: cannot serve on port {args.port}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
