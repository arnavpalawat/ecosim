"""python3 -m ecosim.visualization validate DIR | serve [--data DIR] [--port N]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import server
from .schema import validate_dir


def _validate(path: Path) -> int:
    errors, warnings = validate_dir(path)
    for e in errors:
        print(f"error: {e}")
    for w in warnings:
        print(f"warning: {w}")
    print(f"{len(errors)} error(s), {len(warnings)} warning(s) in {path}")
    return 1 if errors else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m ecosim.visualization")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check a data folder against the viewer contract")
    v.add_argument("dir", type=Path)
    s = sub.add_parser("serve", help="serve the viewer on localhost")
    s.add_argument("--data", type=Path, default=server.DEFAULT_DATA)
    s.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    if args.cmd == "validate":
        return _validate(args.dir)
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
