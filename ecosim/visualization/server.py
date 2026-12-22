"""Serve the crowd viewer on localhost.

Usage: python3 -m ecosim.visualization.server [--data DIR] [--port 8000]
Then open http://localhost:<port>/

The viewer's own files come from ecosim/visualization/static/. Everything else (sessions.jsonl, pages.json,
screenshots) is served from --data, which defaults to the mock data in docs/visualizer-mockup/.
Binds to 127.0.0.1 only. Paths outside --data can't be reached: http.server normalises them and
translate_path refuses anything whose resolved location (symlinks followed) leaves --data.
"""

from __future__ import annotations

import argparse
import functools
import http.server
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"
REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "docs" / "visualizer-mockup"
VIEWER_FILES = {"/replay.js": "replay.js"}

# index.html is written without <html>/<head>, as published artifacts are. Wrap it in the same
# minimal skeleton the artifact host adds: doctype, charset, viewport and a small reset.
SKELETON = (
    '<!doctype html><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
    "<style>:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}"
    "body{margin:0;font:14px system-ui,-apple-system,sans-serif}img{max-width:100%}"
    "[hidden]{display:none!important}</style>\n"
)


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".jsonl": "text/plain; charset=utf-8",
        ".js": "text/javascript; charset=utf-8",
    }

    def translate_path(self, path: str) -> str:
        p = super().translate_path(path)
        root = Path(self.directory).resolve()
        try:
            inside = Path(p).resolve().is_relative_to(root)
        except (OSError, RuntimeError):
            inside = False
        return p if inside else str(root / ".outside-data-not-found")

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            html = SKELETON + (STATIC / "index.html").read_text(encoding="utf-8")
            return self._send(html.encode("utf-8"), "text/html; charset=utf-8")
        if path in VIEWER_FILES:
            return self._send((STATIC / VIEWER_FILES[path]).read_bytes(), "text/javascript; charset=utf-8")
        super().do_GET()  # data files, from --data

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")  # always show freshly written data
        super().end_headers()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Serve the ecosim crowd viewer on localhost.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder with sessions.jsonl and pages.json")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    handler = functools.partial(Handler, directory=str(args.data.resolve()))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as srv:
        print(f"ecosim crowd viewer: http://localhost:{args.port}/  data: {args.data}  (Ctrl+C to stop)")
        srv.serve_forever()


if __name__ == "__main__":
    main()
