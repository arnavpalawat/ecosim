#!/usr/bin/env python3
"""Serve the crowd-viewer mockup on localhost.

Usage: python3 serve.py [--port 8000]
Then open http://localhost:<port>/

Serves only this folder and binds to 127.0.0.1, so nothing is exposed to the network.
Files are served as UTF-8 so the viewer's glyphs (✕ ■ ● ▾) render correctly.
"""

import argparse
import functools
import http.server
from pathlib import Path

HERE = Path(__file__).resolve().parent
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

    def do_GET(self):
        # index.html is written without <html>/<head>, as published artifacts are. Wrap it in the
        # same minimal skeleton the artifact host adds (doctype, charset, viewport, small reset).
        if self.path.split("?")[0] in ("/", "/index.html"):
            body = (SKELETON + (HERE / "index.html").read_text(encoding="utf-8")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # always show the latest regenerated data
        super().end_headers()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    handler = functools.partial(Handler, directory=str(HERE))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as srv:
        print(f"ecosim crowd viewer: http://localhost:{args.port}/  (Ctrl+C to stop)")
        srv.serve_forever()


if __name__ == "__main__":
    main()
