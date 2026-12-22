"""Capture real store pages into a viewer data folder: pages.json plus one full-page screenshot per page version.

    python3 -m ecosim.visualization capture --store tamsin-hollow --out DIR A=/products/dune-gradient-print.html

Each VERSION=PATH is read with the 1.3 page reader in layout mode (through the 1.2 browser, network-locked to the
local store server), screenshotted through PageHandle.raw, and turned into a page layout by from_reader. The page
version's page_hash defaults to a hash of its path; pass the real one (from 1.6 / 3.2) with --hash VERSION=HASH.
Mock stores and local copies only: this never touches a live site.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from .from_reader import page_from_observation
from .records import pages_doc


def _key(version: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in version)


async def _read_all(base: str, paths: dict[str, str], out: Path, hashes: dict[str, str]) -> dict[str, dict]:
    from ecosim.world.browser import Browser
    from ecosim.world.page_reader import read

    pages = {}
    async with Browser([urlsplit(base).netloc]) as browser:
        for version, path in paths.items():
            page = await browser.open_page(base + path)
            try:
                obs = await read(page)
                shot = f"page-{_key(version)}.png"
                await page.raw.screenshot(path=str(out / shot), full_page=True)
            finally:
                await page.close()
            page_hash = hashes.get(version) or "sha256:" + hashlib.sha256(path.encode()).hexdigest()[:16]
            pages[version] = page_from_observation(obs, page_hash=page_hash, screenshot=shot)
    return pages


def capture(store_slug: str, paths: dict[str, str], out: Path | str, *, hashes: dict[str, str] | None = None) -> dict:
    """Write out/pages.json (and screenshots) for the given {version: path} on a local store; returns the document."""
    from ecosim.world.store import load_store, serve

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    store = load_store(store_slug)
    with serve(store) as base:
        pages = asyncio.run(_read_all(base, paths, out, hashes or {}))
    doc = pages_doc(store=store_slug, pages=pages)
    (out / "pages.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return doc
