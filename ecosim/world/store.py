"""Mock stores: load, serve and validate (micro-phase 1.1).

A store lives in ``stores/<slug>/`` (static HTML/CSS/JS, no build step) with a ``facts.json`` ground-truth file.

Public API
----------
``load_store(slug, stores_dir=None) -> Store(slug, root, facts)``
    Reads and schema-checks ``facts.json``; raises ``FactsError`` listing every schema problem.
``serve(store) -> context manager yielding the base URL`` (e.g. ``http://127.0.0.1:53211``)
    Serves ``store.root`` on 127.0.0.1, ephemeral port, background thread, quiet logs. Paths in the store are
    root-relative (``/products/x.html``), so the base URL is the site root.
``validate(store) -> list[str]``
    Empty list means clean. Checks: facts URLs exist; every product title, base price, variant price, option value
    and included item appears in the static HTML of its product page; each product's base price appears on its
    collection page; policy numbers appear on the shipping/returns pages; every ``purchase_intent`` selector
    matches an element on each of its pages; local ``href``/``src`` targets exist; no external URLs in any text
    file (html, css, js, json, svg).

facts.json schema (version 1; all keys required unless marked optional)
-----------------------------------------------------------------------
    schema_version: 1
    store: {name, slug, fictional: true, currency, home}
    pages: {collections: [{id, title, url, products: [product id]}], cart, checkout, info: [url]}
    policies: {free_shipping_threshold, flat_shipping_rate, returns_window_days, shipping_page, returns_page}
    products: [{id, title, url, collection (a collections id), base_price,
                options: [{name, selector, values: [str]}],
                variants: [{options: {option name: value}, price}],   # one per combination of option values
                included: [str]}]
    purchase_intent: [{name, kind: add_to_cart|option|checkout, selector, pages: [url]}]
All urls are root-relative paths starting with "/". Prices are numbers in dollars. ``base_price`` is the lowest
variant price (the price shown by default and as "From $x" on collection pages). Product ids are unique.
Selectors in ``purchase_intent`` and ``options`` are for the grader only; they use the page's ordinary ids/classes.

Selector subset (``select``/``matches``)
----------------------------------------
Comma-separated lists of descendant chains (space-separated) of compound selectors, each ``tag``, ``#id``,
``.class`` combined without spaces (``select.option-select``, ``a#x.button``). No attribute selectors, child or
sibling combinators, or pseudo-classes: an unsupported selector raises ``ValueError``.
"""
from __future__ import annotations

import contextlib
import functools
import http.server
import json
import re
import threading
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterator

STORES_DIR = Path(__file__).resolve().parents[2] / "stores"
KINDS = {"add_to_cart", "option", "checkout"}
TEXT_SUFFIXES = {".html", ".css", ".js", ".json", ".svg"}


class FactsError(ValueError):
    """facts.json is missing or fails the schema."""


@dataclass(frozen=True)
class Store:
    slug: str
    root: Path
    facts: dict


# ---------------------------------------------------------------- schema

def load_goals(store: "Store") -> list[dict]:
    """The store's shopper goals (``goals.json``: a list of ``{"goal": str, "weight": >0 (optional), "price_hint":
    >0 (optional)}``), in the shape ``profile_sampler.sample(goals=...)`` takes. Raises ``FactsError`` if the file is
    missing or malformed. The file is part of what a test freezes by commit hash."""
    path = store.root / "goals.json"
    try:
        goals = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise FactsError(f"{path}: cannot read goals: {e}") from e
    problems = []
    if not isinstance(goals, list) or not goals:
        problems.append("must be a non-empty list")
    else:
        for i, g in enumerate(goals):
            if not isinstance(g, dict) or not isinstance(g.get("goal"), str) or not g["goal"].strip():
                problems.append(f"[{i}] needs a non-empty string 'goal'")
                continue
            for k in ("weight", "price_hint"):
                if k in g and not (_is_num(g[k]) and g[k] > 0):
                    problems.append(f"[{i}] {k} must be a positive number")
            if set(g) - {"goal", "weight", "price_hint"}:
                problems.append(f"[{i}] unknown keys {sorted(set(g) - {'goal', 'weight', 'price_hint'})}")
    if problems:
        raise FactsError(f"{path}: " + "; ".join(problems))
    return goals


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_url(x: Any) -> bool:
    return isinstance(x, str) and x.startswith("/") and not x.startswith("//")


def check_facts(f: Any) -> list[str]:
    """Schema problems in a parsed facts object (empty list = valid)."""
    p: list[str] = []

    def req(d: Any, key: str, pred, what: str, path: str) -> Any:
        if not isinstance(d, dict) or key not in d:
            p.append(f"{path}.{key}: missing")
            return None
        if not pred(d[key]):
            p.append(f"{path}.{key}: expected {what}")
            return None
        return d[key]

    is_str = lambda x: isinstance(x, str) and x != ""  # noqa: E731
    is_list = lambda x: isinstance(x, list)  # noqa: E731
    is_dict = lambda x: isinstance(x, dict)  # noqa: E731
    if not isinstance(f, dict):
        return ["facts: expected an object"]
    if f.get("schema_version") != 1:
        p.append("schema_version: expected 1")
    s = req(f, "store", is_dict, "object", "store")
    if s is not None:
        for k in ("name", "slug", "currency"):
            req(s, k, is_str, "non-empty string", "store")
        req(s, "fictional", lambda x: x is True, "true", "store")
        req(s, "home", _is_url, "root-relative url", "store")
    pg = req(f, "pages", is_dict, "object", "pages")
    coll_ids: dict[str, list] = {}
    if pg is not None:
        req(pg, "cart", _is_url, "url", "pages")
        req(pg, "checkout", _is_url, "url", "pages")
        info = req(pg, "info", is_list, "list", "pages")
        for i, u in enumerate(info or []):
            if not _is_url(u):
                p.append(f"pages.info[{i}]: expected url")
        cs = req(pg, "collections", is_list, "list", "pages")
        for i, c in enumerate(cs or []):
            path = f"pages.collections[{i}]"
            req(c, "id", is_str, "string", path)
            req(c, "title", is_str, "string", path)
            req(c, "url", _is_url, "url", path)
            prods = req(c, "products", is_list, "list", path)
            if isinstance(c, dict) and isinstance(c.get("id"), str):
                if c["id"] in coll_ids:
                    p.append(f"{path}.id: duplicate {c['id']!r}")
                coll_ids[c["id"]] = prods or []
    pol = req(f, "policies", is_dict, "object", "policies")
    if pol is not None:
        for k in ("free_shipping_threshold", "flat_shipping_rate", "returns_window_days"):
            req(pol, k, lambda x: _is_num(x) and x >= 0, "non-negative number", "policies")
        req(pol, "shipping_page", _is_url, "url", "policies")
        req(pol, "returns_page", _is_url, "url", "policies")
    prods = req(f, "products", lambda x: isinstance(x, list) and len(x) > 0, "non-empty list", "products")
    seen: set[str] = set()
    for i, pr in enumerate(prods or []):
        path = f"products[{i}]"
        pid = req(pr, "id", is_str, "string", path)
        if pid in seen:
            p.append(f"{path}.id: duplicate {pid!r}")
        seen.add(pid)
        req(pr, "title", is_str, "string", path)
        req(pr, "url", _is_url, "url", path)
        c = req(pr, "collection", is_str, "string", path)
        if c is not None and coll_ids and c not in coll_ids:
            p.append(f"{path}.collection: unknown collection {c!r}")
        elif c is not None and pid not in coll_ids.get(c, [pid]):
            p.append(f"{path}: not listed in collection {c!r}")
        base = req(pr, "base_price", lambda x: _is_num(x) and x > 0, "positive number", path)
        opts = req(pr, "options", lambda x: isinstance(x, list) and len(x) > 0, "non-empty list", path) or []
        names: list[str] = []
        value_lists: list[list] = []
        for j, o in enumerate(opts):
            op = f"{path}.options[{j}]"
            n = req(o, "name", is_str, "string", op)
            req(o, "selector", is_str, "string", op)
            vs = req(o, "values", lambda x: isinstance(x, list) and len(x) > 0 and all(is_str(v) for v in x) and len(set(x)) == len(x), "non-empty list of unique strings", op)
            names.append(n)
            value_lists.append(vs or [])
        variants = req(pr, "variants", lambda x: isinstance(x, list) and len(x) > 0, "non-empty list", path) or []
        combos: set[tuple] = set()
        prices = []
        for j, v in enumerate(variants):
            vp = f"{path}.variants[{j}]"
            vo = req(v, "options", is_dict, "object", vp)
            pr_ = req(v, "price", lambda x: _is_num(x) and x > 0, "positive number", vp)
            if pr_ is not None:
                prices.append(pr_)
            if vo is not None and None not in names:
                if set(vo) != set(names):
                    p.append(f"{vp}.options: keys must be {names}")
                else:
                    key = tuple(vo[n] for n in names)
                    if key in combos:
                        p.append(f"{vp}: duplicate combination")
                    combos.add(key)
                    for n, vl in zip(names, value_lists):
                        if vo[n] not in vl:
                            p.append(f"{vp}.options.{n}: {vo[n]!r} is not a declared value")
        if variants and None not in names and all(value_lists):
            want = 1
            for vl in value_lists:
                want *= len(vl)
            if len(combos) != want:
                p.append(f"{path}.variants: expected {want} combinations, found {len(combos)}")
        if base is not None and prices and abs(base - min(prices)) > 1e-9:
            p.append(f"{path}.base_price: must equal the lowest variant price {min(prices)}")
        inc = req(pr, "included", lambda x: isinstance(x, list) and all(is_str(t) for t in x), "list of strings", path)
        del inc
    pi = req(f, "purchase_intent", lambda x: isinstance(x, list) and len(x) > 0, "non-empty list", "purchase_intent")
    for i, e in enumerate(pi or []):
        path = f"purchase_intent[{i}]"
        req(e, "name", is_str, "string", path)
        req(e, "kind", lambda x: x in KINDS, f"one of {sorted(KINDS)}", path)
        req(e, "selector", is_str, "string", path)
        pages = req(e, "pages", lambda x: isinstance(x, list) and len(x) > 0 and all(_is_url(u) for u in x), "non-empty list of urls", path)
        del pages
    return p


def load_store(slug: str, stores_dir: Path | str | None = None) -> Store:
    root = Path(stores_dir or STORES_DIR) / slug
    facts_path = root / "facts.json"
    if not facts_path.is_file():
        raise FactsError(f"{facts_path}: not found")
    try:
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise FactsError(f"{facts_path}: invalid JSON: {e}") from e
    problems = check_facts(facts)
    if problems:
        raise FactsError(f"{facts_path}: " + "; ".join(problems))
    return Store(slug=slug, root=root, facts=facts)


# ---------------------------------------------------------------- server

class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


@contextlib.contextmanager
def serve(store: Store) -> Iterator[str]:
    handler = functools.partial(_QuietHandler, directory=str(store.root))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------- html + selectors

_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _Node:
    __slots__ = ("tag", "attrs", "parent", "text")

    def __init__(self, tag: str, attrs: dict[str, str], parent: "_Node | None"):
        self.tag, self.attrs, self.parent, self.text = tag, attrs, parent, []


class _Doc(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[_Node] = []
        self.cur: _Node | None = None
        self.skip = 0  # inside script/style
        self.text: list[str] = []

    def handle_starttag(self, tag, attrs):
        n = _Node(tag, {k: (v or "") for k, v in attrs}, self.cur)
        self.nodes.append(n)
        if tag not in _VOID:
            self.cur = n
            if tag in ("script", "style"):
                self.skip += 1

    def handle_startendtag(self, tag, attrs):
        self.nodes.append(_Node(tag, {k: (v or "") for k, v in attrs}, self.cur))

    def handle_endtag(self, tag):
        c = self.cur
        while c is not None and c.tag != tag:
            c = c.parent
        if c is not None:
            if tag in ("script", "style"):
                self.skip -= 1
            self.cur = c.parent

    def handle_data(self, data):
        if not self.skip:
            self.text.append(data)


def parse_html(html: str) -> _Doc:
    d = _Doc()
    d.feed(html)
    d.close()
    return d


_COMPOUND = re.compile(r"^(?:[A-Za-z][A-Za-z0-9]*)?(?:[#.][A-Za-z_][\w-]*)*$")


def _parse_compound(s: str) -> tuple[str | None, str | None, list[str]]:
    if not s or not _COMPOUND.match(s):
        raise ValueError(f"unsupported selector part: {s!r}")
    tag = re.match(r"^[A-Za-z][A-Za-z0-9]*", s)
    ids = re.findall(r"#([\w-]+)", s)
    if len(ids) > 1:
        raise ValueError(f"unsupported selector part: {s!r}")
    return (tag.group(0).lower() if tag else None, ids[0] if ids else None, re.findall(r"\.([\w-]+)", s))


def _match_compound(n: _Node, c: tuple[str | None, str | None, list[str]]) -> bool:
    tag, id_, classes = c
    if tag and n.tag != tag:
        return False
    if id_ and n.attrs.get("id") != id_:
        return False
    have = n.attrs.get("class", "").split()
    return all(k in have for k in classes)


def select(doc: _Doc, selector: str) -> list[_Node]:
    """Nodes matching ``selector`` (subset documented in the module docstring)."""
    chains = []
    for part in selector.split(","):
        chain = [_parse_compound(x) for x in part.split()]
        if not chain:
            raise ValueError(f"empty selector: {selector!r}")
        chains.append(chain)
    out = []
    for n in doc.nodes:
        for chain in chains:
            if not _match_compound(n, chain[-1]):
                continue
            idx, anc = len(chain) - 2, n.parent
            while idx >= 0 and anc is not None:
                if _match_compound(anc, chain[idx]):
                    idx -= 1
                anc = anc.parent
            if idx < 0:
                out.append(n)
                break
    return out


def matches(html: str, selector: str) -> bool:
    return bool(select(parse_html(html), selector))


# ---------------------------------------------------------------- validator

_EXTERNAL = [
    re.compile(r"(?:https?|wss?|ftp)://[^\s\"'<>)]+", re.I),
    re.compile(r"""[\"'(=]\s*//[A-Za-z0-9]"""),
    re.compile(r"@import\s+[\"']?(?!/)(?!\.)[A-Za-z]", re.I),
]
_ALLOWED_URLS = ("http://www.w3.org/2000/svg",)


def _money(x: float) -> str:
    return f"${x:,.2f}"


def validate(store: Store) -> list[str]:
    f, root = store.facts, store.root
    problems: list[str] = []
    cache: dict[str, str | None] = {}

    def page(url: str) -> str | None:
        if url not in cache:
            fp = root / url.lstrip("/")
            cache[url] = fp.read_text(encoding="utf-8") if fp.is_file() else None
        return cache[url]

    def text_of(url: str) -> str | None:
        h = page(url)
        if h is None:
            return None
        return " ".join(" ".join(parse_html(h).text).split())

    # urls exist
    urls = [f["store"]["home"], f["pages"]["cart"], f["pages"]["checkout"], f["policies"]["shipping_page"],
            f["policies"]["returns_page"], *f["pages"]["info"], *(c["url"] for c in f["pages"]["collections"]),
            *(p["url"] for p in f["products"])]
    for u in dict.fromkeys(urls):
        if page(u) is None:
            problems.append(f"url missing: {u}")

    colls = {c["id"]: c for c in f["pages"]["collections"]}
    for p in f["products"]:
        t = text_of(p["url"])
        if t is not None:
            for needle, what in [(p["title"], "title"), (_money(p["base_price"]), "base price")]:
                if needle not in t:
                    problems.append(f"{p['id']}: {what} {needle!r} not in static HTML of {p['url']}")
            for v in p["variants"]:
                if _money(v["price"]) not in t:
                    problems.append(f"{p['id']}: variant price {_money(v['price'])} {v['options']} not in static HTML")
            for o in p["options"]:
                for val in o["values"]:
                    if val not in t:
                        problems.append(f"{p['id']}: option value {val!r} not in static HTML")
            for inc in p["included"]:
                if inc not in t:
                    problems.append(f"{p['id']}: included item {inc!r} not in static HTML")
            # variant price sits in a row with its option values
            for v in p["variants"]:
                row = " ".join([*v["options"].values(), _money(v["price"])])
                if row not in t:
                    problems.append(f"{p['id']}: variant row {row!r} not in static HTML")
        ct = text_of(colls[p["collection"]]["url"]) if p["collection"] in colls else None
        if ct is not None and (p["title"] not in ct or _money(p["base_price"]) not in ct):
            problems.append(f"{p['id']}: title/base price not on collection page {colls[p['collection']]['url']}")

    pol = f["policies"]
    for url, needle in [(pol["shipping_page"], _money(pol["free_shipping_threshold"])),
                        (pol["shipping_page"], _money(pol["flat_shipping_rate"])),
                        (pol["returns_page"], f"{pol['returns_window_days']} days")]:
        t = text_of(url)
        if t is not None and needle not in t:
            problems.append(f"policy value {needle!r} not on {url}")

    # purchase-intent selectors
    for e in f["purchase_intent"]:
        for u in e["pages"]:
            h = page(u)
            if h is None:
                problems.append(f"purchase_intent {e['name']}: page missing {u}")
                continue
            try:
                ok = matches(h, e["selector"])
            except ValueError as ex:
                problems.append(f"purchase_intent {e['name']}: {ex}")
                break
            if not ok:
                problems.append(f"purchase_intent {e['name']}: {e['selector']!r} matches nothing on {u}")
    for p in f["products"]:
        h = page(p["url"])
        for o in p["options"]:
            if h is not None:
                try:
                    if not matches(h, o["selector"]):
                        problems.append(f"{p['id']}: option selector {o['selector']!r} matches nothing")
                except ValueError as ex:
                    problems.append(f"{p['id']}: {ex}")

    # local links resolve; no external URLs in any text file
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        rel = "/" + fp.relative_to(root).as_posix()
        if fp.suffix not in TEXT_SUFFIXES:
            problems.append(f"unexpected file type: {rel}")
            continue
        txt = fp.read_text(encoding="utf-8")
        scrubbed = txt
        for ok_url in _ALLOWED_URLS:
            scrubbed = scrubbed.replace(ok_url, "")
        for rx in _EXTERNAL:
            for m in rx.finditer(scrubbed):
                problems.append(f"external reference in {rel}: {m.group(0)[:60]!r}")
        if fp.suffix == ".html":
            for n in parse_html(txt).nodes:
                for attr in ("href", "src"):
                    v = n.attrs.get(attr)
                    if v and v.startswith("/") and not v.startswith("//"):
                        target = root / v.split("#")[0].split("?")[0].lstrip("/")
                        if not target.is_file():
                            problems.append(f"broken local link in {rel}: {v}")
    return problems


def all_urls(store: Store) -> list[str]:
    """Every HTML page url the facts know about (for serving checks)."""
    f = store.facts
    urls = [f["store"]["home"], f["pages"]["cart"], f["pages"]["checkout"], *f["pages"]["info"],
            *(c["url"] for c in f["pages"]["collections"]), *(p["url"] for p in f["products"])]
    return list(dict.fromkeys(urls))
