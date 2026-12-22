import copy
import json
import shutil
import urllib.request
from urllib.parse import urlparse

import pytest

from ecosim.world.store import (FactsError, STORES_DIR, all_urls, check_facts, load_store, matches, serve, validate)

SLUG = "tamsin-hollow"


@pytest.fixture(scope="module")
def store():
    return load_store(SLUG)


@pytest.fixture
def tmp_store(tmp_path):
    shutil.copytree(STORES_DIR / SLUG, tmp_path / SLUG)
    return tmp_path


# ---- loading / schema

def test_load_real_store(store):
    assert store.slug == SLUG and store.root.is_dir()
    assert len(store.facts["products"]) == 8
    assert store.facts["store"]["fictional"] is True


def test_missing_store_and_bad_json(tmp_path):
    with pytest.raises(FactsError):
        load_store("nope", tmp_path)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "facts.json").write_text("{not json")
    with pytest.raises(FactsError):
        load_store("x", tmp_path)


def test_schema_catches_planted_problems(store):
    assert check_facts(store.facts) == []
    f = copy.deepcopy(store.facts)
    del f["policies"]["returns_window_days"]
    f["products"][0]["base_price"] = 1.0           # not the lowest variant price
    f["products"][1]["variants"].pop()             # missing a combination
    f["products"][2]["collection"] = "ghost"
    f["products"][3]["id"] = f["products"][4]["id"]  # duplicate id
    f["purchase_intent"][0]["kind"] = "teleport"
    text = "; ".join(check_facts(f))
    for frag in ("returns_window_days: missing", "base_price", "combinations", "unknown collection", "duplicate", "kind"):
        assert frag in text


def test_load_rejects_bad_facts_file(tmp_store, store):
    f = copy.deepcopy(store.facts)
    f["schema_version"] = 2
    (tmp_store / SLUG / "facts.json").write_text(json.dumps(f))
    with pytest.raises(FactsError, match="schema_version"):
        load_store(SLUG, tmp_store)


# ---- server

def test_serves_every_page_ok(store):
    with serve(store) as base:
        assert urlparse(base).hostname == "127.0.0.1"
        for u in all_urls(store):
            with urllib.request.urlopen(base + u, timeout=5) as r:
                assert r.status == 200, u
        for asset in ("/assets/style.css", "/assets/store.js", "/assets/img/hero.svg"):
            with urllib.request.urlopen(base + asset, timeout=5) as r:
                assert r.status == 200
    with pytest.raises(OSError):
        urllib.request.urlopen(base + "/", timeout=1)  # shut down cleanly


# ---- validator

def test_validate_clean(store):
    assert validate(store) == []


def test_validate_catches_wrong_price(tmp_store):
    p = tmp_store / SLUG / "products" / "harbor-lines-print.html"
    p.write_text(p.read_text().replace("$58.00", "$59.00"))
    problems = validate(load_store(SLUG, tmp_store))
    assert any("$58.00" in x for x in problems)


def test_validate_catches_external_url_and_broken_link(tmp_store):
    css = tmp_store / SLUG / "assets" / "style.css"
    css.write_text(css.read_text() + '\n@import url("https://fonts.example.com/x.css");\n')
    js = tmp_store / SLUG / "assets" / "store.js"
    js.write_text(js.read_text() + '\nvar x = "//cdn.example.com/a.js";\n')
    idx = tmp_store / SLUG / "index.html"
    idx.write_text(idx.read_text().replace('href="/about.html"', 'href="/missing.html"', 1))
    problems = validate(load_store(SLUG, tmp_store))
    assert any("external reference in /assets/style.css" in x for x in problems)
    assert any("external reference in /assets/store.js" in x for x in problems)
    assert any("broken local link" in x and "missing.html" in x for x in problems)


def test_validate_catches_selector_that_matches_nothing(tmp_store, store):
    f = copy.deepcopy(store.facts)
    f["purchase_intent"][0]["selector"] = "#no-such-button"
    (tmp_store / SLUG / "facts.json").write_text(json.dumps(f))
    assert any("matches nothing" in x for x in validate(load_store(SLUG, tmp_store)))


def test_selector_subset():
    h = '<div id="a" class="x y"><p><button class="go">hi</button></p></div>'
    assert matches(h, "button") and matches(h, "#a") and matches(h, ".x.y")
    assert matches(h, "div.x button.go") and matches(h, "nope, p")
    assert not matches(h, "span") and not matches(h, "#a .nope") and not matches(h, "p div")
    with pytest.raises(ValueError):
        matches(h, "div > p")


# ---- browser smoke test

def test_shopping_flow_in_browser(store):
    sync_api = pytest.importorskip("playwright.sync_api")
    with serve(store) as base:
        origin = urlparse(base).netloc
        attempted: list[str] = []
        with sync_api.sync_playwright() as pw:
            browser = pw.chromium.launch()
            ctx = browser.new_context()

            def guard(route):
                u = route.request.url
                if urlparse(u).netloc == origin:
                    route.continue_()
                else:
                    attempted.append(u)
                    route.abort()

            ctx.route("**/*", guard)
            page = ctx.new_page()
            page.goto(base + "/products/harbor-lines-print.html")
            assert page.inner_text("#price") == "$24.00"
            page.select_option("#option-size", "18 x 24 in")
            page.select_option("#option-material", "Canvas")
            assert page.inner_text("#price") == "$110.00"
            page.fill("#quantity", "2")
            assert page.inner_text("#cart-count") == "0"
            page.click("#add-to-cart")
            assert page.inner_text("#cart-count") == "2"
            assert page.is_visible("#cart-drawer")
            assert page.inner_text("#drawer-subtotal") == "$220.00"
            page.click("#drawer-view-cart")
            page.wait_for_url("**/cart.html")
            assert "Harbor Lines" in page.inner_text("#cart-body")
            assert page.inner_text("#cart-subtotal") == "$220.00"
            page.click("#checkout-button")
            page.wait_for_url("**/checkout.html")
            assert "No payment is taken" in page.inner_text("#checkout-notice")
            assert page.inner_text("#summary-total") == "$220.00"
            assert page.locator("input[type=text], input[type=email], input[type=tel]").count() == 0
            browser.close()
        assert attempted == []
