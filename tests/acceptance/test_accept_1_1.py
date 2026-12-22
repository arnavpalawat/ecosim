"""Acceptance tests for micro-phase 1.1 Mock store intake (stores/<slug>, ecosim/world/store.py)."""
import copy
import json
import shutil
import urllib.error
import urllib.request

import pytest

from ecosim.world.store import (FactsError, STORES_DIR, Store, all_urls, check_facts, load_store, serve, validate)

SLUG = "tamsin-hollow"


@pytest.fixture(scope="module")
def store():
    return load_store(SLUG)


@pytest.fixture
def tmp_store(tmp_path):
    shutil.copytree(STORES_DIR / SLUG, tmp_path / SLUG)
    return tmp_path


def _edit(tmp_store, rel, old, new):
    p = tmp_store / SLUG / rel
    t = p.read_text()
    assert old in t, (rel, old)
    p.write_text(t.replace(old, new, 1))


def _problems(tmp_store):
    return validate(load_store(SLUG, tmp_store))


def _rewrite_facts(tmp_store, mutate):
    f = json.loads((tmp_store / SLUG / "facts.json").read_text())
    mutate(f)
    (tmp_store / SLUG / "facts.json").write_text(json.dumps(f))


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.read().decode("utf-8", "replace")


# ---- Done when: every mock store serves locally and passes the validator

def test_every_store_dir_loads_and_validates():
    """1.1 done-when: every mock store under stores/ loads, and passes the validator."""
    slugs = [d.name for d in STORES_DIR.iterdir() if (d / "facts.json").is_file()]
    assert SLUG in slugs
    for slug in slugs:
        s = load_store(slug)
        assert s.slug == slug and s.root == STORES_DIR / slug
        assert validate(s) == [], slug


def test_every_facts_product_url_returns_200_with_product_title(store):
    """1.1 done-when: every mock store serves locally (each facts product url returns 200 with its title)."""
    with serve(store) as base:
        for p in store.facts["products"]:
            status, body = _get(base + p["url"])
            assert status == 200 and p["title"] in body, p["id"]


def test_serve_root_relative_and_local_only(store):
    """1.1 contract: serve() yields a site-root base URL on 127.0.0.1; unknown paths 404; root-relative assets resolve."""
    with serve(store) as base:
        assert base.startswith("http://127.0.0.1:")
        with pytest.raises(urllib.error.HTTPError) as ei:
            _get(base + "/nope.html")
        assert ei.value.code == 404
        status, css = _get(base + "/assets/style.css")
        assert status == 200 and css
        status, home = _get(base + store.facts["store"]["home"])
        assert status == 200


def test_serve_uses_distinct_ephemeral_ports(store):
    """1.1 contract: serve() binds an ephemeral port, so two stores can be served concurrently."""
    with serve(store) as a, serve(store) as b:
        assert a != b
        assert _get(a + "/index.html")[0] == 200 and _get(b + "/index.html")[0] == 200


def test_all_urls_covers_every_page_in_facts(store):
    """1.1 contract: all_urls lists home, cart, checkout, info, collections and products, de-duplicated."""
    urls = all_urls(store)
    f = store.facts
    expected = {f["store"]["home"], f["pages"]["cart"], f["pages"]["checkout"], *f["pages"]["info"],
                *(c["url"] for c in f["pages"]["collections"]), *(p["url"] for p in f["products"])}
    assert set(urls) == expected and len(urls) == len(set(urls))


# ---- Done when: validator checks every price and product in the facts appears on the page

def test_validator_flags_missing_product_page(tmp_store):
    """1.1 done-when: validator rejects a product whose page is missing."""
    (tmp_store / SLUG / "products" / "marlow-wool-throw.html").unlink()
    assert any("url missing: /products/marlow-wool-throw.html" in x for x in _problems(tmp_store))


def test_validator_flags_product_title_missing_from_page(tmp_store):
    """1.1 done-when: validator rejects a product title that does not appear on its page."""
    p = tmp_store / SLUG / "products" / "hearth-stoneware-mug.html"
    p.write_text(p.read_text().replace("Hearth Stoneware Mug", "Something Else"))
    assert any("hearth-stoneware-mug" in x and "title" in x for x in _problems(tmp_store))


def test_validator_flags_wrong_base_price_on_product_page(tmp_store):
    """1.1 done-when: validator rejects a facts base price not shown on the product page."""
    def m(f):
        pr = next(p for p in f["products"] if p["id"] == "hearth-stoneware-mug")
        pr["base_price"] = 12.34
        min(pr["variants"], key=lambda v: v["price"])["price"] = 12.34
    _rewrite_facts(tmp_store, m)
    probs = _problems(tmp_store)
    assert any("hearth-stoneware-mug" in x and "$12.34" in x for x in probs)


def test_validator_flags_variant_price_row_mismatch(tmp_store):
    """1.1 done-when: a variant price that moves in the page (but stays elsewhere) breaks the option/price row check."""
    _edit(tmp_store, "products/harbor-lines-print.html", "<td>Canvas</td><td>$110.00</td>", "<td>Canvas</td><td>$111.00</td>")
    probs = _problems(tmp_store)
    assert any("harbor-lines-print" in x and "$110.00" in x for x in probs)


def test_validator_flags_missing_option_value(tmp_store):
    """1.1 done-when: validator rejects an option value in facts that the page does not show."""
    p = tmp_store / SLUG / "products" / "harbor-lines-print.html"
    p.write_text(p.read_text().replace("Matte paper", "Plain paper"))
    assert any("option value 'Matte paper'" in x for x in _problems(tmp_store))


def test_validator_flags_missing_included_item(tmp_store):
    """1.1 done-when: validator rejects an 'included' item that the page does not list."""
    p = tmp_store / SLUG / "products" / "harbor-lines-print.html"
    p.write_text(p.read_text().replace("Hanging hardware for canvas", "Nothing else"))
    assert any("included item" in x and "Hanging hardware" in x for x in _problems(tmp_store))


def test_validator_flags_collection_page_missing_product_or_price(tmp_store):
    """1.1 done-when: base price/title must appear on the product's collection page."""
    p = tmp_store / SLUG / "collections" / "wall-art.html"
    p.write_text(p.read_text().replace("Fern Study", "Fern Gone"))
    assert any("fern-study-print" in x and "collection page" in x for x in _problems(tmp_store))


def test_validator_ignores_script_text_for_prices(tmp_store):
    """1.1 done-when: 'appears on the page' means static HTML text, not script/style content."""
    p = tmp_store / SLUG / "products" / "harbor-lines-print.html"
    t = p.read_text().replace("$110.00", "$109.00", 1)
    p.write_text(t.replace("</body>", '<script>var shown = "$110.00";</script></body>'))
    probs = _problems(tmp_store)
    assert any("$110.00" in x for x in probs)


def test_validator_flags_policy_numbers_missing_from_policy_pages(tmp_store):
    """1.1 contract: policy numbers must appear on the shipping and returns pages."""
    _edit(tmp_store, "returns.html", "30 days", "45 days")
    sp = tmp_store / SLUG / "shipping.html"
    sp.write_text(sp.read_text().replace("$75.00", "$80.00"))
    probs = " ".join(_problems(tmp_store))
    assert "'30 days'" in probs and "'$75.00'" in probs


def test_validator_flags_planted_wrong_policy_value_in_facts(tmp_store):
    """1.1 contract: a facts policy value that the shipping page does not state is rejected."""
    _rewrite_facts(tmp_store, lambda f: f["policies"].update(flat_shipping_rate=9.99))
    assert any("'$9.99'" in x for x in _problems(tmp_store))


def test_validator_flags_purchase_intent_selector_and_option_selector(tmp_store):
    """1.1 contract: purchase_intent and option selectors must match on their pages."""
    def m(f):
        f["products"][0]["options"][0]["selector"] = "#ghost-select"
        f["purchase_intent"][3]["selector"] = "#ghost-button"
    _rewrite_facts(tmp_store, m)
    probs = " ".join(_problems(tmp_store))
    assert "option selector '#ghost-select'" in probs and "'#ghost-button' matches nothing" in probs


def test_validator_flags_unsupported_selector_instead_of_crashing(tmp_store):
    """1.1 contract: an unsupported selector is reported as a problem, not an exception."""
    _rewrite_facts(tmp_store, lambda f: f["purchase_intent"][0].update(selector="div > button"))
    assert any("unsupported selector" in x for x in _problems(tmp_store))


def test_validator_flags_external_urls_in_each_text_type(tmp_store):
    """1.1 contract: no external URLs in html, css, js, json or svg."""
    _edit(tmp_store, "about.html", "</body>", '<img src="https://evil.example/x.png"></body>')
    svg = next((tmp_store / SLUG / "assets" / "img").glob("*.svg"))
    svg.write_text(svg.read_text().replace("</svg>", '<image href="http://evil.example/a.png"/></svg>'))
    (tmp_store / SLUG / "assets" / "extra.json").write_text('{"u": "https://evil.example/j"}')
    probs = " ".join(_problems(tmp_store))
    assert "external reference in /about.html" in probs
    assert f"external reference in /assets/img/{svg.name}" in probs
    assert "external reference in /assets/extra.json" in probs


def test_validator_allows_svg_namespace(store):
    """1.1 contract: the SVG xmlns is the only allowed URL (real store has svgs and is clean)."""
    svgs = list((store.root / "assets" / "img").glob("*.svg"))
    assert svgs and any("http://www.w3.org/2000/svg" in s.read_text() for s in svgs)
    assert validate(store) == []


def test_validator_flags_unexpected_file_type(tmp_store):
    """1.1 contract: binary/unknown assets (which could hide external content) are flagged."""
    (tmp_store / SLUG / "assets" / "blob.png").write_bytes(b"\x89PNG")
    assert any("unexpected file type: /assets/blob.png" in x for x in _problems(tmp_store))


# ---- Facts schema v1

def test_schema_valid_real_facts_and_store_is_fictional(store):
    """1.1 schema: real facts pass check_facts; store.fictional is exactly true."""
    assert check_facts(store.facts) == []
    assert store.facts["store"]["fictional"] is True


@pytest.mark.parametrize("bad", [False, "true", 1, None])
def test_schema_rejects_non_true_fictional(store, bad):
    """1.1 schema: store.fictional must be the boolean true."""
    f = copy.deepcopy(store.facts)
    f["store"]["fictional"] = bad
    assert any("store.fictional" in x for x in check_facts(f))
    del f["store"]["fictional"]
    assert any("store.fictional: missing" in x for x in check_facts(f))


def test_schema_rejects_non_object_and_wrong_version():
    """1.1 schema: facts must be an object with schema_version 1."""
    assert check_facts([]) == ["facts: expected an object"]
    assert any("schema_version" in x for x in check_facts({}))
    assert any("schema_version" in x for x in check_facts({"schema_version": "1"}))


@pytest.mark.parametrize("url", ["products/x.html", "//cdn.example/x", "https://example.com/x", ""])
def test_schema_urls_must_be_root_relative(store, url):
    """1.1 schema: all urls are root-relative paths starting with a single '/'."""
    f = copy.deepcopy(store.facts)
    f["products"][0]["url"] = url
    assert any("products[0].url" in x for x in check_facts(f))


@pytest.mark.parametrize("val", [True, "5", -1, 0])
def test_schema_prices_must_be_positive_numbers(store, val):
    """1.1 schema: prices are positive numbers (bool and strings rejected)."""
    f = copy.deepcopy(store.facts)
    f["products"][0]["variants"][0]["price"] = val
    assert any("variants[0].price" in x for x in check_facts(f))


def test_schema_policy_values_non_negative_numbers(store):
    """1.1 schema: policy numbers are non-negative numbers; zero allowed, negatives and bools not."""
    f = copy.deepcopy(store.facts)
    f["policies"]["flat_shipping_rate"] = 0
    assert check_facts(f) == []
    f["policies"]["flat_shipping_rate"] = -1
    f["policies"]["returns_window_days"] = True
    text = "; ".join(check_facts(f))
    assert "flat_shipping_rate" in text and "returns_window_days" in text


def test_schema_variants_must_cover_every_combination_once(store):
    """1.1 schema: variants are one per combination of option values: no duplicates, undeclared values or wrong keys."""
    f = copy.deepcopy(store.facts)
    v = f["products"][0]["variants"]
    v[1]["options"] = dict(v[0]["options"])
    assert any("duplicate combination" in x for x in check_facts(f))
    f = copy.deepcopy(store.facts)
    f["products"][0]["variants"][0]["options"]["Size"] = "99 x 99 in"
    assert any("not a declared value" in x for x in check_facts(f))
    f = copy.deepcopy(store.facts)
    f["products"][0]["variants"][0]["options"] = {"Color": "red"}
    assert any("keys must be" in x for x in check_facts(f))


def test_schema_option_values_unique_and_nonempty(store):
    """1.1 schema: option values are a non-empty list of unique strings."""
    f = copy.deepcopy(store.facts)
    f["products"][0]["options"][0]["values"] = ["a", "a"]
    assert any("options[0].values" in x for x in check_facts(f))
    f["products"][0]["options"][0]["values"] = []
    assert any("options[0].values" in x for x in check_facts(f))


def test_schema_base_price_is_lowest_variant_price(store):
    """1.1 schema: base_price must equal the lowest variant price."""
    f = copy.deepcopy(store.facts)
    f["products"][0]["base_price"] += 1
    assert any("lowest variant price" in x for x in check_facts(f))


def test_schema_duplicate_ids_and_collection_membership(store):
    """1.1 schema: product ids unique; collection ids unique; product must be listed in its collection."""
    f = copy.deepcopy(store.facts)
    f["pages"]["collections"][1]["id"] = f["pages"]["collections"][0]["id"]
    assert any("pages.collections[1].id: duplicate" in x for x in check_facts(f))
    f = copy.deepcopy(store.facts)
    f["pages"]["collections"][0]["products"].pop()
    assert any("not listed in collection" in x for x in check_facts(f))


def test_schema_purchase_intent_rules(store):
    """1.1 schema: purchase_intent is a non-empty list of {name, kind in allowed, selector, pages[urls]}."""
    f = copy.deepcopy(store.facts)
    f["purchase_intent"] = []
    assert any("purchase_intent" in x for x in check_facts(f))
    f = copy.deepcopy(store.facts)
    f["purchase_intent"][0]["pages"] = ["not-a-url"]
    f["purchase_intent"][1]["kind"] = "buy"
    text = "; ".join(check_facts(f))
    assert "purchase_intent[0].pages" in text and "purchase_intent[1].kind" in text
    assert {e["kind"] for e in store.facts["purchase_intent"]} >= {"add_to_cart", "option", "checkout"}


def test_schema_collects_every_problem_in_one_error(tmp_store, store):
    """1.1 contract: FactsError lists every schema problem, not just the first."""
    def m(f):
        del f["policies"]["returns_page"]
        f["store"]["currency"] = ""
    _rewrite_facts(tmp_store, m)
    with pytest.raises(FactsError) as ei:
        load_store(SLUG, tmp_store)
    assert "returns_page" in str(ei.value) and "currency" in str(ei.value)


def test_load_store_returns_store_with_root_and_slug(tmp_store):
    """1.1 contract: load_store(slug, stores_dir) -> Store(slug, root, facts)."""
    s = load_store(SLUG, str(tmp_store))
    assert isinstance(s, Store) and s.slug == SLUG and s.root == tmp_store / SLUG
    assert s.facts["store"]["slug"] == SLUG


# ---- fictional / demo marking and containment

def test_store_slug_matches_directory_and_pages_say_demo(store):
    """1.1 contract: facts slug matches directory; the store states it is a demo (no real orders)."""
    assert store.facts["store"]["slug"] == store.slug == store.root.name
    text = (store.root / "returns.html").read_text() + (store.root / "checkout.html").read_text()
    assert "demo store" in text.lower() or "No payment is taken" in text


def test_store_has_no_payment_or_data_collecting_forms(store):
    """1.1 contract: a fictional store must not collect personal or payment data (no card/email/tel inputs)."""
    import re
    for fp in store.root.rglob("*.html"):
        t = fp.read_text()
        assert not re.search(r'type="(?:email|tel|password)"|autocomplete="cc-', t), fp.name
        assert not re.search(r"<form[^>]+action=\"https?://", t), fp.name
