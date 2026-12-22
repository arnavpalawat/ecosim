"""Tests for ecosim.world.fork (micro-phase 1.5): resume a session at step k by replaying its first k actions.

Mock store: stores/tamsin-hollow through the real browser. Element ids are never hard-coded: every action is built
from the live observation by role and accessible name.
"""

from __future__ import annotations

import asyncio
import functools
import time

import pytest

pytestmark = pytest.mark.slow  # drives a real browser for every replayed step; the quick suite skips it

pytest.importorskip("playwright")
from ecosim.config.action_config import (  # noqa: E402
    BACK, CLICK, SCROLL_TO, SELECT_OPTION, SET_QUANTITY, Action,
)
from ecosim.world import variants as V  # noqa: E402
from ecosim.world.browser import Browser  # noqa: E402
from ecosim.world.fork import ReplayDiverged, resume  # noqa: E402
from ecosim.world.page_reader import read  # noqa: E402
from ecosim.world.store import load_store  # noqa: E402
from ecosim.world.transitions import execute  # noqa: E402

STORE = load_store("tamsin-hollow")
PROD = "/products/dune-gradient-print.html"
WALL = "/collections/wall-art.html"
CART_KEY = "tamsin-hollow-cart"
CART_JS = f"() => window.localStorage.getItem({CART_KEY!r})"


def run(coro):
    return asyncio.run(coro)


def edit(name):
    return V.load_edit(STORE.root / "edits" / f"{name}.edit.js")


def pick(obs, role, name=None, href=None, prefix=None):
    for e in obs.elements:
        if (e.role == role and (name is None or e.name == name) and (href is None or e.href == href)
                and (prefix is None or e.name.startswith(prefix))):
            return e
    raise AssertionError(f"no {role} {name or href or prefix!r}")


async def record(browser, url, plan):
    """Run `plan(obs) -> Action` steps live; return (actions, per-step observations incl. the first, cart json)."""
    page = await browser.open_page(url)
    try:
        obs = await read(page)
        observations, actions = [obs], []
        for step in plan:
            a = step(obs)
            if a is None:
                break
            actions.append(a)
            res = await execute(page, a, obs, store=STORE)
            assert res.info.error is None, res.info.error
            obs = res.obs
            observations.append(obs)
        return actions, observations, await page.evaluate(CART_JS)
    finally:
        await page.close()


# browse-and-add-to-cart: two selects, a quantity, a read, add to cart, open the cart page (6 actions)
SHOP = [
    lambda o: Action(SELECT_OPTION, target=pick(o, "select", "Size").id, value="12 x 16 in"),
    lambda o: Action(SELECT_OPTION, target=pick(o, "select", "Material").id, value="Canvas"),
    lambda o: Action(SET_QUANTITY, target=pick(o, "number", "Quantity").id, value=2),
    lambda o: Action("read"),
    lambda o: Action(CLICK, target=pick(o, "button", "Add to cart").id),
    lambda o: Action(CLICK, target=pick(o, "link", "View cart").id),
]


def _find_link(href):
    def step(o):
        if o.url.endswith(href):
            return None
        e = pick(o, "link", href=href)
        return Action(CLICK, target=e.id) if e.in_view else Action(SCROLL_TO, target=e.section_id)
    return step


@functools.lru_cache(maxsize=None)
def baseline(kind):
    """(actions, observations, cart) recorded on the unedited store, cached for the module."""
    plan = SHOP if kind == "shop" else [_find_link(PROD), _find_link(PROD)]
    url = PROD if kind == "shop" else WALL

    async def go():
        with V.apply(STORE, None) as v:
            async with Browser() as b:
                return await record(b, v.page_url(url), plan)
    return run(go())


def hashes(observations):
    return [o.obs_hash for o in observations]


async def replay(edit_name, kind, k, *, expect=None):
    actions, _, _ = baseline(kind)
    with V.apply(STORE, edit(edit_name) if edit_name else None, allow_unsafe=True) as v:
        async with Browser() as b:
            url = v.page_url(PROD if kind == "shop" else WALL)
            try:
                r = await resume(b, url, actions[:k], store=STORE, expect_hashes=expect)
            except ReplayDiverged:
                assert not b._handles, "page leaked on the error path"
                raise
            try:
                return r, await r.page.evaluate(CART_JS)
            finally:
                await r.page.close()


# ------------------------------------------------------------------ same version: exact reproduction

def test_script_is_the_shape_we_think():
    actions, obs, _ = baseline("shop")
    assert len(actions) == 6 and len(obs) == 7
    assert [a.type for a in actions] == [SELECT_OPTION, SELECT_OPTION, SET_QUANTITY, "read", CLICK, CLICK]
    assert obs[-1].url.endswith("/cart.html")


def test_same_version_replay_reproduces_every_step_exactly():
    actions, obs, _ = baseline("shop")
    t0 = time.perf_counter()
    for k in range(7):
        r, _ = run(replay(None, "shop", k, expect=hashes(obs)[:k + 1]))
        assert r.obs == obs[k], k            # the whole Observation, not just its hash
        assert r.hashes == hashes(obs)[:k + 1] and len(r.steps) == k
        assert [s.action for s in r.steps] == actions[:k]
    print(f"\nreplay: {(time.perf_counter() - t0) / 28:.2f} s per replayed step (incl. browser start), 7 runs")


def test_cart_state_is_reproduced():
    _, _, cart = baseline("shop")
    assert cart and "2" in cart
    r, replayed = run(replay(None, "shop", 6))
    assert replayed == cart
    r4, before = run(replay(None, "shop", 4))
    assert before is None                    # nothing in the cart before add-to-cart
    r5, after = run(replay(None, "shop", 5))
    # after add-to-cart the drawer is open over the page: only its controls are listed (its backdrop covers the
    # header's "Cart (2)" link), and its text carries the quantity
    assert after == cart and {e.name for e in r5.obs.elements} == {"Close", "View cart", "Checkout"}
    assert "Qty 2" in next(s.text for s in r5.obs.sections if s.heading == "Your cart")


# ------------------------------------------------------------------ expect_hashes

def test_expect_hashes_mismatch_raises_with_step_and_closes_page():
    _, obs, _ = baseline("shop")
    for bad in range(6):
        h = hashes(obs)[:6]
        h[bad] = "sha256:tampered"
        with pytest.raises(ReplayDiverged) as ei:
            run(replay(None, "shop", 5, expect=h))
        assert ei.value.step == bad and ei.value.expected == "sha256:tampered" and ei.value.got == obs[bad].obs_hash


def test_expect_hash_of_the_final_observation_is_checked():
    _, obs, _ = baseline("shop")
    h = hashes(obs)[:4]
    h[3] = "sha256:tampered"                 # len == k + 1, so the final observation is compared too
    with pytest.raises(ReplayDiverged) as ei:
        run(replay(None, "shop", 3, expect=h))
    assert ei.value.step == 3


def test_too_many_expected_hashes_is_a_caller_error():
    _, obs, _ = baseline("shop")
    with pytest.raises(ValueError):
        run(replay(None, "shop", 2, expect=hashes(obs)[:5]))


# ------------------------------------------------------------------ different page version

def test_replay_on_an_edited_version_matches_until_first_exposure_then_continues():
    actions, obs, _ = baseline("browse")
    assert actions[-1].type == CLICK and obs[-1].url.endswith(PROD) and obs[-2].url.endswith(WALL)
    k = len(actions)
    r, _ = run(replay("vague-cta", "browse", k))          # no expectations: just replay
    assert r.hashes[0] == obs[0].obs_hash                  # the collection page is unedited
    assert r.hashes[k] != obs[k].obs_hash                  # first exposure: the product page's button text
    assert pick(r.obs, "button", "Continue") and not any(e.name == "Add to cart" for e in r.obs.elements)
    run(replay("vague-cta", "browse", k, expect=hashes(obs)[:k]))          # the matching prefix is accepted
    with pytest.raises(ReplayDiverged) as ei:                                # one more is the exposure
        run(replay("vague-cta", "browse", k, expect=hashes(obs)[:k + 1]))
    assert ei.value.step == k

    async def go():                                        # and the session carries on, on the edited page
        with V.apply(STORE, edit("vague-cta"), allow_unsafe=True) as v:
            async with Browser() as b:
                rr = await resume(b, v.page_url(WALL), actions, store=STORE)
                try:
                    res = await execute(rr.page, Action(CLICK, target=pick(rr.obs, "button", "Continue").id), rr.obs, store=STORE)
                    return res.info.error, await rr.page.evaluate(CART_JS)
                finally:
                    await rr.page.close()
    err, cart = run(go())
    assert err is None and cart


def test_target_changed_by_the_edit_diverges():
    # vague-cta renames the button, and ids hash the name: the recorded click's target does not resolve any more
    with pytest.raises(ReplayDiverged) as ei:
        run(replay("vague-cta", "shop", 5))
    assert ei.value.step == 4 and ei.value.expected.type == CLICK and "not an element" in ei.value.reason


def test_target_removed_by_the_edit_diverges():
    with pytest.raises(ReplayDiverged) as ei:
        run(replay("remove-add-to-cart", "shop", 6))
    assert ei.value.step == 4 and ei.value.expected.type == CLICK
    r, _ = run(replay("remove-add-to-cart", "shop", 4))   # the prefix before the removed target still replays


# ------------------------------------------------------------------ errors never leak pages

def test_illegal_action_diverges_and_closes_the_page():
    async def go():
        with V.apply(STORE, None) as v:
            async with Browser() as b:
                with pytest.raises(ReplayDiverged) as ei:
                    await resume(b, v.page_url(PROD), [Action(BACK)], store=STORE)
                assert ei.value.step == 0 and "history" in ei.value.reason
                with pytest.raises(ReplayDiverged):
                    await resume(b, v.page_url(PROD), [Action(CLICK, target="e-deadbeef")], store=STORE)
                with pytest.raises(ReplayDiverged):
                    await resume(b, v.page_url(PROD), [Action("leave")], store=STORE)
                with pytest.raises(TypeError):
                    await resume(b, v.page_url(PROD), [{"type": "read"}], store=STORE)
                assert not b._handles
    run(go())


def test_empty_prefix_is_just_the_page():
    async def go():
        with V.apply(STORE, None) as v:
            async with Browser() as b:
                r = await resume(b, v.page_url(PROD), [], store=STORE)
                try:
                    assert r.steps == [] and r.hashes == [r.obs.obs_hash]
                finally:
                    await r.page.close()
                assert not b._handles
    run(go())
