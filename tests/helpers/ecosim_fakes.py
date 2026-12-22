"""Scripted-LLM fakes shared by the slow session, crowd and baseline tests (no model calls).

Loaded by ``tests/conftest.py`` putting this directory on ``sys.path``; import it as ``ecosim_fakes``. The fake finds
elements by role and name in the observation text it is given; it never knows an ``e-...`` id.
"""
from __future__ import annotations

import copy
import re
import threading

from ecosim.infrastructure.llm_client import Usage, validate

STATE = {"stage": "explore", "beliefs": [], "doubts": [], "intention": "look around"}
LINE = re.compile(r'^\[(e-[0-9a-f]+)\] (\w+) "(.*?)"(?: = "(.*?)")?(?: \| options: .*?)?(?: -> (\S+))?(?: \(large\))?$')




class Page:
    """The elements of one observation text, looked up by role and name (or href)."""

    def __init__(self, text):
        self.text = text
        self.path = re.search(r"^PAGE: .*\((/[^)]*)\)$", text, re.M).group(1)
        self.els = [m.groups() for m in map(LINE.match, text.splitlines()) if m]  # id, role, name, value, href

    def find(self, role, name=None, href=None):
        for i, r, n, v, h in self.els:
            if r == role and (name is None or n == name) and (href is None or h == href):
                return i, v
        return None, None


def act(**kw):
    return {"state": STATE, "action": kw}


def shopper(page: Page, *, qty_first=None):
    """A scripted shopper: home -> collection -> product -> options -> add to cart -> cart -> checkout."""
    p = page.path
    if p == "/index.html":
        return act(type="click", target=page.find("link", href="/collections/wall-art.html")[0])
    if p == "/collections/wall-art.html":
        return act(type="click", target=page.find("link", href="/products/dune-gradient-print.html")[0])
    if p == "/products/dune-gradient-print.html":
        # the cart drawer is open after Add to cart: its backdrop covers the page, so the reader lists only the
        # drawer's own controls (the option selects and Add to cart are not offered while it is open)
        if page.find("link", "View cart")[0] is not None:
            return act(type="click", target=page.find("link", "View cart")[0])
        i, v = page.find("select", "Size")
        if v != "12 x 16 in":
            return act(type="select_option", target=i, value="12 x 16 in")
        i, v = page.find("select", "Material")
        if v != "Canvas":
            return act(type="select_option", target=i, value="Canvas")
        return act(type="click", target=page.find("button", "Add to cart")[0])
    if p == "/cart.html":
        for i, r, n, v, h in page.els:
            if r in ("link", "button") and "checkout" in n.lower():
                return act(type="click", target=i)
    raise AssertionError(f"shopper has no move on {p}:\n{page.text}")


class FakeLLM:
    """Same ``complete`` signature as ``llm_client.Client``. ``script(Page, call_no) -> dict | Exception``."""

    def __init__(self, script):
        self.script, self.calls, self._lock = script, [], threading.Lock()

    def complete(self, messages, schema, *, max_tokens, temperature=0.0, name="response", meter=None,
                 allocation=None, est_prompt_tokens=None, seed=None):
        with self._lock:
            n = len(self.calls)
            self.calls.append({"messages": messages, "schema": schema, "seed": seed, "temperature": temperature,
                               "max_tokens": max_tokens, "allocation": allocation})
        out = self.script(Page(messages[1]["content"]), n)
        if isinstance(out, Exception):
            raise out
        if "state" in out and isinstance(out.get("action"), dict) and out["action"].get("type") in (
                "click", "select_option", "set_quantity", "scroll_to", "read", "leave"):
            validate(out, schema)  # the real client does this: an illegal action here is a bug in the script
        return copy.deepcopy(out), Usage(1000, 600, 100, 0.01, 1)
