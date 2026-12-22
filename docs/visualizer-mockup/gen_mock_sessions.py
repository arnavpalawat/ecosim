#!/usr/bin/env python3
"""Write mock shopper sessions as SessionLog JSONL for the crowd-viewer mockup.

MOCK DATA. Every person, store fact and number here is invented. Nothing comes
from a model run or from census tables.

The output is meant to have the same shape the real logger (plan 2.4) would
append, so the viewer reads mock and real logs the same way. The 2.4 schema is
not frozen yet, so this is a DRAFT. Fields are marked:
  [plan]      listed in docs/plan.md (2.2, 2.3, 2.4, 3.1, 3.2)
  [proposed]  not in the plan yet; the viewer needs it, so it is proposed here

One JSON object per line:
{
  "schema_version": "0.1-draft",                  [plan] 2.4 schema version
  "session_id": "crowd-demo-01/p014/B",            [proposed] unique key
  "crowd_id": "crowd-demo-01",                     [proposed] groups one crowd run (3.1)
  "store": "mock-store-demo",                      [plan] which mock store
  "page_version": "A" | "B",                       [plan]
  "page_hash": "sha256:...",                       [plan] baseline cache key (3.2)
  "edit": null | "shipping-in-pricing",            [proposed] edit applied to make B
  "seed": 1014,                                    [plan] same on A and B (3.1 pairing)
  "model": "Qwen3-30B-A3B-Instruct-2507",          [proposed] crowd vs checker model (3.5)
  "persona": {                                     [plan] 2.2 schema (not frozen)
    "persona_id", "age_band", "income_band", "region", "shopping_frequency",
    "price_sensitivity" 0-1, "patience" 0-1,
    "big_five": {openness, conscientiousness, extraversion, agreeableness, neuroticism} 0-1,
    "goal", "budget" (USD or null)
  },
  "first_exposure_step": int | null,               [proposed] 1.6/3.2: B steps before it are
                                                   reused from A unchanged; null = never saw the edit
  "steps": [{
    "step": 0,
    "obs_hash": "sha256:...",                      [plan]
    "section": "pricing",                          [proposed] section in view. 3.3 needs it for
                                                   "leave by section" and the 2.4 list lacks it
    "state": {                                     [plan] 2.3 mental state
      "stage": explore|evaluate|compare|decide|confirm,
      "beliefs": [{object, attribute, judgement, evidence, confidence}],
      "doubts": [str], "intention": str
    },
    "action": {"type": <1.4 vocabulary>, ...args,  [plan] click/scroll_to/search/select_option/
               "target": {id, role, text}}         set_quantity/back/read/leave
                                                   [proposed] "target": the element as the
                                                   executor saw it, so a click is readable
                                                   without the observation
    "usage": {prompt_tokens, cached_tokens, completion_tokens},   [plan]
    "latency_ms": int                              [plan]
  }],
  "outcome": {"type": add_to_cart|checkout|leave|step_cap, "step": int, "section": str}  [plan]
}

It also writes pages.json, the page layout the viewer draws people over. In the
real pipeline this would come from the 1.3 reader (sections in visual order with
sizes, visible elements with stable ids) and 1.6 (changed ids). [proposed]
{
  "schema_version": "0.1-draft", "store": ..., "viewport": {"width", "height"},
  "pages": {"A": {"page_hash", "edit", "height", "changed_ids": [],
                  "sections": [{"name", "y", "height",
                                "elements": [{"id", "role", "text", "changed"}]}]},
            "B": {...}}
}
page_hash matches the sessions' page_hash, and element ids match action ids.

Usage: python3 gen_mock_sessions.py [--n 60] [--seed 7] [--out sessions.jsonl] [--pages-out pages.json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random

SCHEMA_VERSION = "0.1-draft"
CROWD_ID = "crowd-demo-01"
STORE = "mock-store-demo"
MODEL = "Qwen3-30B-A3B-Instruct-2507"
# Page versions = generations. Each one is an edit of the same store; the shoppers' rules never change.
EDITS = {
    "A": None,
    "B": "shipping-in-pricing",               # shipping cost shown next to the price
    "C": "pricing-first+shipping-in-pricing", # B, plus pricing moved up to right after the hero
}
VERSIONS = list(EDITS)
STEP_CAP = 20

SECTIONS = ["hero", "features", "plans", "pricing", "reviews", "shipping", "faq", "footer"]
ORDER = {"A": SECTIONS, "B": SECTIONS,
         "C": ["hero", "pricing", "plans", "features", "reviews", "shipping", "faq", "footer"]}


def first_exposure(version: str, section: str, i: int) -> bool:
    """True at the step the shopper first sees what this version changed (plan 1.6)."""
    if version == "B":
        return section == "pricing"
    if version == "C":
        return True  # pricing now sits just under the hero, inside the first screen
    return False
STAGES = ["explore", "evaluate", "compare", "decide", "confirm"]

# Mock store facts (invented).
PRICE = 16.0
SHIPPING = 4.95

ELEMENTS = {
    "hero": ("button", "Shop the roasts"),
    "features": ("link", "How we source"),
    "plans": ("button", "Add to cart"),
    "pricing": ("button", "Start subscription"),
    "reviews": ("button", "Show more reviews"),
    "shipping": ("link", "Delivery details"),
    "faq": ("button", "Can I cancel anytime?"),
    "footer": ("link", "Contact us"),
}
CART_SECTIONS = {"plans", "pricing"}

GOALS = [
    "Find a coffee subscription for daily drinking",
    "Buy a gift for a coffee-loving friend",
    "Try a new roast without committing",
    "Replace supermarket coffee with something better",
]


def h(*parts: object) -> str:
    return "sha256:" + hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def el_id(section: str) -> str:
    return "e-" + hashlib.sha256(section.encode()).hexdigest()[:6]


def sample_persona(i: int, rng: random.Random) -> dict:
    income_i = rng.choices(range(4), weights=[3, 4, 3, 1])[0]
    price_sens = min(1.0, max(0.0, rng.gauss(0.75 - 0.18 * income_i, 0.15)))
    has_budget = rng.random() < 0.45
    return {
        "persona_id": f"p{i:03d}",
        "age_band": rng.choices(["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
                                weights=[2, 4, 4, 3, 2, 1])[0],
        "income_band": ["<35k", "35-75k", "75-150k", "150k+"][income_i],
        "region": rng.choice(["Northeast", "Midwest", "South", "West"]),
        "shopping_frequency": rng.choice(["weekly", "monthly", "a few times a year"]),
        "price_sensitivity": round(price_sens, 2),
        "patience": round(rng.betavariate(2, 2), 2),
        "big_five": {k: round(rng.betavariate(2.5, 2.5), 2) for k in
                     ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]},
        "goal": rng.choice(GOALS),
        "budget": rng.choice([18, 20, 25, 30, 40]) if has_budget else None,
    }


def belief(section: str, version_seen: str, persona: dict, rng: random.Random) -> dict | None:
    conf = round(rng.uniform(0.55, 0.95), 2)
    if section == "hero":
        return {"object": "House blend", "attribute": "taste", "judgement": "sounds smooth",
                "evidence": "hero: 'smooth, chocolatey, low acid'", "confidence": conf}
    if section == "features":
        return {"object": "beans", "attribute": "sourcing", "judgement": "ethically sourced",
                "evidence": "features: 'direct trade with 6 farms'", "confidence": conf}
    if section == "plans":
        return {"object": "12 oz bag", "attribute": "size", "judgement": "right size for me",
                "evidence": "plans: 12 oz or 2 lb, whole bean or ground", "confidence": conf}
    if section == "pricing":
        fair = persona["price_sensitivity"] < 0.6
        b = {"object": "subscription", "attribute": "price",
             "judgement": "fair" if fair else "a bit high",
             "evidence": f"pricing: ${PRICE:.0f} per bag", "confidence": conf}
        if version_seen == "B":
            b["evidence"] += f" + ${SHIPPING} shipping, shown together"
        return b
    if section == "reviews":
        return {"object": "coffee", "attribute": "quality", "judgement": "people like it",
                "evidence": "reviews: 4.6 stars from 312", "confidence": conf}
    if section == "shipping":
        return {"object": "delivery", "attribute": "shipping cost",
                "judgement": f"${SHIPPING} per order", "evidence": "shipping section",
                "confidence": conf}
    if section == "faq":
        return {"object": "subscription", "attribute": "cancellation",
                "judgement": "easy to cancel", "evidence": "faq: 'cancel anytime'",
                "confidence": conf}
    return None


def simulate(persona: dict, seed: int, version: str) -> tuple[list[dict], dict, int | None]:
    """Run one mock session.

    Before the shopper first sees the edited part, nothing here reads `version`
    and the random stream is the same as on A, so the prefix equals A's exactly.
    That matches plan 3.2 (fork at first exposure).
    """
    order = ORDER[version]
    rng = random.Random(seed)
    ps, pat = persona["price_sensitivity"], persona["patience"]
    budget = persona["budget"]
    cur, stage_i = 0, 0
    beliefs: list[dict] = []
    doubts: list[str] = []
    seen: set[str] = set()
    picked_option = False
    exposure: int | None = None
    seen_version = "A"
    steps: list[dict] = []

    for i in range(STEP_CAP):
        section = order[cur]
        if exposure is None and first_exposure(version, section, i):
            exposure = i
            seen_version = "B"
            rng = random.Random(seed * 7919 + 1)  # the decisions diverge from here on

        first_visit = section not in seen
        seen.add(section)
        if first_visit:
            b = belief(section, seen_version, persona, rng)
            if b:
                beliefs = [x for x in beliefs if (x["object"], x["attribute"]) != (b["object"], b["attribute"])]
                beliefs.append(b)
            if section == "pricing" and seen_version == "A" and ps > 0.45:
                doubts.append("Shipping cost isn't shown next to the price.")
            if section == "shipping" and "Shipping cost isn't shown next to the price." in doubts:
                doubts.remove("Shipping cost isn't shown next to the price.")
                if budget and PRICE + SHIPPING > budget:
                    doubts.append(f"${PRICE + SHIPPING:.2f} with shipping is over my ${budget} budget.")
            if section == "pricing" and seen_version == "B" and budget and PRICE + SHIPPING > budget:
                doubts.append(f"${PRICE + SHIPPING:.2f} with shipping is over my ${budget} budget.")
            if section == "reviews" and persona["big_five"]["neuroticism"] > 0.65:
                doubts.append("A few reviews mention stale beans.")

        # Stage moves forward as the shopper learns more.
        if {"plans"} <= seen and stage_i < 1:
            stage_i = 1
        if picked_option and stage_i < 2:
            stage_i = 2
        if {"pricing", "plans"} <= seen and picked_option and stage_i < 3 and len(doubts) <= 1:
            stage_i = 3

        # Leave hazard.
        p_leave = 0.02 + (1 - pat) * 0.015 * i
        if section == "pricing" and first_visit:
            p_leave += ps * (0.28 if seen_version == "A" else 0.10)
        p_leave += 0.07 * len(doubts) * ps
        if any("budget" in d for d in doubts):
            p_leave += 0.25

        # Add-to-cart chance once the shopper is deciding.
        p_cart = 0.0
        if stage_i >= 3 and section in CART_SECTIONS:
            p_cart = 0.45 + 0.25 * (1 - ps) - 0.1 * len(doubts)
            if seen_version == "B":
                p_cart += 0.08

        r = rng.random()
        role, text = ELEMENTS[section]
        if r < p_leave:
            action = {"type": "leave"}
            intention = ("Leave. " + doubts[-1]) if doubts else "Leave. Not what I'm looking for."
        elif r < p_leave + p_cart:
            stage_i = 4
            action = {"type": "click", "id": el_id(section),
                      "target": {"id": el_id(section), "role": "button",
                                 "text": "Add to cart" if section == "plans" else "Start subscription"}}
            intention = "Add the 12 oz bag to my cart."
        else:
            roll = rng.random()
            if section == "plans" and not picked_option and roll < 0.7:
                action = {"type": "select_option", "id": el_id("plans/size"), "value": "12 oz",
                          "target": {"id": el_id("plans/size"), "role": "select", "text": "Bag size"}}
                picked_option = True
                intention = "Pick the 12 oz bag to see what it costs."
            elif roll < 0.12 and cur > 1:
                action = {"type": "back"}
                cur -= 1
                intention = f"Go back up to {order[cur]} to check something."
            elif roll < 0.22:
                action = {"type": "read"}
                intention = f"Read the {section} section more closely."
            elif roll < 0.28 and section in ("reviews", "faq", "features"):
                action = {"type": "click", "id": el_id(section),
                          "target": {"id": el_id(section), "role": role, "text": text}}
                intention = f"Open '{text}'."
            elif roll < 0.31:
                action = {"type": "search", "text": "decaf"}
                intention = "See if they have decaf."
            else:
                nxt = min(cur + 1, len(order) - 1)
                if stage_i >= 3 and "plans" in seen and section not in CART_SECTIONS:
                    nxt = order.index("plans")
                action = {"type": "scroll_to", "section": order[nxt]}
                intention = f"Scroll to {order[nxt]}."
                cur = nxt

        steps.append({
            "step": i,
            "obs_hash": h(version if exposure is not None else "A", section, i),
            "section": section,
            "state": {
                "stage": STAGES[stage_i],
                "beliefs": copy.deepcopy(beliefs[-4:]),
                "doubts": list(doubts),
                "intention": intention,
            },
            "action": action,
            "usage": {"prompt_tokens": 2350 + 140 * i + rng.randint(-60, 60),
                      "cached_tokens": 1820,
                      "completion_tokens": rng.randint(130, 270)},
            "latency_ms": rng.randint(520, 1450),
        })

        if action["type"] == "leave":
            return steps, {"type": "leave", "step": i, "section": section}, exposure
        if action["type"] == "click" and action["target"]["text"] in ("Add to cart", "Start subscription"):
            return steps, {"type": "add_to_cart", "step": i, "section": section}, exposure

    return steps, {"type": "step_cap", "step": STEP_CAP - 1, "section": steps[-1]["section"]}, exposure


def record(persona: dict, seed: int, version: str, steps, outcome, exposure) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": f"{CROWD_ID}/{persona['persona_id']}/{version}",
        "crowd_id": CROWD_ID,
        "store": STORE,
        "page_version": version,
        "page_hash": h(STORE, version),
        "edit": EDITS[version],
        "seed": seed,
        "model": MODEL,
        "persona": persona,
        "first_exposure_step": exposure,
        "steps": steps,
        "outcome": outcome,
    }


# Page layout as the reader would see it: (section, height_px, [(id key, role, text)]).
# The id key for each element a shopper can act on matches the one used in simulate().
PAGE = [
    ("hero", 520, [("hero/h", "heading", "Small-batch coffee, delivered"),
                   ("hero/t1", "text", "Smooth, chocolatey, low acid."),
                   ("hero/t2", "text", "Roasted the week it ships."),
                   ("hero", "button", ELEMENTS["hero"][1])]),
    ("features", 380, [("features/h", "heading", "Why people switch"),
                       ("features/t1", "text", "Direct trade with 6 farms"),
                       ("features/t2", "text", "Roasted to order"),
                       ("features", "link", ELEMENTS["features"][1])]),
    ("plans", 440, [("plans/h", "heading", "Choose your plan"),
                    ("plans/size", "select", "Bag size: 12 oz"),
                    ("plans/grind", "select", "Grind: whole bean"),
                    ("plans", "button", ELEMENTS["plans"][1])]),
    ("pricing", 320, [("pricing/h", "heading", "Pricing"),
                      ("pricing/t", "text", f"${PRICE:.0f} per bag"),
                      ("pricing/ship", "text", f"+ ${SHIPPING} shipping per order"),  # B only
                      ("pricing", "button", ELEMENTS["pricing"][1])]),
    ("reviews", 420, [("reviews/h", "heading", "Reviews"),
                      ("reviews/r", "rating", "4.6 ★ from 312 reviews"),
                      ("reviews/q", "text", "“Best beans I've had by mail.”"),
                      ("reviews", "button", ELEMENTS["reviews"][1])]),
    ("shipping", 240, [("shipping/h", "heading", "Shipping"),
                       ("shipping/t", "text", f"${SHIPPING} per order"),
                       ("shipping", "link", ELEMENTS["shipping"][1])]),
    ("faq", 320, [("faq/h", "heading", "FAQ"),
                  ("faq", "button", ELEMENTS["faq"][1]),
                  ("faq/skip", "button", "Can I skip a month?")]),
    ("footer", 180, [("footer", "link", ELEMENTS["footer"][1]),
                     ("footer/c", "text", "© Mock Roasters")]),
]
EDIT_ONLY = {"pricing/ship"}  # elements the B edit adds


def page_layout(version: str) -> dict:
    sections, y = [], 0
    by_name = {name: (height, els) for name, height, els in PAGE}
    for name in ORDER[version]:
        height, els = by_name[name]
        elements = [{"id": el_id(k), "role": role, "text": text, "changed": k in EDIT_ONLY}
                    for k, role, text in els if version != "A" or k not in EDIT_ONLY]
        sections.append({"name": name, "y": y, "height": height, "elements": elements})
        y += height
    return {"page_hash": h(STORE, version), "edit": EDITS[version], "height": y,
            "changed_ids": [el_id(k) for k in EDIT_ONLY] if version != "A" else [],
            "sections": sections}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="sessions.jsonl")
    ap.add_argument("--pages-out", default="pages.json")
    args = ap.parse_args()

    with open(args.pages_out, "w") as f:
        json.dump({"schema_version": SCHEMA_VERSION, "store": STORE,
                   "viewport": {"width": 1280, "height": 800},
                   "pages": {v: page_layout(v) for v in VERSIONS}}, f, indent=1)

    rng = random.Random(args.seed)
    with open(args.out, "w") as f:
        for i in range(1, args.n + 1):
            persona = sample_persona(i, rng)
            seed = args.seed * 1000 + i
            a_steps, a_out, _ = simulate(persona, seed, "A")
            f.write(json.dumps(record(persona, seed, "A", a_steps, a_out, None)) + "\n")
            for v in VERSIONS[1:]:
                steps, out, expo = simulate(persona, seed, v)
                # Check the 3.2 invariant: steps before first exposure equal A's.
                k = expo if expo is not None else len(steps)
                assert steps[:k] == a_steps[:k], (persona["persona_id"], v)
                f.write(json.dumps(record(persona, seed, v, steps, out, expo)) + "\n")


if __name__ == "__main__":
    main()
