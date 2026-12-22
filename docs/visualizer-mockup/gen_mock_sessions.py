#!/usr/bin/env python3
"""Write mock shopper sessions and the page layout for the crowd-viewer mockup.

MOCK DATA. Every person, store fact and number here is invented. Nothing comes from a model run or from census
tables.

sessions.jsonl is written by the real session logger (ecosim.simulation.episode_logger, docs/logs.md), fed with
made-up observations, so mock and real logs have the same format by construction. pages.json is the viewer's own
file (ecosim.visualization.records): the layout of the page each version's sessions run on.

The mock store is a single page, so every step of a session is on that page. Real sessions cross pages.

Usage: python3 gen_mock_sessions.py [--n 60] [--seed 7] [--out sessions.jsonl] [--pages-out pages.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import hashlib
import random
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ecosim.config.action_config import Action  # noqa: E402
from ecosim.simulation.episode_logger import SessionLog, append_jsonl, validate_record  # noqa: E402
from ecosim.visualization.records import page_layout, pages_doc  # noqa: E402

CROWD_ID = "crowd-demo-01"
STORE = "mock-store-demo"
MODEL = "Qwen3-30B-A3B-Instruct-2507"
ENTRY = "/index.html"
STARTED_AT = "2026-12-22T18:00:00Z"  # fixed, so the files are the same on every run
# The real log format has two page versions: A is the store as it is, B is A with one edit.
EDITS = {"A": None, "B": "shipping-in-pricing"}  # B shows the shipping cost next to the price
VERSIONS = list(EDITS)
STEP_CAP = 20

SECTIONS = ["hero", "features", "plans", "pricing", "reviews", "shipping", "faq", "footer"]


def exposed(version: str, section: str) -> bool:
    """True when what version B changed is in view (plan 1.6)."""
    return version == "B" and section == "pricing"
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


def page_hash(version: str) -> str:
    return "pv-" + hashlib.sha256(f"{STORE}|{version}".encode()).hexdigest()[:16]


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
    conf = rng.choice(["medium", "high", "high"])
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


def simulate(persona: dict, seed: int, version: str) -> tuple[list[dict], str]:
    """Run one mock session: (the steps as keyword arguments for SessionLog.add_step, how it ended).

    Before the shopper first sees the edited part, nothing here reads `version` and the random stream is the same
    as on A, so the prefix equals A's exactly, apart from the page_hash. That matches plan 3.2 (fork at first
    exposure).
    """
    order = SECTIONS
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
    in_cart = False

    for i in range(STEP_CAP):
        section = order[cur]
        if exposure is None and exposed(version, section):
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
        text = ELEMENTS[section][1]
        kind = None  # the store's purchase-intent kind for this action, if any (docs/logs.md)
        if in_cart:
            # The mock store has no cart or checkout page, so a shopper who has added to cart is done.
            action = Action("leave")
            intention = "Done here. It's in my cart."
        elif r < p_leave:
            action = Action("leave")
            intention = ("Leave. " + doubts[-1]) if doubts else "Leave. Not what I'm looking for."
        elif r < p_leave + p_cart:
            stage_i = 4
            action, kind, in_cart = Action("click", el_id(section)), "add_to_cart", True
            intention = "Add the 12 oz bag to my cart."
        else:
            roll = rng.random()
            if section == "plans" and not picked_option and roll < 0.7:
                action, kind = Action("select_option", el_id("plans/size"), value="12 oz"), "option"
                picked_option = True
                intention = "Pick the 12 oz bag to see what it costs."
            elif roll < 0.12 and cur > 1:
                action = Action("back")
                cur -= 1
                intention = f"Go back up to {order[cur]} to check something."
            elif roll < 0.22:
                action = Action("read")
                intention = f"Read the {section} section more closely."
            elif roll < 0.28 and section in ("reviews", "faq", "features"):
                action = Action("click", el_id(section))
                intention = f"Open '{text}'."
            elif roll < 0.31:
                action = Action("search", el_id("hero/search"), text="decaf")
                intention = "See if they have decaf."
            else:
                nxt = min(cur + 1, len(order) - 1)
                if stage_i >= 3 and "plans" in seen and section not in CART_SECTIONS:
                    nxt = order.index("plans")
                action = Action("scroll_to", order[nxt])
                intention = f"Scroll to {order[nxt]}."
                cur = nxt

        steps.append(dict(
            obs=observation(version, section, h(version if exposure is not None else "A", section, i)),
            state={"stage": STAGES[stage_i], "beliefs": copy.deepcopy(beliefs[-4:]),
                   "doubts": list(doubts), "intention": intention},
            action=action,
            info=NS(purchase_intent=kind is not None, purchase_kind=kind, navigated=False, error=None),
            page_hash=page_hash(version), exposed=exposed(version, section),
            usage={"prompt_tokens": 2350 + 140 * i + rng.randint(-60, 60),
                   "cached_tokens": 1820,
                   "completion_tokens": rng.randint(130, 270)},
            latency_ms=rng.randint(520, 1450)))

        if action.type == "leave":
            return steps, "leave"

    return steps, "step_cap"


def record(persona: dict, seed: int, version: str, steps: list[dict], end: str, baseline: dict | None) -> dict:
    """The finished session record, written through the real logger. On B, `baseline` is the same shopper's A
    session: the steps before the first exposure are its steps (plan 3.2), so they are not counted in B's usage."""
    fork = None
    if baseline is not None:
        k = next((i for i, s in enumerate(steps) if s["exposed"]), len(steps))
        fork = {"session_id": baseline["session_id"], "step": k}
    log = SessionLog.start(crowd_id=CROWD_ID, store=STORE, page_version=version, edit=EDITS[version],
                           entry_path=ENTRY, seed=seed, model=MODEL, prompt_commit="mock", variant="full",
                           persona=persona, forked_from=fork, started_at=STARTED_AT)
    for s in steps:
        log.add_step(**s)
    own = steps[fork["step"]:] if fork else steps
    tokens_in = sum(s["usage"]["prompt_tokens"] for s in own)
    tokens_out = sum(s["usage"]["completion_tokens"] for s in own)
    rec = log.finish(end, usd=round((tokens_in * 0.10 + tokens_out * 0.30) / 1e6, 6))
    rec["wall_seconds"] = round(sum(s["latency_ms"] for s in own) / 1000, 3)  # not the generator's own run time
    problems = validate_record(rec)
    assert not problems, problems
    return rec


# Page layout as the reader would see it: (section, height_px, [(id key, role, text)]).
# The id key for each element a shopper can act on matches the one used in simulate().
PAGE = [
    ("hero", 520, [("hero/h", "heading", "Small-batch coffee, delivered"),
                   ("hero/t1", "text", "Smooth, chocolatey, low acid."),
                   ("hero/t2", "text", "Roasted the week it ships."),
                   ("hero", "button", ELEMENTS["hero"][1]),
                   ("hero/search", "link", "Search the shop")]),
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


def elements_for(version: str, name: str) -> list[dict]:
    els = next(e for n, _, e in PAGE if n == name)
    return [{"id": el_id(k), "role": role, "text": text, "changed": k in EDIT_ONLY}
            for k, role, text in els if version != "A" or k not in EDIT_ONLY]


def page_for(version: str) -> dict:
    sections, y = [], 0
    for name, height, _ in PAGE:
        sections.append({"name": name, "y": y, "height": height, "elements": elements_for(version, name)})
        y += height
    return page_layout(page_hash=page_hash(version), edit=EDITS[version], height=y,
                       changed_ids=[el_id(k) for k in EDIT_ONLY] if version != "A" else [],
                       sections=sections)


def observation(version: str, section: str, obs_hash: str):
    """What the logger reads from an observation, for a shopper whose screen shows exactly `section`."""
    pg = page_for(version)
    here = next(s for s in pg["sections"] if s["name"] == section)
    return NS(url=ENTRY, obs_hash=obs_hash, viewport=NS(scroll_y=here["y"], height=here["height"]),
              sections=[NS(id=s["name"], heading=s["name"].capitalize(), tag="", y_top=s["y"],
                           y_bottom=s["y"] + s["height"]) for s in pg["sections"]],
              elements=[NS(id=e["id"], role=e["role"], name=e["text"]) for s in pg["sections"] for e in s["elements"]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="sessions.jsonl")
    ap.add_argument("--pages-out", default="pages.json")
    args = ap.parse_args()

    with open(args.pages_out, "w") as f:
        json.dump(pages_doc(store=STORE, pages={v: page_for(v) for v in VERSIONS}), f, indent=1)

    rng = random.Random(args.seed)
    open(args.out, "w").close()
    for i in range(1, args.n + 1):
        persona = sample_persona(i, rng)
        seed = args.seed * 1000 + i
        a_rec = record(persona, seed, "A", *simulate(persona, seed, "A"), None)
        b_rec = record(persona, seed, "B", *simulate(persona, seed, "B"), a_rec)
        # Check the 3.2 invariant: the steps before first exposure are A's, apart from the page_hash.
        k = b_rec["forked_from"]["step"]
        strip = lambda steps: [{f: v for f, v in s.items() if f != "page_hash"} for s in steps]  # noqa: E731
        assert strip(b_rec["steps"][:k]) == strip(a_rec["steps"][:k]), persona["persona_id"]
        for rec in (a_rec, b_rec):
            append_jsonl(args.out, rec)


if __name__ == "__main__":
    main()
