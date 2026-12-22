"""Persona sampler (micro-phase 2.2): simulated US online shoppers.

Contract (proposed, frozen after lead review; see the 2.2 decision in .context):

    sample(n, seed, goals=None) -> list[Persona]
    from_survey(survey_dict, goal=..., budget=None) -> Persona
    check(persona) -> list[str]            # ids of violated consistency rules ([] = coherent)
    Persona.to_dict() / Persona.from_dict(d) / Persona.to_json()

Properties:
  * Reproducible: every persona i of ``sample(n, seed)`` comes from its own
    ``random.Random(f"{seed}:{i}")``. No global random state. Same seed gives identical
    personas, and ``sample(10, s)`` is a prefix of ``sample(100, s)``.
  * No store knowledge: the store supplies ``goals`` (strings, or dicts with optional
    ``price_hint`` USD and ``weight``).
  * Demographics (age band, region, shopping frequency, income band) are drawn straight from
    the prior tables in ``ecosim/profile/priors/*.json`` and are never resampled, so their marginals are
    exactly the tables'. Only the *dependent* block (Big Five, price sensitivity, patience, goal,
    budget) is redrawn when ``check`` rejects it.

SOURCES (full citation, table id, year, URL and method are inside each JSON file):
  age_bands.json          US Census Bureau, ACS 1-Year 2024, table B01001 (adults 18+).      SOURCED
  regions.json            US Census Bureau, ACS 1-Year 2024, B01001 by Census region.        SOURCED
  income_by_age.json      US Census Bureau, ACS 1-Year 2024, table B19037 (household income
                          by age of householder).                                             SOURCED
                          Caveat: household income / householder age, not personal.
  shopping_frequency.json Pew Research Center, "Online Shopping and Purchasing Preferences",
                          2016 (ATP Wave 13).                                                 SOURCED, but 2016
  big_five.json           ASSUMPTION: Normal(0.5, 0.17) per trait, independent. Not a measured
                          population norm; only the SD is anchored to published BFI-2 SDs.

ASSUMPTIONS in this file (not sourced; each is a named constant below):
  PRICE_SENSITIVITY_BASE_BY_INCOME, the Big Five -> price sensitivity / patience weights,
  BUDGET_PRESENT_PROB (task brief: ~20%), budget amounts, BUDGET_CAP_FRACTION and INCOME_CEILING.
  Independence of region and shopping frequency from age and income.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

PRIORS_DIR = Path(__file__).with_name("priors")

AGE_BANDS = ("18-24", "25-34", "35-44", "45-54", "55-64", "65+")
INCOME_BANDS = ("<25k", "25-50k", "50-75k", "75-100k", "100-150k", "150k+")
REGIONS = ("Northeast", "Midwest", "South", "West")
FREQUENCIES = ("weekly_or_more", "few_times_month", "less_often")
TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")

DEFAULT_GOAL = "browse the store and buy something that fits my needs"

# ---- assumptions (labelled; none of these is a sourced number) ------------------------------

# Mean price sensitivity by income band: lower income, more price-sensitive. Direction is common
# sense; the magnitudes are an assumption.
PRICE_SENSITIVITY_BASE_BY_INCOME = dict(zip(INCOME_BANDS, (0.70, 0.62, 0.54, 0.47, 0.40, 0.33)))
PRICE_SENSITIVITY_NEUROTICISM_WEIGHT = 0.15
PRICE_SENSITIVITY_NOISE_SD = 0.17

PATIENCE_CONSCIENTIOUSNESS_WEIGHT = 0.4
PATIENCE_NEUROTICISM_WEIGHT = -0.3
PATIENCE_NOISE_SD = 0.18

BUDGET_PRESENT_PROB = 0.20  # task brief: budgets present only ~20% of the time
INCOME_MIDPOINT = dict(zip(INCOME_BANDS, (12_500, 37_500, 62_500, 87_500, 125_000, 200_000)))
INCOME_CEILING = dict(zip(INCOME_BANDS, (25_000, 50_000, 75_000, 100_000, 150_000, 250_000)))
BUDGET_INCOME_FRACTION = 0.004  # a goal-free budget is ~0.4% of annual income, lognormal spread
BUDGET_CAP_FRACTION = 0.05  # no single purchase budget may exceed 5% of the band's ceiling income
MAX_RESAMPLES = 200


def _load(name: str) -> dict:
    with open(PRIORS_DIR / name, encoding="utf-8") as f:
        return json.load(f)


_AGE = _load("age_bands.json")["shares"]
_REGION = _load("regions.json")["shares"]
_FREQ = _load("shopping_frequency.json")["shares"]
_INCOME_FILE = _load("income_by_age.json")
_INCOME_BY_GROUP = {g: v["shares"] for g, v in _INCOME_FILE["by_householder_age"].items()}
_AGE_TO_GROUP = _INCOME_FILE["age_band_to_group"]
_BIG5 = _load("big_five.json")


def prior_shares() -> dict[str, dict[str, float]]:
    """The loaded prior tables (age, region, frequency, income_by_age_group). For tests/reports."""
    return {"age": dict(_AGE), "region": dict(_REGION), "frequency": dict(_FREQ),
            "income_by_group": {g: dict(v) for g, v in _INCOME_BY_GROUP.items()}}


# ---- schema ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Persona:
    persona_id: str
    age_band: str            # one of AGE_BANDS
    income_band: str         # household income, one of INCOME_BANDS
    region: str              # US Census region, one of REGIONS
    shopping_frequency: str  # one of FREQUENCIES (online purchases)
    price_sensitivity: float  # 0 (price barely matters) .. 1 (price dominates)
    patience: float          # 0 (leaves quickly) .. 1 (will keep reading and comparing)
    big_five: dict[str, float] = field(default_factory=dict)  # TRAITS -> 0..1
    goal: str = DEFAULT_GOAL
    budget: float | None = None  # USD, or None (most personas state no budget)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["big_five"] = {k: self.big_five[k] for k in TRAITS if k in self.big_five}
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Persona":
        d = dict(d)
        d["big_five"] = dict(d.get("big_five") or {})
        return cls(**d)


# ---- consistency checker (all rules in one place) -------------------------------------------

def _bad_range(p: Persona) -> bool:
    vals = [p.price_sensitivity, p.patience, *p.big_five.values()]
    return (set(p.big_five) != set(TRAITS)
            or any(not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0 for v in vals))


def _bad_category(p: Persona) -> bool:
    return (p.age_band not in AGE_BANDS or p.income_band not in INCOME_BANDS
            or p.region not in REGIONS or p.shopping_frequency not in FREQUENCIES)


def _budget_too_high(p: Persona) -> bool:
    return (p.budget is not None and p.income_band in INCOME_CEILING
            and p.budget > BUDGET_CAP_FRACTION * INCOME_CEILING[p.income_band])


def _budget_not_positive(p: Persona) -> bool:
    return p.budget is not None and not p.budget > 0


def _poor_but_price_blind(p: Persona) -> bool:
    return p.income_band == "<25k" and p.price_sensitivity < 0.10


def _rich_but_price_obsessed(p: Persona) -> bool:
    return p.income_band == "150k+" and p.price_sensitivity > 0.90


def _calm_patience_vs_extreme_anxiety(p: Persona) -> bool:
    n = p.big_five.get("neuroticism", 0.0)
    return p.patience > 0.85 and n > 0.90


def _conscientious_but_no_patience(p: Persona) -> bool:
    return p.big_five.get("conscientiousness", 0.0) > 0.90 and p.patience < 0.10


def _empty_goal(p: Persona) -> bool:
    return not isinstance(p.goal, str) or not p.goal.strip()


# (rule id, violated?, one-line reason). The ONLY place rules live.
RULES: list[tuple[str, Callable[[Persona], bool], str]] = [
    ("bad_range", _bad_range, "all scores must be in [0,1] and big_five must have exactly the five traits"),
    ("bad_category", _bad_category, "age, income, region and frequency must be known labels"),
    ("empty_goal", _empty_goal, "a persona needs a non-empty goal string"),
    ("budget_not_positive", _budget_not_positive, "a stated budget must be above $0"),
    ("budget_above_income_cap", _budget_too_high,
     "a single-purchase budget above 5% of the income band's ceiling is implausible"),
    ("poor_but_price_blind", _poor_but_price_blind,
     "a household under $25k with price sensitivity under 0.10 contradicts itself"),
    ("rich_but_price_obsessed", _rich_but_price_obsessed,
     "a household at $150k+ with price sensitivity over 0.90 is an implausible pairing"),
    ("patient_but_extreme_anxiety", _calm_patience_vs_extreme_anxiety,
     "patience over 0.85 together with neuroticism over 0.90 contradict each other"),
    ("conscientious_but_impatient", _conscientious_but_no_patience,
     "conscientiousness over 0.90 together with patience under 0.10 contradict each other"),
]


def check(persona: Persona) -> list[str]:
    """Ids of every rule this persona violates; an empty list means coherent."""
    return [rid for rid, violated, _ in RULES if violated(persona)]


# ---- sampling -------------------------------------------------------------------------------

def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))


def _weighted(rng: random.Random, shares: dict[str, float], order: Iterable[str]) -> str:
    keys = list(order)
    return rng.choices(keys, weights=[shares[k] for k in keys])[0]


def _parse_goals(goals: Iterable[Any] | None) -> list[tuple[str, float | None, float]]:
    out: list[tuple[str, float | None, float]] = []
    for g in goals or []:
        if isinstance(g, str):
            out.append((g, None, 1.0))
        else:
            out.append((str(g["goal"]), g.get("price_hint"), float(g.get("weight", 1.0))))
    return out or [(DEFAULT_GOAL, None, 1.0)]


def _dependent_block(rng: random.Random, income: str, goals: list) -> dict[str, Any]:
    mean, sd = _BIG5["mean"], _BIG5["sd"]
    big5 = {t: round(_clip(rng.gauss(mean[t], sd)), 3) for t in TRAITS}
    ps = _clip(PRICE_SENSITIVITY_BASE_BY_INCOME[income]
               + PRICE_SENSITIVITY_NEUROTICISM_WEIGHT * (big5["neuroticism"] - 0.5)
               + rng.gauss(0, PRICE_SENSITIVITY_NOISE_SD))
    pat = _clip(0.5 + PATIENCE_CONSCIENTIOUSNESS_WEIGHT * (big5["conscientiousness"] - 0.5)
                + PATIENCE_NEUROTICISM_WEIGHT * (big5["neuroticism"] - 0.5)
                + rng.gauss(0, PATIENCE_NOISE_SD))
    text, hint, _ = rng.choices(goals, weights=[g[2] for g in goals])[0]
    budget = None
    if rng.random() < BUDGET_PRESENT_PROB:
        if hint:
            amount = hint * rng.lognormvariate(0.1, 0.3)
        else:
            amount = INCOME_MIDPOINT[income] * BUDGET_INCOME_FRACTION * rng.lognormvariate(0, 0.6)
        budget = float(max(5, 5 * round(amount / 5)))
    return {"big_five": big5, "price_sensitivity": round(ps, 3), "patience": round(pat, 3),
            "goal": text, "budget": budget}


def sample(n: int, seed: int, goals: Iterable[Any] | None = None) -> list[Persona]:
    """n coherent personas, reproducible from ``seed``.

    ``goals``: the store's goal list. Each item is a string or a dict
    ``{"goal": str, "price_hint": USD (optional), "weight": float (optional)}``. A ``price_hint``
    anchors the budget (when one is stated) and lets the checker steer low-income personas away
    from goals they could not afford.
    """
    parsed = _parse_goals(goals)
    out = []
    for i in range(n):
        rng = random.Random(f"{seed}:{i}")
        age = _weighted(rng, _AGE, AGE_BANDS)
        region = _weighted(rng, _REGION, REGIONS)
        freq = _weighted(rng, _FREQ, FREQUENCIES)
        income = _weighted(rng, _INCOME_BY_GROUP[_AGE_TO_GROUP[age]], INCOME_BANDS)
        for _ in range(MAX_RESAMPLES):
            p = Persona(persona_id=f"s{seed}-p{i:05d}", age_band=age, income_band=income, region=region,
                        shopping_frequency=freq, **_dependent_block(rng, income, parsed))
            if not check(p):
                out.append(p)
                break
        else:
            raise RuntimeError(f"no coherent persona for index {i} after {MAX_RESAMPLES} tries; "
                               "the goal list may be unaffordable for this income band")
    return out


# ---- OPeRA-style survey mapping (ISOLATED; field names are ASSUMED until 5.1) ----------------

# Expected survey dict (assumed names; the real OPeRA names are unknown until 5.1 reads the card):
#   user_id              any   -> persona_id "opera-<user_id>"
#   age                  int years (or age_band: one of AGE_BANDS)
#   household_income     USD number (or income_band: one of INCOME_BANDS)
#   state                US state name/abbrev (or region: one of REGIONS)
#   shopping_frequency   label in FREQUENCIES, or purchases per month (number)       [optional]
#   price_sensitivity    1-5 Likert "price consciousness"                           [optional]
#   patience             1-5 Likert                                                 [optional]
#   big_five             {openness, conscientiousness, extraversion, agreeableness,
#                         neuroticism}: 1-5 Likert each                              [required]
# When OPeRA's real fields are known, change ONLY SURVEY_FIELDS and the helpers below.
SURVEY_FIELDS = {
    "id": "user_id", "age": "age", "age_band": "age_band", "income": "household_income",
    "income_band": "income_band", "state": "state", "region": "region",
    "frequency": "shopping_frequency", "price": "price_sensitivity", "patience": "patience",
    "big_five": "big_five",
}
LIKERT_MIN, LIKERT_MAX = 1.0, 5.0

_STATE_REGION = {
    **dict.fromkeys("CT ME MA NH RI VT NJ NY PA".split(), "Northeast"),
    **dict.fromkeys("IL IN MI OH WI IA KS MN MO NE ND SD".split(), "Midwest"),
    **dict.fromkeys("DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX".split(), "South"),
    **dict.fromkeys("AZ CO ID MT NV NM UT WY AK CA HI OR WA".split(), "West"),
}
_STATE_NAMES = {
    "connecticut": "CT", "maine": "ME", "massachusetts": "MA", "new hampshire": "NH", "rhode island": "RI",
    "vermont": "VT", "new jersey": "NJ", "new york": "NY", "pennsylvania": "PA", "illinois": "IL",
    "indiana": "IN", "michigan": "MI", "ohio": "OH", "wisconsin": "WI", "iowa": "IA", "kansas": "KS",
    "minnesota": "MN", "missouri": "MO", "nebraska": "NE", "north dakota": "ND", "south dakota": "SD",
    "delaware": "DE", "district of columbia": "DC", "florida": "FL", "georgia": "GA", "maryland": "MD",
    "north carolina": "NC", "south carolina": "SC", "virginia": "VA", "west virginia": "WV",
    "alabama": "AL", "kentucky": "KY", "mississippi": "MS", "tennessee": "TN", "arkansas": "AR",
    "louisiana": "LA", "oklahoma": "OK", "texas": "TX", "arizona": "AZ", "colorado": "CO", "idaho": "ID",
    "montana": "MT", "nevada": "NV", "new mexico": "NM", "utah": "UT", "wyoming": "WY", "alaska": "AK",
    "california": "CA", "hawaii": "HI", "oregon": "OR", "washington": "WA",
}


def _age_band(years: float) -> str:
    if years < 18:
        raise ValueError(f"persona must be an adult, got age {years}")
    for hi, band in ((25, "18-24"), (35, "25-34"), (45, "35-44"), (55, "45-54"), (65, "55-64")):
        if years < hi:
            return band
    return "65+"


def _income_band(usd: float) -> str:
    for hi, band in ((25_000, "<25k"), (50_000, "25-50k"), (75_000, "50-75k"),
                     (100_000, "75-100k"), (150_000, "100-150k")):
        if usd < hi:
            return band
    return "150k+"


def _likert(x: float) -> float:
    return _clip((float(x) - LIKERT_MIN) / (LIKERT_MAX - LIKERT_MIN))


def from_survey(survey: dict[str, Any], goal: str = DEFAULT_GOAL, budget: float | None = None) -> Persona:
    """Map one OPeRA-style per-user survey row to a Persona. See the field list above.

    Field names are ASSUMED (5.1 has not read the OPeRA card yet). Raises ValueError on a missing
    required field or an unknown label. ``goal``/``budget`` are not survey fields; the caller supplies
    them (Test 1 derives them from the user's session). Unlike ``sample`` this never resamples: a
    real person is kept as they are, and ``check`` is available to flag oddities.
    """
    f = SURVEY_FIELDS

    def get(key: str) -> Any:
        return survey.get(f[key])

    if get("age_band") is not None:
        age = get("age_band")
    elif get("age") is not None:
        age = _age_band(float(get("age")))
    else:
        raise ValueError("survey needs 'age' or 'age_band'")

    if get("income_band") is not None:
        income = get("income_band")
    elif get("income") is not None:
        income = _income_band(float(get("income")))
    else:
        raise ValueError("survey needs 'household_income' or 'income_band'")

    region = get("region")
    if region is None:
        st = str(get("state") or "").strip()
        st = _STATE_NAMES.get(st.lower(), st.upper())
        region = _STATE_REGION.get(st)
        if region is None:
            raise ValueError("survey needs 'region' or a recognisable US 'state'")

    raw5 = get("big_five")
    if not isinstance(raw5, dict) or set(raw5) != set(TRAITS):
        raise ValueError(f"survey 'big_five' must have exactly {TRAITS}")
    big5 = {t: round(_likert(raw5[t]), 3) for t in TRAITS}

    freq = get("frequency")
    if freq is None:
        freq = "less_often"  # the weakest claim when unknown
    elif not isinstance(freq, str):
        freq = "weekly_or_more" if freq >= 4 else "few_times_month" if freq >= 2 else "less_often"
    if freq not in FREQUENCIES:
        raise ValueError(f"unknown shopping_frequency {freq!r}")

    ps = get("price")
    ps = PRICE_SENSITIVITY_BASE_BY_INCOME.get(income, 0.5) if ps is None else _likert(ps)
    pat = get("patience")
    if pat is None:  # same deterministic part as the sampler, without noise
        pat = _clip(0.5 + PATIENCE_CONSCIENTIOUSNESS_WEIGHT * (big5["conscientiousness"] - 0.5)
                    + PATIENCE_NEUROTICISM_WEIGHT * (big5["neuroticism"] - 0.5))
    else:
        pat = _likert(pat)

    uid = get("id")
    return Persona(persona_id=f"opera-{uid}" if uid is not None else "opera-unknown", age_band=age,
                   income_band=income, region=region, shopping_frequency=freq,
                   price_sensitivity=round(ps, 3), patience=round(pat, 3), big_five=big5,
                   goal=goal, budget=budget)
