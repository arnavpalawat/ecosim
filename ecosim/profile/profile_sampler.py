"""Persona sampler (micro-phase 2.2): simulated US online shoppers.

Contract (proposed, frozen after lead review; see the 2.2 decision in .context):

    sample(n, seed, goals=None) -> list[Persona]
    from_survey(survey_dict, goal=..., budget=None, user_id=None) -> Persona   (real OPeRA keys, 5.1)
    survey_coverage(survey_dict) -> ("full" | "partial" | "none", fields not from the survey)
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
    # None = unknown (OPeRA personas only; the sampler never produces None)
    age_band: str | None            # one of AGE_BANDS
    income_band: str | None         # household income, one of INCOME_BANDS
    region: str | None              # US Census region, one of REGIONS
    shopping_frequency: str | None  # one of FREQUENCIES (online purchases)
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
    # None means "unknown" and is allowed for age, income and frequency (OPeRA surveys can omit them)
    return ((p.age_band is not None and p.age_band not in AGE_BANDS)
            or (p.income_band is not None and p.income_band not in INCOME_BANDS)
            or (p.region is not None and p.region not in REGIONS)
            or (p.shopping_frequency is not None and p.shopping_frequency not in FREQUENCIES))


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


def _price_and_patience(rng: random.Random | None, income: str | None,
                        big5: dict[str, float]) -> tuple[float, float]:
    """The labelled-assumption formulas, shared by ``sample`` and ``from_survey`` (draw order: ps, then patience).
    ``rng=None`` gives the formula's expected value (no noise, no randomness). An unknown income uses a neutral
    base of 0.5."""
    noise = (lambda sd: rng.gauss(0, sd)) if rng is not None else (lambda sd: 0.0)
    ps = _clip(PRICE_SENSITIVITY_BASE_BY_INCOME.get(income, 0.5)
               + PRICE_SENSITIVITY_NEUROTICISM_WEIGHT * (big5["neuroticism"] - 0.5)
               + noise(PRICE_SENSITIVITY_NOISE_SD))
    pat = _clip(0.5 + PATIENCE_CONSCIENTIOUSNESS_WEIGHT * (big5["conscientiousness"] - 0.5)
                + PATIENCE_NEUROTICISM_WEIGHT * (big5["neuroticism"] - 0.5)
                + noise(PATIENCE_NOISE_SD))
    return ps, pat


def _dependent_block(rng: random.Random, income: str, goals: list) -> dict[str, Any]:
    mean, sd = _BIG5["mean"], _BIG5["sd"]
    big5 = {t: round(_clip(rng.gauss(mean[t], sd)), 3) for t in TRAITS}
    ps, pat = _price_and_patience(rng, income, big5)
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


# ---- OPeRA survey mapping (5.1; real key names from decision 0012 and the verified structure) --

# Real survey shape (nested dict; every value a string):
#   "Demographic Information": "Age" ("18-24 years old", "25-34 years old", ...),
#       "Yearly household income or stipend" ("Less than $25,000", "$25,000-$49,999", ... "Prefer not to say"),
#       "City" (free text, rarely with a state), Gender / Education / Living situation / Employment (unused)
#   "Shopping Preference": "Online shopping frequency" (e.g. "Once to twice a week"), plus a block of Likert
#       statements (unused: see below)
#   "Personality": "Big Five Scores": Extraversion, Agreeableness, Conscientiousness, "Emotional Stability",
#       "Intellect", each "Extremely low" .. "Extremely high"
#
# ASSUMPTION (not measured): category -> number is this fixed table (the midpoint of five equal bins).
LEVEL_VALUE = {"extremely low": 0.1, "low": 0.3, "medium": 0.5, "high": 0.7, "extremely high": 0.9}
# Persona trait <- (survey key, inverted?). Emotional Stability is the inverse of neuroticism (value 1 - x);
# Intellect (the IPIP/Goldberg label) is taken as openness to experience.
BIG5_SURVEY_KEY = {"openness": ("Intellect", False), "conscientiousness": ("Conscientiousness", False),
                   "extraversion": ("Extraversion", False), "agreeableness": ("Agreeableness", False),
                   "neuroticism": ("Emotional Stability", True)}
# Income labels -> our bands. "Prefer not to say" (or anything unrecognised) -> None (unknown).
INCOME_LABELS = {"less than $25,000": "<25k", "$25,000-$49,999": "25-50k", "$50,000-$74,999": "50-75k",
                 "$75,000-$99,999": "75-100k", "$100,000-$149,999": "100-150k", "$150,000 or more": "150k+"}
# Shopping-frequency labels -> FREQUENCIES. "Once every couple of weeks" is ~2 per month, so few_times_month.
FREQUENCY_LABELS = {"more than three times a week": "weekly_or_more", "once to twice a week": "weekly_or_more",
                    "once every couple of weeks": "few_times_month", "once a month": "few_times_month",
                    "less than once a month": "less_often"}
# FIELDS THE SCHEMA CANNOT HOLD OR WE DO NOT USE: gender, education, living situation, employment, the free-text
# self description, MBTI, Amazon Prime, monthly spend, and the 12 Likert shopping statements (some, e.g. "look
# carefully for best value", would inform price_sensitivity, but the brief fixes that field to the sampler's
# labelled assumptions, so the survey signal is deliberately not used).
# PERSONA FIELDS WITH NO SURVEY SOURCE (derived, seeded by user_id; labelled assumptions, not data):
#   price_sensitivity, patience: the expected value of the sampler's formulas (income base + Big Five weights, NO
#   noise), a deterministic function of survey fields only; unknown income uses the neutral base 0.5.
#   region: the survey has only a free-text City. A trailing ", ST" state is used when present (a minority);
#   otherwise None. RULE: an OPeRA persona holds only what the survey says or values derived from it
#   deterministically; nothing is drawn at random.
# UNKNOWN VALUES: age, income, region and frequency may be None when the survey doesn't give them; ``check`` accepts None
# for exactly those four fields. A missing Big Five trait is filled with the neutral 0.5 and reported by
# ``survey_coverage``.

_DEMO, _SHOP, _PERS = "Demographic Information", "Shopping Preference", "Personality"


def _nested(survey: dict, *path: str) -> Any:
    cur: Any = survey
    for k in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _label(v: Any) -> str:
    return str(v).strip().lower() if isinstance(v, str) else ""


def _survey_age_band(survey: dict) -> str | None:
    import re
    txt = _label(_nested(survey, _DEMO, "Age"))
    m = re.match(r"(\d+)\s*(?:-\s*(\d+))?", txt)
    if not m:
        return None
    lo = int(m.group(1))
    return _age_band(float(lo)) if lo >= 18 else None


def _survey_region(survey: dict) -> str | None:
    """Region from a trailing ", ST" state in City; otherwise None (unknown, never imputed)."""
    import re
    city = _nested(survey, _DEMO, "City")
    if isinstance(city, str):
        m = re.search(r",\s*([A-Za-z]{2})\s*\.?$", city.strip())
        if m:
            return _STATE_REGION.get(m.group(1).upper())
    return None


def _survey_big5(survey: dict) -> tuple[dict[str, float], list[str]]:
    big5, missing = {}, []
    for trait, (key, inverted) in BIG5_SURVEY_KEY.items():
        v = LEVEL_VALUE.get(_label(_nested(survey, _PERS, "Big Five Scores", key)))
        if v is None:
            missing.append(trait)
            v = 0.5
        big5[trait] = round(1.0 - v if inverted else v, 3)
    return big5, missing


def survey_coverage(survey: dict | None) -> tuple[str, list[str]]:
    """("full" | "partial" | "none", fields NOT taken from the survey).

    none: no survey. full: age, income, frequency and all five traits come from the survey. partial: a survey
    exists but at least one of those is unknown. Region (often unknown), price_sensitivity and patience are not counted against "full".
    """
    if not survey:
        return "none", ["age_band", "income_band", "shopping_frequency", *TRAITS]
    lacking = []
    if _survey_age_band(survey) is None:
        lacking.append("age_band")
    if INCOME_LABELS.get(_label(_nested(survey, _DEMO, "Yearly household income or stipend"))) is None:
        lacking.append("income_band")
    if FREQUENCY_LABELS.get(_label(_nested(survey, _SHOP, "Online shopping frequency"))) is None:
        lacking.append("shopping_frequency")
    lacking += _survey_big5(survey)[1]
    return ("partial" if lacking else "full"), lacking


def _age_band(years: float) -> str:
    for hi, band in ((25, "18-24"), (35, "25-34"), (45, "35-44"), (55, "45-54"), (65, "55-64")):
        if years < hi:
            return band
    return "65+"


def from_survey(survey: dict[str, Any], goal: str = DEFAULT_GOAL, budget: float | None = None,
                user_id: Any = None) -> Persona:
    """Map one real OPeRA survey dict (see the key shape above) to a Persona.

    ``user_id`` only names the persona ("opera-<id>"); nothing is random, so the output never depends on it
    otherwise. ``goal``/``budget`` are not survey fields.
    Raises ValueError for an empty survey (such users have no persona; see ``survey_coverage``). Unknown
    age/income/region/frequency become None. Unlike ``sample`` this never resamples for coherence.
    """
    if not survey or not isinstance(survey, dict):
        raise ValueError("empty survey: no persona available")
    age = _survey_age_band(survey)
    income = INCOME_LABELS.get(_label(_nested(survey, _DEMO, "Yearly household income or stipend")))
    freq = FREQUENCY_LABELS.get(_label(_nested(survey, _SHOP, "Online shopping frequency")))
    region = _survey_region(survey)
    big5, _missing = _survey_big5(survey)
    ps, pat = _price_and_patience(None, income, big5)  # expected value: no randomness
    return Persona(persona_id=f"opera-{user_id}" if user_id is not None else "opera-unknown", age_band=age,
                   income_band=income, region=region, shopping_frequency=freq,
                   price_sensitivity=round(ps, 3), patience=round(pat, 3), big_five=big5,
                   goal=goal, budget=budget)


_STATE_REGION = {
    **dict.fromkeys("CT ME MA NH RI VT NJ NY PA".split(), "Northeast"),
    **dict.fromkeys("IL IN MI OH WI IA KS MN MO NE ND SD".split(), "Midwest"),
    **dict.fromkeys("DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX".split(), "South"),
    **dict.fromkeys("AZ CO ID MT NV NM UT WY AK CA HI OR WA".split(), "West"),
}
