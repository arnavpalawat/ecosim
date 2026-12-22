"""Tests for ecosim.profile.profile_sampler (2.2).

Marginal tolerance: for a cell with prior share p and n draws, the standard error is
sqrt(p(1-p)/n). We allow 4.5 SE (+0.002): a fixed-seed test, so this is not a flake guard but
a statement that the sampler matches the tables up to sampling noise (false-alarm rate ~7e-6/cell).
"""

import json
import math
from collections import Counter

import pytest

from ecosim.profile import profile_sampler as P

N = 20_000
GOALS = [
    {"goal": "buy a cheap phone case", "price_hint": 20, "weight": 3},
    {"goal": "buy a large sofa", "price_hint": 1800, "weight": 1},
    "look around",
]


@pytest.fixture(scope="module")
def crowd():
    return P.sample(N, seed=7, goals=GOALS)


def _close(counter, total, shares, label):
    for k, p in shares.items():
        tol = 4.5 * math.sqrt(p * (1 - p) / total) + 0.002
        assert abs(counter.get(k, 0) / total - p) <= tol, (label, k, counter.get(k, 0) / total, p)


def test_same_seed_identical_and_prefix():
    a, b = P.sample(50, 3), P.sample(50, 3)
    assert a == b and [p.to_json() for p in a] == [p.to_json() for p in b]
    assert P.sample(10, 3) == a[:10]


def test_different_seeds_differ():
    assert P.sample(30, 1) != P.sample(30, 2)
    assert P.sample(1, 1)[0].persona_id != P.sample(1, 2)[0].persona_id


def test_no_global_random_state():
    import random
    random.seed(99)
    before = random.random()
    random.seed(99)
    P.sample(20, 5)
    assert random.random() == before


def test_marginals_match_priors(crowd):
    pr = P.prior_shares()
    _close(Counter(p.age_band for p in crowd), N, pr["age"], "age")
    _close(Counter(p.region for p in crowd), N, pr["region"], "region")
    _close(Counter(p.shopping_frequency for p in crowd), N, pr["frequency"], "frequency")


def test_income_given_age_matches_cross_tab(crowd):
    pr = P.prior_shares()["income_by_group"]
    for age, group in P._AGE_TO_GROUP.items():
        rows = [p for p in crowd if p.age_band == age]
        _close(Counter(p.income_band for p in rows), len(rows), pr[group], f"income|{age}")


def test_budget_rate_about_20_percent(crowd):
    rate = sum(p.budget is not None for p in crowd) / N
    assert abs(rate - 0.20) < 4.5 * math.sqrt(0.2 * 0.8 / N) + 0.002


def test_dependencies_and_all_coherent(crowd):
    assert all(P.check(p) == [] for p in crowd)
    mean = lambda xs: sum(xs) / len(xs)
    low = mean([p.price_sensitivity for p in crowd if p.income_band == "<25k"])
    high = mean([p.price_sensitivity for p in crowd if p.income_band == "150k+"])
    assert low - high > 0.25
    # goals priced above what an income band can afford are steered away, with a budget present
    assert all(p.budget is None or p.budget <= 0.05 * P.INCOME_CEILING[p.income_band] for p in crowd)
    poor_sofa = [p.budget for p in crowd if p.income_band == "<25k" and p.goal == "buy a large sofa"]
    assert poor_sofa and all(b is None or b <= 1250 for b in poor_sofa)


def _base(**kw):
    d = dict(persona_id="x", age_band="35-44", income_band="50-75k", region="West",
             shopping_frequency="few_times_month", price_sensitivity=0.5, patience=0.5,
             big_five=dict.fromkeys(P.TRAITS, 0.5), goal="g", budget=None)
    d.update(kw)
    return P.Persona(**d)


def test_checker_accepts_baseline_and_rejects_planted():
    assert P.check(_base()) == []
    b5 = lambda **kw: {**dict.fromkeys(P.TRAITS, 0.5), **kw}
    planted = {
        "budget_above_income_cap": _base(income_band="<25k", budget=5000),
        "budget_not_positive": _base(budget=0),
        "poor_but_price_blind": _base(income_band="<25k", price_sensitivity=0.02),
        "rich_but_price_obsessed": _base(income_band="150k+", price_sensitivity=0.97),
        "patient_but_extreme_anxiety": _base(patience=0.95, big_five=b5(neuroticism=0.97)),
        "conscientious_but_impatient": _base(patience=0.02, big_five=b5(conscientiousness=0.97)),
        "bad_range": _base(patience=1.4),
        "bad_category": _base(region="Atlantis"),
        "empty_goal": _base(goal="  "),
    }
    assert set(planted) == {rid for rid, _, _ in P.RULES}  # every rule is exercised
    for rid, persona in planted.items():
        assert rid in P.check(persona), rid


def test_unfixable_persona_raises_not_loops(monkeypatch):
    monkeypatch.setattr(P, "check", lambda p: ["always_bad"])
    monkeypatch.setattr(P, "MAX_RESAMPLES", 3)
    with pytest.raises(RuntimeError):
        P.sample(1, 1)


def test_json_round_trip(crowd):
    for p in crowd[:200]:
        assert P.Persona.from_dict(json.loads(p.to_json())) == p
    assert set(crowd[0].to_dict()) == {"persona_id", "age_band", "income_band", "region",
                                       "shopping_frequency", "price_sensitivity", "patience",
                                       "big_five", "goal", "budget"}


def _survey(**over):
    """Invented values in the real OPeRA key shape."""
    s = {"Demographic Information": {"Gender": "X", "Age": "25-34 years old", "City": "Springfield",
                                     "Yearly household income or stipend": "$50,000-$74,999"},
         "Shopping Preference": {"Online shopping frequency": "Once to twice a week"},
         "Personality": {"MBTI personality type": "XXXX",
                         "Big Five Scores": {"Extraversion": "Low", "Agreeableness": "High",
                                             "Conscientiousness": "Extremely high",
                                             "Emotional Stability": "Extremely low", "Intellect": "Medium"}}}
    for path, v in over.items():
        a, b = path.split("|")[:2], path.split("|")[2:]
        d = s[a[0]] if not b else s[a[0]][a[1]]
        if b:
            d[b[0]] = v
        else:
            d[a[1]] = v
    return s


def test_from_survey_real_shape_mapping():
    p = P.from_survey(_survey(), goal="buy a lamp", budget=40, user_id="u1")
    assert (p.persona_id, p.age_band, p.income_band, p.shopping_frequency) == (
        "opera-u1", "25-34", "50-75k", "weekly_or_more")
    assert p.big_five == {"openness": 0.5, "conscientiousness": 0.9, "extraversion": 0.3,
                          "agreeableness": 0.7, "neuroticism": 0.9}  # neuroticism = 1 - Emotional Stability
    assert p.region is None  # City has no state suffix: unknown, never imputed
    # expected value of the sampler formulas, no noise: base(50-75k)=0.54 + 0.15*(0.9-0.5); 0.5 + 0.4*0.4 - 0.3*0.4
    assert p.price_sensitivity == 0.6 and p.patience == 0.54
    assert (p.goal, p.budget) == ("buy a lamp", 40)
    assert P.survey_coverage(_survey())[0] == "full"
    assert P.Persona.from_dict(p.to_dict()) == p


def test_from_survey_no_randomness_and_independent_of_user_id(monkeypatch):
    import random
    def boom(*a, **k):
        raise AssertionError("from_survey must not draw random numbers")
    for name in ("random", "gauss", "choices", "lognormvariate"):
        monkeypatch.setattr(random.Random, name, boom)
    a = P.from_survey(_survey(), user_id="u1")
    b = P.from_survey(_survey(), user_id="zzz")
    assert a.to_dict() == {**b.to_dict(), "persona_id": "opera-u1"}


def test_sample_unchanged_snapshot():
    import hashlib
    h = hashlib.sha256("".join(p.to_json() for p in P.sample(50, 7)).encode()).hexdigest()
    assert h == "9e94ec9f6cd2c5186e9142cfad0d9c32ee6c448c8619dd191da04593cc9d81d4"


def test_from_survey_labels():
    for label, band in [("Less than $25,000", "<25k"), ("$25,000-$49,999", "25-50k"), ("$75,000-$99,999", "75-100k"),
                        ("$100,000-$149,999", "100-150k"), ("$150,000 or more", "150k+")]:
        assert P.from_survey(_survey(**{"Demographic Information|Yearly household income or stipend": label}),
                             user_id="x").income_band == band
    for label, f in [("More than three times a week", "weekly_or_more"),
                     ("Once every couple of weeks", "few_times_month"),
                     ("Less than once a month", "less_often")]:
        assert P.from_survey(_survey(**{"Shopping Preference|Online shopping frequency": label}),
                             user_id="x").shopping_frequency == f
    for label, band in [("18-24 years old", "18-24"), ("35-44 years old", "35-44")]:
        assert P.from_survey(_survey(**{"Demographic Information|Age": label}), user_id="x").age_band == band


def test_from_survey_unknowns_are_none_and_partial():
    s = _survey(**{"Demographic Information|Yearly household income or stipend": "Prefer not to say",
                   "Shopping Preference|Online shopping frequency": ""})
    p = P.from_survey(s, user_id="u2")
    assert p.income_band is None and p.shopping_frequency is None and p.region is None
    assert p.price_sensitivity == 0.5 + 0.15 * 0.4  # unknown income: neutral base 0.5
    assert P.check(p) == []  # unknown is allowed for these fields
    cov, lacking = P.survey_coverage(s)
    assert cov == "partial" and set(lacking) == {"income_band", "shopping_frequency"}
    assert P.check(P.Persona.from_dict({**p.to_dict(), "region": "Mars"})) == ["bad_category"]
    assert all(None not in (q.age_band, q.income_band, q.region, q.shopping_frequency) for q in P.sample(50, 7))


def test_from_survey_state_in_city_sets_region():
    p = P.from_survey(_survey(**{"Demographic Information|City": "Austin, TX"}), user_id="u3")
    assert p.region == "South"


def test_from_survey_empty_survey_has_no_persona():
    assert P.survey_coverage(None)[0] == "none" and P.survey_coverage({})[0] == "none"
    for bad in (None, {}):
        with pytest.raises(ValueError):
            P.from_survey(bad, user_id="u4")
