"""Acceptance tests for micro-phase 2.2 (persona sampler).

Plan "Done when": the same seed gives the same people; the marginal distributions match the source tables
within tolerance; the checker rejects the planted incoherent cases. Deliverable: sources cited, schema fixed,
consistency checker resamples, seeded and reproducible.

Only gaps in tests/profile/test_profile_sampler.py are covered here (that file already checks same-seed
identity/prefix, different seeds, age/region/frequency marginals, income|age cross-tab, budget rate, planted
rule cases, round trip). Marginal tolerance: 4.5 standard errors + 0.002.
"""

import json
import math
import os
import subprocess
import sys
from collections import Counter
from dataclasses import fields, is_dataclass
from pathlib import Path

import pytest

from ecosim.profile import profile_sampler as P

PRIORS = Path(P.PRIORS_DIR)
ROOT = Path(__file__).resolve().parents[2]
N = 20_000
GOALS = [{"goal": "buy a phone case", "weight": 3}, {"goal": "buy a lamp", "weight": 1}]


def _tol(p, n):
    return 4.5 * math.sqrt(p * (1 - p) / n) + 0.002


def _prior(name):
    return json.loads((PRIORS / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def crowd():
    return P.sample(N, seed=2024, goals=GOALS)


# ---- sources cited --------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(p.name for p in PRIORS.glob("*.json")))
def test_every_priors_file_cites_a_source(name):
    """2.2 done-when / deliverable: sources cited (every priors file names table, year, url, method)."""
    src = _prior(name)["_source"]
    for key in ("name", "table", "year", "url", "method"):
        assert src.get(key), (name, key)
    assert str(src["url"]).startswith("https://")
    assert isinstance(src["year"], int) and 2000 <= src["year"] <= 2030


def test_expected_priors_files_present():
    """2.2 deliverable: priors/ holds age, income, region, frequency and Big Five tables."""
    assert {p.name for p in PRIORS.glob("*.json")} >= {
        "age_bands.json", "income_by_age.json", "regions.json", "shopping_frequency.json", "big_five.json"}


def test_module_docstring_cites_sources():
    """2.2 deliverable: sources cited in code (module docstring names Census ACS and Pew; flags assumptions)."""
    doc = P.__doc__
    assert "Census" in doc and "Pew" in doc and "ASSUMPTION" in doc


def test_unsourced_big_five_is_labelled_assumption():
    """2.2 deliverable: sources cited honestly; the Big Five table must say it is an assumption."""
    assert "ASSUMPTION" in _prior("big_five.json")["_source"]["name"]


# ---- prior tables are well formed -----------------------------------------------------------

def test_prior_shares_sum_to_one_and_use_schema_labels():
    """2.2 done-when (marginals vs source tables): tables are proper distributions over the schema's labels."""
    pr = P.prior_shares()
    assert set(pr["age"]) == set(P.AGE_BANDS)
    assert set(pr["region"]) == set(P.REGIONS)
    assert set(pr["frequency"]) == set(P.FREQUENCIES)
    for name in ("age", "region", "frequency"):
        assert math.isclose(sum(pr[name].values()), 1.0, abs_tol=1e-9), name
        assert all(v > 0 for v in pr[name].values())
    for group, shares in pr["income_by_group"].items():
        assert set(shares) == set(P.INCOME_BANDS), group
        assert math.isclose(sum(shares.values()), 1.0, abs_tol=1e-9), group
    assert set(P._AGE_TO_GROUP) == set(P.AGE_BANDS)
    assert set(P._AGE_TO_GROUP.values()) == set(pr["income_by_group"])


@pytest.mark.parametrize("name", ["age_bands.json", "regions.json"])
def test_shares_equal_normalised_counts(name):
    """2.2 done-when: the stored shares are the published counts normalised (census tables)."""
    d = _prior(name)
    total = sum(d["counts"].values())
    for k, c in d["counts"].items():
        assert math.isclose(d["shares"][k], c / total, rel_tol=1e-9), (name, k)


def test_income_shares_equal_normalised_counts():
    """2.2 done-when: income-by-age shares are the Census counts normalised, per householder age group."""
    for g, v in _prior("income_by_age.json")["by_householder_age"].items():
        total = sum(v["counts"].values())
        for k, c in v["counts"].items():
            assert math.isclose(v["shares"][k], c / total, rel_tol=1e-9), (g, k)


def test_frequency_shares_are_published_pct_without_never_renormalised():
    """2.2 done-when: frequency shares match the Pew published percentages with 'never' dropped (cited method)."""
    d = _prior("shopping_frequency.json")
    pub = d["published_pct"]
    kept = {k: v for k, v in pub.items() if k != "never"}
    for k, v in kept.items():
        assert math.isclose(d["shares"][k], v / sum(kept.values()), abs_tol=1e-9), k


def test_sample_sizes_cover_census_orderings():
    """2.2 done-when sanity: the prior tables carry plausible magnitudes (guards a swapped or truncated table)."""
    pr = P.prior_shares()
    assert pr["region"]["South"] == max(pr["region"].values())
    assert pr["age"]["18-24"] == min(pr["age"].values())


# ---- marginals at large n, including what the existing test skips ---------------------------

def test_marginals_match_tables_for_other_seed_and_goal_list(crowd):
    """2.2 done-when: marginals match the source tables (seed/goal-list independent), age/region/frequency/income."""
    pr = P.prior_shares()
    for label, key, table in (("age", "age_band", pr["age"]), ("region", "region", pr["region"]),
                              ("frequency", "shopping_frequency", pr["frequency"])):
        c = Counter(getattr(p, key) for p in crowd)
        assert set(c) <= set(table), label
        for k, share in table.items():
            assert abs(c[k] / N - share) <= _tol(share, N), (label, k)
    # overall income marginal = age-weighted mixture of the per-group tables
    mix = {b: sum(pr["age"][a] * pr["income_by_group"][P._AGE_TO_GROUP[a]][b] for a in P.AGE_BANDS)
           for b in P.INCOME_BANDS}
    c = Counter(p.income_band for p in crowd)
    for b, share in mix.items():
        assert abs(c[b] / N - share) <= _tol(share, N), b


def test_big_five_marginals_match_prior(crowd):
    """2.2 done-when: Big Five marginals match big_five.json (Normal(mean, sd) clipped to [0,1], 3 decimals)."""
    d = _prior("big_five.json")
    for t in P.TRAITS:
        xs = [p.big_five[t] for p in crowd]
        mean = sum(xs) / N
        assert abs(mean - d["mean"][t]) < 4.5 * d["sd"] / math.sqrt(N) + 0.002, t
        sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / N)
        # clipping at [0,1] trims the tails slightly (~0.3% mass at 3 sd): allow 5%
        assert abs(sd - d["sd"]) < 0.05 * d["sd"], t
        assert all(0.0 <= x <= 1.0 for x in xs)


def test_goal_weights_respected_without_price_hints(crowd):
    """2.2 deliverable: goal drawn by weight (3:1) when no price hints trigger affordability steering."""
    c = Counter(p.goal for p in crowd)
    assert set(c) == {"buy a phone case", "buy a lamp"}
    assert abs(c["buy a phone case"] / N - 0.75) <= _tol(0.75, N)


def test_default_goal_when_no_goals_given():
    """2.2 deliverable: schema 'goal' is always non-empty; with no store goals the default is used."""
    assert {p.goal for p in P.sample(25, 1)} == {P.DEFAULT_GOAL}


def test_budget_optional_positive_and_rounded(crowd):
    """2.2 deliverable: 'optional budget': when present it is a positive USD amount, a multiple of 5, at least 5."""
    bs = [p.budget for p in crowd if p.budget is not None]
    assert bs and len(bs) < N
    assert all(isinstance(b, float) and b >= 5 and b % 5 == 0 for b in bs)


# ---- every persona coherent / schema --------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 99, 123456])
def test_every_sampled_persona_passes_check_across_seeds(seed):
    """2.2 done-when: the checker rejects incoherent personas, so everything returned by sample() passes check()."""
    goals = [{"goal": "sofa", "price_hint": 1800}, {"goal": "pen", "price_hint": 3}, "browse"]
    ps = P.sample(1500, seed, goals=goals)
    assert len(ps) == 1500 and all(P.check(p) == [] for p in ps)


def test_persona_schema_fields_and_domains(crowd):
    """2.2 deliverable (frozen schema): age band, income band, region, frequency, price sensitivity, patience,
    Big Five, goal, optional budget; values lie in their declared domains."""
    assert is_dataclass(P.Persona)
    assert [f.name for f in fields(P.Persona)] == [
        "persona_id", "age_band", "income_band", "region", "shopping_frequency", "price_sensitivity",
        "patience", "big_five", "goal", "budget"]
    with pytest.raises(Exception):  # frozen
        crowd[0].patience = 0.1
    for p in crowd[:2000]:
        assert p.age_band in P.AGE_BANDS and p.income_band in P.INCOME_BANDS
        assert p.region in P.REGIONS and p.shopping_frequency in P.FREQUENCIES
        assert 0.0 <= p.price_sensitivity <= 1.0 and 0.0 <= p.patience <= 1.0
        assert set(p.big_five) == set(P.TRAITS)
        assert isinstance(p.goal, str) and p.goal.strip()
        assert p.budget is None or p.budget > 0


def test_persona_ids_unique_and_encode_seed_and_index():
    """2.2 contract: sample(n, seed) -> [Persona] with distinct ids per index."""
    ps = P.sample(300, 11)
    assert len({p.persona_id for p in ps}) == 300
    assert ps[0].persona_id == "s11-p00000" and ps[299].persona_id == "s11-p00299"


def test_sample_zero_is_empty():
    """2.2 contract: sample(0, seed) returns an empty list."""
    assert P.sample(0, 1) == []


def test_different_seeds_differ_substantially():
    """2.2 done-when (seeded): different seeds give different people, not merely different ids."""
    a, b = P.sample(200, 1), P.sample(200, 2)
    same = sum(x.to_dict() == {**y.to_dict(), "persona_id": x.persona_id} for x, y in zip(a, b))
    assert same <= 2
    assert sum(x.big_five == y.big_five for x, y in zip(a, b)) <= 2


def test_reproducible_across_processes_and_hash_seeds():
    """2.2 done-when: same seed gives same people in a fresh interpreter, whatever PYTHONHASHSEED is."""
    code = ("import hashlib;from ecosim.profile import profile_sampler as P;"
            "print(hashlib.sha256(''.join(p.to_json() for p in P.sample(40, 5, goals=['a','b'])).encode()).hexdigest())")
    outs = set()
    for hs in ("0", "1", "random"):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env["PYTHONHASHSEED"] = hs
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout.strip())
    assert len(outs) == 1


def test_same_seed_same_people_regardless_of_call_history():
    """2.2 done-when: reproducibility does not depend on earlier calls (no hidden state)."""
    first = P.sample(20, 8)
    P.sample(500, 9)
    P.from_survey({"Demographic Information": {"Age": "25-34 years old"}}, user_id=1)
    assert P.sample(20, 8) == first


# ---- checker resamples (not just flags) -----------------------------------------------------

def test_checker_rejection_triggers_resample_and_demographics_are_kept(monkeypatch):
    """2.2 deliverable: 'rejects incoherent combinations and resamples': a planted bad dependent block is
    discarded, the retry is used, and the demographic draw is not redrawn (marginals stay exact)."""
    real = P._dependent_block
    calls = []

    def planted(rng, income, goals):
        calls.append(income)
        blk = real(rng, income, goals)
        if len(calls) == 1:
            blk = {**blk, "patience": 1.7}  # bad_range
        return blk

    monkeypatch.setattr(P, "_dependent_block", planted)
    p = P.sample(1, 4)[0]
    assert len(calls) >= 2 and P.check(p) == [] and p.patience <= 1.0
    monkeypatch.undo()
    ref = P.sample(1, 4)[0]
    assert (p.age_band, p.region, p.shopping_frequency, p.income_band) == (
        ref.age_band, ref.region, ref.shopping_frequency, ref.income_band)


def test_checker_reports_every_violated_rule_and_rule_ids_unique():
    """2.2 done-when: the checker lists all planted violations at once; rule ids are unique."""
    ids = [r[0] for r in P.RULES]
    assert len(ids) == len(set(ids))
    bad = P.Persona(persona_id="x", age_band="35-44", income_band="<25k", region="West",
                    shopping_frequency="less_often", price_sensitivity=0.01, patience=0.95,
                    big_five={**dict.fromkeys(P.TRAITS, 0.5), "neuroticism": 0.99}, goal="g", budget=-3)
    assert {"poor_but_price_blind", "patient_but_extreme_anxiety", "budget_not_positive"} <= set(P.check(bad))


@pytest.mark.parametrize("kw", [
    dict(income_band="<25k", price_sensitivity=0.10),
    dict(income_band="150k+", price_sensitivity=0.90),
    dict(patience=0.85, neuro=0.90),
    dict(patience=0.10, consc=0.90),
    dict(income_band="<25k", budget=1250),
])
def test_checker_thresholds_are_strict_at_boundaries(kw):
    """2.2 done-when: the documented thresholds (0.10, 0.90, 0.85, 5% of ceiling) are exclusive bounds."""
    kw = dict(kw)
    b5 = dict.fromkeys(P.TRAITS, 0.5)
    if "neuro" in kw:
        b5["neuroticism"] = kw.pop("neuro")
    if "consc" in kw:
        b5["conscientiousness"] = kw.pop("consc")
    p = P.Persona(**{**dict(persona_id="x", age_band="25-34", income_band="50-75k", region="West",
                            shopping_frequency="few_times_month", price_sensitivity=0.5, patience=0.5,
                            big_five=b5, goal="g", budget=None), **kw})
    assert P.check(p) == []


def test_checker_rejects_malformed_big_five_and_nonnumeric():
    """2.2 done-when: incoherent shapes (missing trait, extra trait, out of range trait) are rejected."""
    base = dict(persona_id="x", age_band="25-34", income_band="50-75k", region="West",
                shopping_frequency="few_times_month", price_sensitivity=0.5, patience=0.5, goal="g")
    full = dict.fromkeys(P.TRAITS, 0.5)
    assert "bad_range" in P.check(P.Persona(**base, big_five={k: v for k, v in full.items() if k != "openness"}))
    assert "bad_range" in P.check(P.Persona(**base, big_five={**full, "extra": 0.5}))
    assert "bad_range" in P.check(P.Persona(**base, big_five={**full, "openness": -0.01}))
