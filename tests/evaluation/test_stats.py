"""Tests for ecosim.evaluation.stats: exact values, simulation checks (fixed seeds), determinism, edge cases.

Simulation tolerances: a Monte Carlo rate estimated from N replications has standard error sqrt(p(1-p)/N); each
bound below is the nominal value plus about 3 standard errors, so a correct implementation fails with probability
well under 1%. All seeds are fixed, so the outcome is deterministic anyway; the measured values are printed (-s).
"""

import copy
import math
import random

import pytest

from ecosim.evaluation import stats as S


def make_pairs(n, p01, p10, rng):
    out = []
    for _ in range(n):
        u = rng.random()
        out.append((0, 1) if u < p01 else (1, 0) if u < p01 + p10 else (0, 0) if rng.random() < 0.5 else (1, 1))
    return out


def pairs_from_counts(n01, n10, n00=0, n11=0):
    return [(0, 1)] * n01 + [(1, 0)] * n10 + [(0, 0)] * n00 + [(1, 1)] * n11


# ---------------------------------------------------------------- exact values

def test_binomial_exact_values():
    # n=10, k=9: P(X>=9) = 11/1024
    assert S.binomial_test(9, 10, "greater") == pytest.approx(11 / 1024)
    assert S.binomial_test(9, 10, "less") == pytest.approx(1023 / 1024)
    assert S.binomial_test(9, 10) == pytest.approx(22 / 1024)
    # k = n/2: two-sided is capped at 1
    assert S.binomial_test(5, 10) == 1.0
    # tiny n
    assert S.binomial_test(1, 1) == 1.0
    assert S.binomial_test(1, 1, "greater") == 0.5
    assert S.binomial_test(0, 1, "greater") == 1.0
    assert S.binomial_test(0, 0) == 1.0


def test_mcnemar_exact_values():
    pairs = pairs_from_counts(n01=8, n10=2, n00=30, n11=10)
    # m=10, n01=8: upper tail = (45+10+1)/1024
    assert S.mcnemar_exact(pairs, "greater") == pytest.approx(56 / 1024)
    assert S.mcnemar_exact(pairs, "two-sided") == pytest.approx(112 / 1024)
    assert S.mcnemar_exact(pairs, "less") == pytest.approx(1013 / 1024)
    # one cell empty: b=0 (no B-only) and c=0 (no A-only)
    assert S.mcnemar_exact(pairs_from_counts(0, 5), "two-sided") == pytest.approx(2 / 32)
    assert S.mcnemar_exact(pairs_from_counts(5, 0), "greater") == pytest.approx(1 / 32)
    assert S.mcnemar_exact(pairs_from_counts(5, 0), "less") == 1.0
    # all concordant, and empty
    assert S.mcnemar_exact(pairs_from_counts(0, 0, 10, 10)) == 1.0
    assert S.mcnemar_exact([]) == 1.0
    # single discordant pair
    assert S.mcnemar_exact([(0, 1)]) == 1.0
    assert S.null_symmetry_test(pairs) == S.mcnemar_exact(pairs)


def test_difference_and_discordance():
    pairs = pairs_from_counts(8, 2, 30, 10)
    assert S.paired_rate_difference(pairs) == pytest.approx(6 / 50)
    assert S.discordance(pairs) == pytest.approx(10 / 50)
    assert S.discordance([]) == 0.0
    assert math.isnan(S.paired_rate_difference([]))


def test_invalid_input_raises():
    with pytest.raises(ValueError):
        S.mcnemar_exact([(0, 2)])
    with pytest.raises(ValueError):
        S.mcnemar_exact([(0, 1)], "bogus")


def test_holm_worked_example():
    # Classic example: p = .01, .04, .03, .005 at alpha .05 (m=4).
    # sorted: .005 <= .0125 reject; .01 <= .0167 reject; .03 <= .025? no -> stop.
    assert S.holm([0.01, 0.04, 0.03, 0.005]) == [True, False, False, True]
    assert S.holm([0.2, 0.3]) == [False, False]
    assert S.holm([0.001, 0.02, 0.04]) == [True, True, True]  # .001<=.0167, .02<=.025, .04<=.05
    assert S.holm([]) == []
    assert S.holm([0.05]) == [True]


def test_sequential_rule_hand_case():
    # 100 pairs with 20 B-only and 0 A-only: p ~ 1.9e-6, far below 0.05/3 -> stops at first look
    pairs = pairs_from_counts(20, 0, 80)
    r = S.sequential_mcnemar(pairs)
    assert r.stopped and r.look == 100
    # data shorter than the first look: no look available
    r = S.sequential_mcnemar(pairs[:50])
    assert not r.stopped and r.look is None
    # null data: no stop
    assert not S.sequential_mcnemar(pairs_from_counts(5, 5, 90)).stopped


def test_tost_hand_case_and_degenerate():
    pairs = pairs_from_counts(10, 10, 480)  # dbar = 0, var = 20/499
    r = S.tost_paired(pairs, 0.05, 0.05)
    se = math.sqrt((20 / 499) / 500)
    assert r.se == pytest.approx(se)
    assert r.p_lower == pytest.approx(1 - S.NormalDist().cdf(0.05 / se))
    assert r.p_upper == pytest.approx(r.p_lower)
    assert r.equivalent
    # no discordant pairs: zero variance, difference exactly 0 -> equivalent by the documented convention
    assert S.tost_paired(pairs_from_counts(0, 0, 100)).equivalent
    # all pairs differ by the same amount (d = +1 for everyone): not equivalent
    assert not S.tost_paired(pairs_from_counts(100, 0)).equivalent
    # n < 2
    assert not S.tost_paired([]).equivalent
    assert not S.tost_paired([(0, 0)]).equivalent


def test_classify_invariance():
    assert S.classify_invariance(pairs_from_counts(10, 10, 480)) == "pass"
    assert S.classify_invariance(pairs_from_counts(40, 5, 55)) == "fail"
    assert S.classify_invariance(pairs_from_counts(10, 10, 80)) == "inconclusive"
    # the Holm-adjusted threshold changes the answer: p=0.03 fails at 0.05 but not at 0.05/3
    p = pairs_from_counts(17, 6, 477)
    pv = S.mcnemar_exact(p)
    assert 0.0167 < pv < 0.05
    assert S.classify_invariance(p, fail_alpha=0.05) == "fail"
    assert S.classify_invariance(p, fail_alpha=0.05 / 3) != "fail"
    fam = S.classify_invariance_family([pairs_from_counts(10, 10, 480), pairs_from_counts(40, 5, 55),
                                        pairs_from_counts(10, 10, 80)])
    assert fam == ["pass", "fail", "inconclusive"]


def test_sample_size_formulas():
    # 20% discordance, margin .05: the pre-registration quotes "about 690" (we get 685)
    assert 680 <= S.n_for_tost_power(0.20) <= 700
    assert S.n_for_tost_power(0.0) == 1
    # Connor: delta=.2, D=.1, one-sided alpha .05, power .8 -> (1.645*.4472 + .8416*.3742)^2/.01 = 
    z_a, z_b = 1.644854, 0.841621
    expect = (z_a * math.sqrt(0.2) + z_b * math.sqrt(0.2 - 0.01)) ** 2 / 0.01
    assert S.n_for_mcnemar_power(0.2) == math.ceil(expect)
    assert S.n_for_mcnemar_power(0.2, one_sided=False) > S.n_for_mcnemar_power(0.2)
    assert S.n_for_mcnemar_power(0.2, alpha=0.05 / 3) > S.n_for_mcnemar_power(0.2)
    # monotone in discordance
    assert S.n_for_mcnemar_power(0.4) > S.n_for_mcnemar_power(0.2)


# ---------------------------------------------------------------- macro recall

def test_macro_recall_hand_table_with_merge():
    labels = ["a", "b", "c", "d"]
    # true: a x 30 (24 right, 6 predicted b), b x 25 (20 right, 5 -> a), c x 3 (rare), d x 2 (rare)
    yt = ["a"] * 30 + ["b"] * 25 + ["c"] * 3 + ["d"] * 2
    yp = (["a"] * 24 + ["b"] * 6) + (["b"] * 20 + ["a"] * 5) + (["c", "d", "a"]) + (["c", "b"])
    r = S.macro_recall(yt, yp, labels, min_support=20)
    assert r.labels == ["a", "b", "other"]
    assert r.support == {"a": 30, "b": 25, "other": 5}
    # other: true c,c,c,d,d predicted c,d,a,c,b -> c->c ok, c->d ok (both merge to other), c->a no, d->c ok, d->b no = 3/5
    assert r.recall["a"] == pytest.approx(24 / 30)
    assert r.recall["b"] == pytest.approx(20 / 25)
    assert r.recall["other"] == pytest.approx(3 / 5)
    assert r.value == pytest.approx((0.8 + 0.8 + 0.6) / 3)
    # min_support lowered: no merge
    r2 = S.macro_recall(yt, yp, labels, min_support=2)
    assert r2.labels == ["a", "b", "c", "d"]


def test_macro_recall_invalid_output_is_wrong_and_edge_cases():
    labels = ["a", "b"]
    r = S.macro_recall(["a", "a", "b", "b"], ["a", None, "b", "garbage"], labels, min_support=1)
    assert r.value == pytest.approx(0.5)
    assert math.isnan(S.macro_recall([], [], labels).value)
    with pytest.raises(ValueError):
        S.macro_recall(["a"], [], labels)
    # label with zero support is excluded from the mean, not counted as 0
    r = S.macro_recall(["a", "a"], ["a", "a"], ["a", "b"], min_support=1)
    assert r.value == 1.0


def test_precision_recall_f1():
    yt = ["x", "x", "x", "y", "y", "y", "y"]
    yp = ["x", "x", "y", "x", "y", "y", "y"]
    p, r, f = S.precision_recall_f1(yt, yp, "x")
    assert (p, r) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert f == pytest.approx(2 / 3)
    assert S.precision_recall_f1(["y"], ["y"], "x") == (0.0, 0.0, 0.0)
    assert S.precision_recall_f1([], [], "x") == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- permutation / bootstrap basics

def test_signflip_exact_and_edges():
    # m=3 all positive: only +++ reaches the observed mean: one-sided exact p = 1/8, two-sided 2/8
    assert S.signflip_permutation_test([1, 2, 3], alternative="greater") == pytest.approx(1 / 8)
    assert S.signflip_permutation_test([1, 2, 3], alternative="less") == 1.0
    assert S.signflip_permutation_test([1, 2, 3]) == pytest.approx(2 / 8)
    assert S.signflip_permutation_test([]) == 1.0
    assert S.signflip_permutation_test([0, 0, 0]) == 1.0
    # single user
    assert S.signflip_permutation_test([0.3]) == 1.0
    # Monte Carlo branch: strong effect gives a small p, weak/none gives a large one
    assert S.signflip_permutation_test([1.0] * 40 + [-0.1] * 4, n=2000, seed=1, alternative="greater") < 0.01


def test_swap_permutation_matches_signflip_for_additive_metric():
    diffs = [0.1, 0.4, -0.2, 0.3, 0.25]
    items = [(0.5 + d, 0.5) for d in diffs]
    stat = lambda a, b: sum(a) / len(a) - sum(b) / len(b)
    assert S.paired_swap_permutation_test(items, stat) == pytest.approx(S.signflip_permutation_test(diffs))
    assert S.paired_swap_permutation_test([], stat) == 1.0


def test_paired_bootstrap_ci_basic():
    pairs = pairs_from_counts(30, 10, 60)
    lo, hi = S.paired_bootstrap_ci(pairs, 0.95, 4000, seed=3)
    assert lo < 0.20 < hi
    assert 0.05 < lo and hi < 0.35
    assert all(math.isnan(x) for x in S.paired_bootstrap_ci([]))
    assert S.paired_bootstrap_ci(pairs_from_counts(0, 0, 10), n=200) == (0.0, 0.0)


def test_bca_edges():
    mean = lambda users: sum(users) / len(users)
    assert all(math.isnan(x) for x in S.cluster_bootstrap_bca([], mean))
    one = S.cluster_bootstrap_bca([0.7], mean)
    assert (one.lower, one.upper) == (0.7, 0.7)
    iv = S.cluster_bootstrap_bca([1.0, 1.0, 1.0, 1.0], mean, n=200)
    assert (iv.lower, iv.upper) == (1.0, 1.0)  # no spread
    lo = S.cluster_bootstrap_bca([0.1, 0.5, 0.9, 0.3, 0.7], mean, n=500, alternative="greater")
    assert math.isinf(lo.upper) and lo.upper > 0 and math.isfinite(lo.lower)


def test_noninferior_basic():
    labels = ["a", "b"]
    stat = S.macro_recall_statistic(labels, min_support=1)
    rng = random.Random(5)

    def user(acc):
        yt = [rng.choice(labels) for _ in range(30)]
        yp = [t if rng.random() < acc else ("b" if t == "a" else "a") for t in yt]
        return (yt, yp)

    users = [(user(0.8), user(0.8)) for _ in range(30)]
    # identical predictor: difference exactly 0 -> lower bound 0 > -0.03
    same = [u[0] for u in users]
    assert S.noninferior(same, same, stat, n=500, seed=1).noninferior
    # much worse model: clearly not non-inferior
    worse = [user(0.5) for _ in range(30)]
    r = S.noninferior(worse, same, stat, n=500, seed=1)
    assert not r.noninferior and r.estimate < -0.1
    assert not S.noninferior([], [], stat, n=10).noninferior
    with pytest.raises(ValueError):
        S.noninferior([1], [1, 2], stat)


# ---------------------------------------------------------------- determinism and purity

def test_determinism_and_no_mutation():
    rng = random.Random(0)
    pairs = make_pairs(200, 0.1, 0.05, rng)
    frozen = copy.deepcopy(pairs)
    assert S.paired_bootstrap_ci(pairs, n=500, seed=9) == S.paired_bootstrap_ci(pairs, n=500, seed=9)
    assert S.paired_bootstrap_ci(pairs, n=500, seed=9) != S.paired_bootstrap_ci(pairs, n=500, seed=10)
    S.mcnemar_exact(pairs); S.tost_paired(pairs); S.sequential_mcnemar(pairs); S.classify_invariance(pairs)
    assert pairs == frozen

    users = [[rng.random() for _ in range(5)] for _ in range(20)]
    uf = copy.deepcopy(users)
    stat = lambda us: sum(sum(u) for u in us) / sum(len(u) for u in us)
    a = S.cluster_bootstrap_bca(users, stat, n=300, seed=4)
    assert a == S.cluster_bootstrap_bca(users, stat, n=300, seed=4)
    assert users == uf
    d = [rng.gauss(0.1, 1) for _ in range(40)]
    df = list(d)
    p1 = S.signflip_permutation_test(d, n=500, seed=2)
    assert p1 == S.signflip_permutation_test(d, n=500, seed=2) and d == df


# ---------------------------------------------------------------- simulation checks

def test_sim_mcnemar_false_positive_rate():
    # True null with 20% discordance, n=100, two-sided and one-sided, alpha .05.
    # Exact test is conservative: bound is alpha + 3 SE (SE = sqrt(.05*.95/4000) = .0034 -> .06).
    rng = random.Random(101)
    N = 4000
    two = one = 0
    for _ in range(N):
        pr = make_pairs(100, 0.10, 0.10, rng)
        two += S.mcnemar_exact(pr, "two-sided") < 0.05
        one += S.mcnemar_exact(pr, "greater") < 0.05
    print(f"\nMcNemar FPR two-sided={two/N:.4f} one-sided={one/N:.4f}")
    assert two / N <= 0.06
    assert one / N <= 0.06


def test_sim_sequential_overall_false_positive_rate():
    rng = random.Random(202)
    N = 4000
    stops = 0
    for _ in range(N):
        stops += S.sequential_mcnemar(make_pairs(400, 0.10, 0.10, rng)).stopped
    print(f"\nSequential overall FPR={stops/N:.4f}")
    assert stops / N <= 0.06


def test_sim_tost_false_equivalence_at_margin():
    # True difference = +margin exactly (p01=.125, p10=.075, 20% discordance), n=300: "equivalent" is a false claim.
    rng = random.Random(303)
    N = 4000
    eq = sum(S.tost_paired(make_pairs(300, 0.125, 0.075, rng)).equivalent for _ in range(N))
    print(f"\nTOST false-equivalent rate at margin={eq/N:.4f}")
    assert eq / N <= 0.065  # alpha .05 + 3 SE (.0034) + a hair for the estimated-variance normal approximation


def test_sim_tost_power_at_formula_n():
    rng = random.Random(404)
    delta = 0.20
    n = S.n_for_tost_power(delta)
    N = 2000
    eq = sum(S.tost_paired(make_pairs(n, delta / 2, delta / 2, rng)).equivalent for _ in range(N))
    print(f"\nTOST power at n={n}: {eq/N:.4f}")
    assert 0.76 <= eq / N <= 0.84  # nominal .80, SE .009; +-4 SE-ish incl. normal-approx error


def test_sim_mcnemar_power_at_formula_n():
    rng = random.Random(505)
    delta, mde = 0.20, 0.10
    for alpha, name in ((0.05, "alpha .05"), (0.05 / 3, "alpha .05/3")):
        n = S.n_for_mcnemar_power(delta, mde, alpha)
        N = 2000
        hits = sum(S.mcnemar_exact(make_pairs(n, (delta + mde) / 2, (delta - mde) / 2, rng), "greater") < alpha
                   for _ in range(N))
        print(f"\nMcNemar power ({name}) at n={n}: {hits/N:.4f}")
        # normal-approx n with an exact (conservative) test: expect a little under .80
        assert 0.70 <= hits / N <= 0.86


def test_sim_bca_coverage_44_unequal_clusters():
    """Target: mean per-user rate (users drawn from a super-population), pooled over steps, 44 users of unequal size.

    Sizes ~ 3 + lognormal (heavy right skew, like OPeRA's uneven users); per-user rate ~ Beta(2,3) (mean .4) independent
    of size, so the pooled-ratio estimand is .4. Reports coverage; asserts only a broad sensible range because
    BCa with 44 clusters and skewed sizes is expected to under-cover somewhat.
    """
    rng = random.Random(606)
    N, B, K = 300, 400, 44
    cover = 0
    widths = []
    stat = lambda us: sum(u[0] for u in us) / sum(u[1] for u in us)
    for r in range(N):
        users = []
        for _ in range(K):
            size = 3 + int(rng.lognormvariate(2.5, 0.9))
            p = rng.betavariate(2, 3)
            users.append((sum(rng.random() < p for _ in range(size)), size))
        iv = S.cluster_bootstrap_bca(users, stat, level=0.95, n=B, seed=r)
        cover += iv.lower <= 0.4 <= iv.upper
        widths.append(iv.upper - iv.lower)
    print(f"\nBCa coverage (44 unequal clusters, {N} reps, {B} boots): {cover/N:.3f}; mean width {sum(widths)/N:.3f}")
    assert 0.88 <= cover / N <= 0.99


def test_sim_signflip_false_positive_rate():
    rng = random.Random(707)
    N = 1000
    hits = sum(S.signflip_permutation_test([rng.gauss(0, 1) for _ in range(44)], n=500, seed=i) <= 0.05
               for i in range(N))
    print(f"\nSign-flip FPR (44 users, 500 perms)={hits/N:.4f}")
    assert hits / N <= 0.07
