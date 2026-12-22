"""Pre-registered statistics (micro-phases 3.3, 3.4, 5.6). Pure functions, standard library only.

Every procedure here is fixed in advance by ``docs/PREREGISTRATION.md``. Where that text is silent, the
convention chosen is documented in the function's docstring and listed in ``docs/stats.md``.

Conventions
-----------
* A *pair* is ``(a, b)`` with ``a, b`` in ``{0, 1}``: outcome on version A, outcome on version B, for one persona.
  ``n01`` = pairs with a=0, b=1 ("B only"), ``n10`` = a=1, b=0 ("A only"). The effect is B - A = (n01 - n10) / n.
* Randomised procedures take a ``seed`` and use a private ``random.Random(seed)``: same seed, same answer, no global
  state touched. Inputs are never mutated.
* Empty or degenerate input gives a defined value (documented per function), never a crash. Malformed input
  (non-binary pairs, bad ``alternative``) raises ``ValueError``.
"""

from __future__ import annotations

import math
import random
from itertools import product
from statistics import NormalDist
from typing import Callable, NamedTuple, Optional, Sequence

_N = NormalDist()
NAN = float("nan")


# --------------------------------------------------------------------------------------------------------------
# Paired binary outcomes (Test 2)
# --------------------------------------------------------------------------------------------------------------

def _check_alt(alternative: str) -> None:
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError(f"alternative must be 'two-sided', 'less' or 'greater', got {alternative!r}")


def pair_counts(pairs: Sequence[tuple[int, int]]) -> tuple[int, int, int, int]:
    """Return ``(n00, n01, n10, n11)``. Raises ValueError if a value is not 0/1."""
    n00 = n01 = n10 = n11 = 0
    for a, b in pairs:
        if a not in (0, 1) or b not in (0, 1):
            raise ValueError(f"pairs must be binary (0/1), got {(a, b)!r}")
        if a:
            if b:
                n11 += 1
            else:
                n10 += 1
        elif b:
            n01 += 1
        else:
            n00 += 1
    return n00, n01, n10, n11


def binomial_test(k: int, n: int, alternative: str = "two-sided") -> float:
    """Exact binomial test of ``k`` successes in ``n`` trials against p = 0.5.

    ``greater``: P(X >= k). ``less``: P(X <= k). ``two-sided``: min(1, 2 * min(P(X <= k), P(X >= k))).
    Because Bin(n, 0.5) is symmetric this equals the "sum of all outcomes no more likely than observed" p-value.
    ``n == 0`` gives p = 1.0 (no information).
    """
    _check_alt(alternative)
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return 1.0
    denom = 2 ** n
    lower = sum(math.comb(n, i) for i in range(0, k + 1)) / denom  # P(X <= k)
    upper = sum(math.comb(n, i) for i in range(k, n + 1)) / denom  # P(X >= k)
    if alternative == "less":
        return min(1.0, lower)
    if alternative == "greater":
        return min(1.0, upper)
    return min(1.0, 2.0 * min(lower, upper))


def mcnemar_exact(pairs: Sequence[tuple[int, int]], alternative: str = "two-sided") -> float:
    """Exact McNemar p-value: a binomial(0.5) test on the discordant pairs.

    Conditional on m = n01 + n10 discordant pairs, n01 ~ Bin(m, 0.5) under H0 (no difference).
    ``greater``: B's rate is higher than A's (p = P(X >= n01)). ``less``: B's rate is lower (P(X <= n01)).
    ``two-sided``: min(1, 2 * smaller tail). No discordant pairs (including empty input): p = 1.0.
    """
    _check_alt(alternative)
    _, n01, n10, _ = pair_counts(pairs)
    return binomial_test(n01, n01 + n10, alternative)


def null_symmetry_test(pairs: Sequence[tuple[int, int]]) -> float:
    """Pre-registration 4a: exact two-sided binomial p on the direction of the discordant pairs (A-only vs B-only).

    Numerically identical to two-sided ``mcnemar_exact``; kept separate because it is used as a *pass* check
    (pass iff p >= 0.05), the opposite use of a significance test. No discordant pairs: p = 1.0 (passes).
    """
    return mcnemar_exact(pairs, "two-sided")


def paired_rate_difference(pairs: Sequence[tuple[int, int]]) -> float:
    """B - A rate difference, (n01 - n10) / n. Empty input: ``nan``."""
    n00, n01, n10, n11 = pair_counts(pairs)
    n = n00 + n01 + n10 + n11
    return (n01 - n10) / n if n else NAN


def discordance(pairs: Sequence[tuple[int, int]]) -> float:
    """Direction-blind share of discordant pairs, (n01 + n10) / n. Empty input: 0.0."""
    n00, n01, n10, n11 = pair_counts(pairs)
    n = n00 + n01 + n10 + n11
    return (n01 + n10) / n if n else 0.0


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile, q in [0, 1], of an already sorted sequence."""
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def paired_bootstrap_ci(pairs: Sequence[tuple[int, int]], level: float = 0.95, n: int = 10000,
                        seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the B - A difference, resampling pairs with replacement.

    Empty input: ``(nan, nan)``. Percentile (not BCa) because pairs are independent units and the statistic is a mean
    of per-pair differences d_i = b_i - a_i.
    """
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    pair_counts(pairs)  # validates
    d = [b - a for a, b in pairs]
    m = len(d)
    if m == 0:
        return (NAN, NAN)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(d, k=m)) / m for _ in range(n))
    tail = (1 - level) / 2
    return (_percentile(boots, tail), _percentile(boots, 1 - tail))


class TostResult(NamedTuple):
    equivalent: bool
    p_lower: float   # H0: true difference <= -margin
    p_upper: float   # H0: true difference >= +margin
    estimate: float  # mean of d_i = b_i - a_i
    se: float


def tost_paired(pairs: Sequence[tuple[int, int]], margin: float = 0.05, alpha: float = 0.05) -> TostResult:
    """Two one-sided tests of equivalence of paired rates within +-margin.

    DETAIL TO BE CONFIRMED IN AN AMENDMENT (the pre-registration fixes margin and alpha, not the statistic):
    z-statistics on the mean of d_i = b_i - a_i with its paired standard error s_d / sqrt(n) (sample sd, n - 1) and a
    standard normal reference. ``p_lower = 1 - Phi((dbar + margin) / se)``, ``p_upper = Phi((dbar - margin) / se)``.
    Equivalent iff both < alpha.

    Degenerate cases: n < 2 -> p = 1, not equivalent. se == 0 (all d_i equal; includes "no discordant pairs"):
    each p is 0 if that one-sided hypothesis is rejected by the point estimate (dbar > -margin / dbar < margin), else 1.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    pair_counts(pairs)
    d = [b - a for a, b in pairs]
    m = len(d)
    if m < 2:
        return TostResult(False, 1.0, 1.0, (d[0] if m else NAN), NAN)
    dbar = sum(d) / m
    var = sum((x - dbar) ** 2 for x in d) / (m - 1)
    se = math.sqrt(var / m)
    if se == 0.0:
        p_lo = 0.0 if dbar > -margin else 1.0
        p_hi = 0.0 if dbar < margin else 1.0
    else:
        p_lo = 1.0 - _N.cdf((dbar + margin) / se)
        p_hi = _N.cdf((dbar - margin) / se)
    return TostResult(max(p_lo, p_hi) < alpha, p_lo, p_hi, dbar, se)


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down procedure. Returns reject flags in the input order.

    Sort ascending; reject the i-th smallest (0-based) while p_(i) <= alpha / (m - i); stop at the first failure and
    accept all remaining. Ties are processed in input order (the rule is monotone so ties get equal treatment unless
    they straddle the stopping point, in which case both fail together because they share the same p).
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    reject = [False] * m
    for rank, idx in enumerate(order):
        if pvalues[idx] <= alpha / (m - rank):
            reject[idx] = True
        else:
            break
    return reject


def classify_invariance(pairs: Sequence[tuple[int, int]], fail_alpha: float = 0.05, margin: float = 0.05,
                        tost_alpha: float = 0.05) -> str:
    """Pre-registration 4c classification of one meaning-preserving edit.

    ``fail_alpha`` is the *Holm-adjusted per-edit threshold* for the two-sided McNemar: fail iff
    ``p_two_sided <= fail_alpha``. For a family of edits use ``classify_invariance_family`` (it derives the Holm
    decision itself). Otherwise ``pass`` iff TOST declares equivalence, else ``inconclusive``.
    **fail takes precedence over pass** if both hold (a significant but sub-margin difference): the text defines
    fail as "a significant difference", and does not say which wins. Flagged as an amendment item.
    """
    if mcnemar_exact(pairs, "two-sided") <= fail_alpha:
        return "fail"
    if tost_paired(pairs, margin, tost_alpha).equivalent:
        return "pass"
    return "inconclusive"


def classify_invariance_family(edits: Sequence[Sequence[tuple[int, int]]], alpha: float = 0.05,
                               margin: float = 0.05, tost_alpha: float = 0.05) -> list[str]:
    """Classify a family of edits: fail = two-sided McNemar significant after Holm across the whole family."""
    pvals = [mcnemar_exact(p, "two-sided") for p in edits]
    flags = holm(pvals, alpha)
    out = []
    for pairs, sig in zip(edits, flags):
        if sig:
            out.append("fail")
        elif tost_paired(pairs, margin, tost_alpha).equivalent:
            out.append("pass")
        else:
            out.append("inconclusive")
    return out


def n_for_mcnemar_power(discordance_rate: float, mde: float = 0.10, alpha: float = 0.05, power: float = 0.80,
                        one_sided: bool = True) -> int:
    """Pairs needed for the (normal-approximation) McNemar test to reach ``power`` at a true B - A difference ``mde``.

    Connor (1987): with delta = discordance rate (p01 + p10) and D = mde (= p01 - p10),
        n = (z_a * sqrt(delta) + z_b * sqrt(delta - D^2))^2 / D^2,
    z_a = z_{1-alpha} (one-sided) or z_{1-alpha/2}, z_b = z_{power}. Uses only the direction-blind delta. If
    delta < mde (impossible for that D) delta is raised to mde. The exact test is slightly conservative, so exact
    power is a little below nominal (measured in docs/stats.md). Result is the unclamped ceiling; the caller applies
    the pre-registered min/max.
    """
    if mde <= 0:
        raise ValueError("mde must be positive")
    delta = max(discordance_rate, mde)
    z_a = _N.inv_cdf(1 - alpha if one_sided else 1 - alpha / 2)
    z_b = _N.inv_cdf(power)
    return math.ceil((z_a * math.sqrt(delta) + z_b * math.sqrt(max(delta - mde ** 2, 0.0))) ** 2 / mde ** 2)


def n_for_tost_power(discordance_rate: float, margin: float = 0.05, alpha: float = 0.05, power: float = 0.80) -> int:
    """Pairs needed for TOST (``tost_paired``) to reach ``power`` when the true difference is 0.

    With true difference 0, Var(d_i) = delta (the discordance rate), so SE = sqrt(delta / n). Both one-sided tests must
    reject; power 1 - beta needs margin >= (z_{1-alpha} + z_{1-beta/2}) * SE, i.e.
        n = delta * (z_{1-alpha} + z_{1-beta/2})^2 / margin^2,   beta = 1 - power.
    (Chow-Shao-Wang equivalence formula, normal approximation.) 20% discordance, margin 0.05: about 685 pairs.
    Unclamped ceiling; the caller applies the pre-registered min/max. Zero discordance gives 1.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    z = _N.inv_cdf(1 - alpha) + _N.inv_cdf(1 - (1 - power) / 2)
    return max(1, math.ceil(discordance_rate * z * z / margin ** 2))


class SequentialResult(NamedTuple):
    stopped: bool
    look: Optional[int]   # the look size (pairs) at which it stopped, or None
    n_used: int           # pairs used at the deciding (or last available) look
    p_value: float        # p at that look (nan if no look was reached)
    effect: float         # B - A at that look (nan if no look was reached)


def sequential_mcnemar(pairs: Sequence[tuple[int, int]], looks: Sequence[int] = (100, 200, 400),
                       alpha: float = 0.05, alternative: str = "two-sided") -> SequentialResult:
    """Screening rule (plan 3.4): at each look k use the first ``looks[k]`` pairs and stop if p < alpha / len(looks).

    Bonferroni spending across looks, so the overall false-positive rate is <= alpha for any correlation between
    looks (verified by simulation). Looks larger than the available data are skipped; if no look decides, the result
    is ``stopped=False`` at the last look that was available. For screening only: Test 2's confirmatory tests do not
    stop early.
    """
    _check_alt(alternative)
    pair_counts(pairs)
    per_look = alpha / len(looks)
    last = SequentialResult(False, None, 0, NAN, NAN)
    for look in sorted(looks):
        if look > len(pairs):
            break
        sub = pairs[:look]
        p = mcnemar_exact(sub, alternative)
        eff = paired_rate_difference(sub)
        if p < per_look:
            return SequentialResult(True, look, look, p, eff)
        last = SequentialResult(False, None, look, p, eff)
    return last


# --------------------------------------------------------------------------------------------------------------
# Clustered data (Test 1)
# --------------------------------------------------------------------------------------------------------------

OTHER = "other"


def merge_rare_labels(y_true: Sequence[str], labels: Sequence[str], min_support: int = 20
                      ) -> tuple[dict[str, str], list[str]]:
    """Pre-registered merge: labels with < ``min_support`` true steps become ``other``.

    Returns ``(mapping, merged_labels)``. ``mapping`` sends every label to its merged name (labels not in ``labels``
    also map to ``other``). ``merged_labels`` keeps the original order, followed by ``other`` only if something was
    merged (or ``other`` was already a label). If only one label is rare it is still renamed ``other``.
    """
    counts: dict[str, int] = {}
    for t in y_true:
        counts[t] = counts.get(t, 0) + 1
    mapping: dict[str, str] = {}
    merged: list[str] = []
    for lab in labels:
        if lab != OTHER and counts.get(lab, 0) < min_support:
            mapping[lab] = OTHER
        else:
            mapping[lab] = lab
            if lab not in merged:
                merged.append(lab)
    if OTHER in mapping.values() and OTHER not in merged:
        merged.append(OTHER)
    return mapping, merged


class MacroRecall(NamedTuple):
    value: float                  # mean of per-label recall over merged labels with support (nan if none)
    labels: list[str]             # merged label list (reported)
    recall: dict[str, float]      # per merged label (nan where no true steps)
    support: dict[str, int]       # true steps per merged label


def macro_recall(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str], min_support: int = 20,
                 mapping: Optional[dict[str, str]] = None) -> MacroRecall:
    """Macro-averaged recall with the pre-registered rare-type merge.

    Each merged label's recall = correct / true steps of that label, pooled over all steps passed in (the caller
    passes uniform U rare steps). A prediction counts as correct iff its merged label equals the merged true label,
    so predicting any rare type for a rare true step is correct. Labels with zero true steps are excluded from the
    mean. Invalid or unknown predictions (not in ``labels``, including None) map to ``other`` in the merge only if
    they are keys of the mapping; otherwise they are *wrong* (a pre-registration rule: invalid output is wrong).
    Pass ``mapping`` (from ``merge_rare_labels`` on the full sample) to hold the merge fixed, e.g. inside a bootstrap.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be the same length")
    if mapping is None:
        mapping, merged = merge_rare_labels(y_true, labels, min_support)
    else:
        merged = list(dict.fromkeys(mapping.values()))
    support = {m: 0 for m in merged}
    hit = {m: 0 for m in merged}
    for t, p in zip(y_true, y_pred):
        mt = mapping.get(t)
        if mt is None:
            mt = OTHER
            if mt not in support:
                support[mt] = 0
                hit[mt] = 0
                merged.append(mt)
        support[mt] += 1
        if mapping.get(p) == mt:
            hit[mt] += 1
    recall = {m: (hit[m] / support[m] if support[m] else NAN) for m in merged}
    seen = [recall[m] for m in merged if support[m]]
    value = sum(seen) / len(seen) if seen else NAN
    return MacroRecall(value, list(merged), recall, support)


class PRF(NamedTuple):
    precision: float
    recall: float
    f1: float


def precision_recall_f1(y_true: Sequence[str], y_pred: Sequence[str], positive: str) -> PRF:
    """One-vs-rest precision, recall, F1 for ``positive``. Undefined ratios (0/0) are 0.0 (sklearn ``zero_division=0``).

    The pre-registration computes precision on the uniform sample only and recall on uniform U rare: call this twice
    with the appropriate step sets and combine precision from one call with recall from the other.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be the same length")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p == positive)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != positive and p == positive)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p != positive)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return PRF(prec, rec, f1)


def macro_recall_statistic(labels: Sequence[str], min_support: int = 20, mapping: Optional[dict[str, str]] = None
                           ) -> Callable[[Sequence[tuple[Sequence[str], Sequence[str]]]], float]:
    """Build a bootstrap statistic over users, each user being ``(y_true_list, y_pred_list)``.

    Pools all users' steps and returns macro recall. ``mapping`` should be fixed from the full sample so the
    statistic's definition does not change from resample to resample.
    """
    def stat(users: Sequence[tuple[Sequence[str], Sequence[str]]]) -> float:
        yt = [t for u in users for t in u[0]]
        yp = [p for u in users for p in u[1]]
        return macro_recall(yt, yp, labels, min_support, mapping).value
    return stat


class Interval(NamedTuple):
    lower: float
    upper: float
    estimate: float
    z0: float   # bias correction
    a: float    # acceleration


def _bca_alpha(z0: float, a: float, z_alpha: float) -> float:
    w = z0 + z_alpha
    den = 1.0 - a * w
    if den <= 0:
        return 1.0 if w > 0 else 0.0
    return _N.cdf(z0 + w / den)


def cluster_bootstrap_bca(per_user_data: Sequence, statistic: Callable[[Sequence], float], level: float = 0.95,
                          n: int = 10000, seed: int = 0, alternative: str = "two-sided") -> Interval:
    """BCa bootstrap interval resampling **users** (clusters) with replacement.

    ``statistic`` takes a list of user items and returns a float. ``alternative``: ``two-sided`` gives
    (alpha/2, 1 - alpha/2) endpoints; ``greater`` gives a one-sided *lower* bound at ``level`` (upper = +inf);
    ``less`` gives a one-sided *upper* bound (lower = -inf). alpha = 1 - level.
    * z0 = Phi^-1( (#boot < theta_hat + 0.5 * #boot == theta_hat) / B ), mid-rank for ties (statistics here are
      discrete); clamped to [1/(2B), 1 - 1/(2B)].
    * acceleration a = sum(m - t_i)^3 / (6 * (sum(m - t_i)^2)^1.5) from a leave-one-user-out jackknife (0 if the
      jackknife has no spread).
    * Endpoints: linear-interpolated quantiles of the sorted bootstrap at Phi(z0 + (z0 + z_q) / (1 - a (z0 + z_q))).
    Non-finite resample statistics (e.g. a resample with no support) are dropped.
    Degenerate input: empty -> all ``nan``. One user (cannot resample) -> point interval at the estimate.
    """
    _check_alt(alternative)
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    k = len(per_user_data)
    if k == 0:
        return Interval(NAN, NAN, NAN, NAN, NAN)
    data = list(per_user_data)
    theta = statistic(data)
    if k == 1:
        return Interval(theta, theta, theta, 0.0, 0.0)
    rng = random.Random(seed)
    boots = []
    for _ in range(n):
        v = statistic([data[rng.randrange(k)] for _ in range(k)])
        if math.isfinite(v):
            boots.append(v)
    if not boots:
        return Interval(NAN, NAN, theta, NAN, NAN)
    boots.sort()
    B = len(boots)
    below = sum(1 for v in boots if v < theta)
    equal = sum(1 for v in boots if v == theta)
    prop = (below + 0.5 * equal) / B
    prop = min(max(prop, 1 / (2 * B)), 1 - 1 / (2 * B))
    z0 = _N.inv_cdf(prop)
    jack = [statistic(data[:i] + data[i + 1:]) for i in range(k)]
    jack = [v for v in jack if math.isfinite(v)]
    a = 0.0
    if len(jack) > 1:
        mj = sum(jack) / len(jack)
        num = sum((mj - v) ** 3 for v in jack)
        den = 6.0 * sum((mj - v) ** 2 for v in jack) ** 1.5
        a = num / den if den > 0 else 0.0
    alpha = 1 - level
    if alternative == "two-sided":
        qs = (alpha / 2, 1 - alpha / 2)
    elif alternative == "greater":
        qs = (alpha, None)
    else:
        qs = (None, 1 - alpha)
    lo = hi = None
    ends = []
    for q in qs:
        ends.append(None if q is None else _percentile(boots, _bca_alpha(z0, a, _N.inv_cdf(q))))
    lo = -math.inf if ends[0] is None else ends[0]
    hi = math.inf if ends[1] is None else ends[1]
    return Interval(lo, hi, theta, z0, a)


def signflip_permutation_test(per_user_diffs: Sequence[float], n: int = 10000, seed: int = 0,
                              alternative: str = "two-sided") -> float:
    """Sign-flip permutation test on per-user differences (H0: symmetric about 0), statistic = mean difference.

    Enumerates all 2^m sign patterns exactly when 2^m <= n (exact p); otherwise draws ``n`` random sign patterns and
    uses the Phipson-Smyth p = (1 + #{stat >= obs}) / (1 + n), which is never 0. ``greater``: mean >= observed;
    ``less``: mean <= observed; ``two-sided``: |mean| >= |observed|. A 1e-12 tolerance guards float ties.
    Empty input: p = 1.0.
    """
    _check_alt(alternative)
    d = [float(x) for x in per_user_diffs]
    m = len(d)
    if m == 0:
        return 1.0
    obs = sum(d) / m
    eps = 1e-12

    def hit(s: float) -> bool:
        if alternative == "greater":
            return s >= obs - eps
        if alternative == "less":
            return s <= obs + eps
        return abs(s) >= abs(obs) - eps

    if 2 ** m <= n:
        cnt = sum(1 for signs in product((1, -1), repeat=m) if hit(sum(s * x for s, x in zip(signs, d)) / m))
        return cnt / 2 ** m
    rng = random.Random(seed)
    cnt = 0
    for _ in range(n):
        s = sum(x if rng.random() < 0.5 else -x for x in d) / m
        if hit(s):
            cnt += 1
    return (1 + cnt) / (1 + n)


def paired_swap_permutation_test(per_user_pairs: Sequence[tuple], diff_statistic: Callable[[Sequence, Sequence], float],
                                 n: int = 10000, seed: int = 0, alternative: str = "two-sided") -> float:
    """User-level sign-flip test for a **pooled** (non-additive) metric such as macro recall.

    Each item is ``(user_data_predictor_1, user_data_predictor_2)``. ``diff_statistic(list_1, list_2)`` returns
    metric(1) - metric(2) over the given users. Under H0 (predictors exchangeable) each user's two predictions may be
    swapped, which flips the sign of that user's contribution; a random swap pattern is drawn per permutation.
    Exact enumeration if 2^m <= n, else Phipson-Smyth Monte Carlo. Empty input: p = 1.0. BEYOND THE TEXT: the
    pre-registration says "per-user differences", which is only well defined for per-user-additive metrics.
    """
    _check_alt(alternative)
    items = list(per_user_pairs)
    m = len(items)
    if m == 0:
        return 1.0
    obs = diff_statistic([x[0] for x in items], [x[1] for x in items])
    eps = 1e-12

    def hit(s: float) -> bool:
        if alternative == "greater":
            return s >= obs - eps
        if alternative == "less":
            return s <= obs + eps
        return abs(s) >= abs(obs) - eps

    def stat_for(swaps: Sequence[bool]) -> float:
        first = [it[1] if sw else it[0] for it, sw in zip(items, swaps)]
        second = [it[0] if sw else it[1] for it, sw in zip(items, swaps)]
        return diff_statistic(first, second)

    if 2 ** m <= n:
        cnt = sum(1 for sw in product((False, True), repeat=m) if hit(stat_for(sw)))
        return cnt / 2 ** m
    rng = random.Random(seed)
    cnt = 0
    for _ in range(n):
        if hit(stat_for([rng.random() < 0.5 for _ in range(m)])):
            cnt += 1
    return (1 + cnt) / (1 + n)


class Noninferiority(NamedTuple):
    noninferior: bool
    lower_bound: float   # one-sided BCa lower bound of (model - best)
    estimate: float      # model - best
    margin: float


def noninferior(per_user_data_model: Sequence, per_user_data_best: Sequence,
                statistic: Callable[[Sequence], float], margin: float = 0.03, level: float = 0.95,
                n: int = 10000, seed: int = 0) -> Noninferiority:
    """Pre-registration section 3 rule 3: non-inferior iff the one-sided ``level`` BCa lower bound of
    (model - best) is > -margin.

    The two predictors are scored on the same users (the lists are index-aligned); each bootstrap resample draws users
    once and applies ``statistic`` to both predictors' data for those users, so the pairing is kept.
    ``statistic`` maps a list of user items to a float (e.g. ``macro_recall_statistic(...)``). Empty input or a
    single user: lower bound is ``nan``/the point estimate respectively and the result is not non-inferior unless the
    point estimate itself exceeds -margin for one user (degenerate interval); with empty input it is False.
    """
    if len(per_user_data_model) != len(per_user_data_best):
        raise ValueError("model and best must cover the same users (equal length)")
    joint = list(zip(per_user_data_model, per_user_data_best))

    def diff(users: Sequence) -> float:
        return statistic([u[0] for u in users]) - statistic([u[1] for u in users])

    iv = cluster_bootstrap_bca(joint, diff, level=level, n=n, seed=seed, alternative="greater")
    ok = math.isfinite(iv.lower) and iv.lower > -margin
    return Noninferiority(ok, iv.lower, iv.estimate, margin)
