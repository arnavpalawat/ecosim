# Pre-registered statistics (`ecosim/evaluation/stats.py`)

Pure functions, standard library only, deterministic given a seed. Implements the procedures fixed in
`docs/PREREGISTRATION.md` §3 and §4 for micro-phases 3.3, 3.4 and 5.6. Tests: `tests/evaluation/test_stats.py`
(25 tests, about 4 s). Simulation numbers below are printed by `pytest -s`; seeds are fixed in the tests.

Notation: a pair is `(a, b)`, outcomes on versions A and B. `n01` = B-only, `n10` = A-only, `n` = all pairs,
effect = B - A = (n01 - n10) / n. Empty or degenerate input returns a defined value (stated per function). Malformed
input (non-binary pairs, unknown `alternative`) raises `ValueError`.

## Choices that go BEYOND the pre-registration text (for the lead to record as an amendment before any run)

1. **TOST statistic** (the text fixes margin 5 points and alpha 0.05 only): z-test on the mean of d_i = b_i - a_i with
   the paired SE s_d / sqrt(n) and a normal reference. **To be confirmed in an amendment.**
2. **Two-sided McNemar / binomial convention:** p = min(1, 2 x smaller tail). Equal to the "no more likely than
   observed" p-value because Bin(m, 0.5) is symmetric.
3. **`fail` beats `pass`** in §4c if an edit is both significantly different (Holm) and inside the equivalence margin.
   The text defines both but not the precedence. Also, fail uses `p <= Holm threshold`, the usual Holm convention.
4. **Sequential screening uses Bonferroni spending** (alpha / number of looks, strict `<`), two-sided by default,
   on the first 100, 200, 400 pairs. The text says "alpha spending"; the plan says alpha / looks.
5. **Sample-size formulas** (text says only "80% power"): Connor (1987) normal approximation for McNemar, and the
   equivalence formula for TOST at true difference 0 (below). Direction-blind input only. If the discordance rate is below the MDE the formula uses
   the MDE (a difference of MDE needs at least that many discordant pairs).
6. **Rare-type merge is fixed from the full sample** (`merge_rare_labels` once; `mapping=` passed into every
   bootstrap/permutation resample) so the metric's definition cannot change between resamples. A predicted rare type counts as correct for a true rare type
   (both are `other`). Types with zero true steps are excluded from the macro mean. Predictions outside `labels`
   (invalid output, `None`) are always wrong.
7. **Pooled macro recall is not a per-user quantity**, so §3's "sign-flip on per-user differences" is ill-defined for it.
   `paired_swap_permutation_test` swaps each user's two predictors (a sign flip of that user's contribution) and
   recomputes the pooled metric. For per-user-additive metrics it equals the plain `signflip_permutation_test`
   (tested). The lead should decide which one 5.6 uses.
8. **Sign-flip permutations:** exact enumeration when 2^users <= n, else Monte Carlo with p = (1 + hits) / (1 + n)
   (never exactly 0).
9. **BCa details** below (mid-rank z0, jackknife over users, one-sided lower bound at alpha for non-inferiority).
10. **Paired bootstrap CI is percentile**, not BCa (resampling independent pairs; the text does not specify).
11. **Precision/recall/F1 zero-division = 0.0.**

## Paired binary outcomes (Test 2)

**`binomial_test(k, n, alternative)`**: exact test of k successes in n trials vs p = 0.5. `greater` = P(X >= k),
`less` = P(X <= k), two-sided = min(1, 2 min(tails)). n = 0: p = 1.

**`mcnemar_exact(pairs, alternative)`**: conditional on m = n01 + n10, n01 ~ Bin(m, 0.5) under H0. `greater` = B's rate
is higher (p = P(X >= n01)); `less` means B's rate is lower. For the §4b defects (first-step rate expected to go down in B) use `less`. No discordant pairs or empty input: p = 1.

**`null_symmetry_test(pairs)`** (§4a): the same two-sided exact binomial; used as a pass check (p >= 0.05 passes).

**`paired_rate_difference(pairs)`**, **`discordance(pairs)`** (direction-blind (n01+n10)/n; empty = 0),
**`paired_bootstrap_ci(pairs, level, n, seed)`**: percentile interval over `n` resamples of pairs; empty = (nan, nan).

**`tost_paired(pairs, margin=0.05, alpha=0.05)`** returns `equivalent`, `p_lower`, `p_upper`, estimate, se.
dbar = mean(d_i); se = s_d / sqrt(n) (n - 1 denominator).
p_lower = 1 - Phi((dbar + margin) / se) (H0: diff <= -margin); p_upper = Phi((dbar - margin) / se) (H0: diff >= margin).
Equivalent iff both < alpha. n < 2: p = 1, not equivalent. se = 0 (all d_i equal, e.g. no discordant pairs): each
p is 0 if the point estimate lies inside that side of the margin, else 1. *Caveat:* with zero discordance the sample
says "equivalent" with certainty; a real run should treat tiny-discordance results with the §4a determinism rate in mind.

**`holm(pvalues, alpha)`**: step-down; sort ascending, reject while p_(i) <= alpha / (m - i), stop at first failure.

**`classify_invariance(pairs, fail_alpha, margin, tost_alpha)`**: `fail` iff two-sided McNemar p <= `fail_alpha` (pass
the Holm-adjusted threshold); else `pass` iff TOST equivalent; else `inconclusive`.
**`classify_invariance_family(edits, ...)`** derives the Holm decision across the family itself.

**`n_for_mcnemar_power(discordance_rate, mde=0.10, alpha, power=0.80, one_sided=True)`**:
n = (z_a sqrt(delta) + z_b sqrt(delta - D^2))^2 / D^2, delta = discordance, D = MDE, z_a = z_{1-alpha} (one-sided),
z_b = z_power. Returns the ceiling, unclamped (caller applies min 100 / cap 250).

**`n_for_tost_power(discordance_rate, margin=0.05, alpha=0.05, power=0.80)`**:
n = delta (z_{1-alpha} + z_{1-beta/2})^2 / margin^2, beta = 1 - power (true difference 0, Var(d_i) = delta).
At 20% discordance: 686 pairs (the pre-registration says "about 690"). Unclamped (caller applies min 100 / cap 300).

**`sequential_mcnemar(pairs, looks=(100,200,400), alpha=0.05)`**: at each look uses the first `look` pairs and stops if
p < alpha / len(looks). Looks beyond the data are skipped. Returns `stopped, look, n_used, p_value, effect`.

## Clustered data (Test 1)

**`merge_rare_labels(y_true, labels, min_support=20)`** returns `(mapping, merged_labels)`; any label with fewer than
`min_support` true steps maps to `other`; `other` is appended only if something was merged.
**`macro_recall(y_true, y_pred, labels, min_support, mapping=None)`** returns value, merged labels, per-label recall, support.
Pooled over all steps passed in (caller passes uniform U rare). Empty: nan.
**`precision_recall_f1(y_true, y_pred, positive)`**: one-vs-rest; 0/0 = 0. Per §3, call on uniform steps for precision and on uniform U rare for recall.
**`macro_recall_statistic(labels, min_support, mapping)`**: bootstrap statistic over users `(y_true_list, y_pred_list)`.

**`cluster_bootstrap_bca(per_user_data, statistic, level, n, seed, alternative)`**: resamples users with replacement.
z0 = Phi^-1((#boot < theta + 0.5 #boot = theta) / B), clamped to [1/2B, 1 - 1/2B] (mid-rank because the metrics are
discrete). Acceleration a = sum(m - t_i)^3 / (6 (sum(m - t_i)^2)^1.5) from the leave-one-user-out jackknife (0 if
no spread). Endpoint for quantile q: boot quantile at Phi(z0 + (z0 + z_q) / (1 - a (z0 + z_q))), linear interpolation.
`alternative="greater"` gives a one-sided lower bound at `level` (upper = +inf). Non-finite resample statistics are
dropped. Empty: all nan. One user: point interval. Zero spread: point interval.

**`signflip_permutation_test(per_user_diffs, n, seed, alternative)`**: statistic = mean; exact if 2^m <= n, else
Monte Carlo (1 + hits) / (1 + n). Empty or all-zero: p = 1.
**`paired_swap_permutation_test(per_user_pairs, diff_statistic, ...)`**: see choice 7.
**`noninferior(model_data, best_data, statistic, margin=0.03, level=0.95, n, seed)`**: BCa one-sided lower bound of
statistic(model) - statistic(best), resampling the *same* users for both, non-inferior iff lower > -margin.
Mismatched lengths raise; empty input: False.

## Simulation results (fixed seeds; Monte Carlo SE about 0.3 points for 4000 reps)

| Check | Setting | Measured | Bound asserted |
|---|---|---|---|
| McNemar false positive, two-sided | null, n=100, 20% discordance, 4000 reps, alpha .05 | **2.5%** | <= 6% |
| McNemar false positive, one-sided | same | **3.2%** | <= 6% |
| Sequential screening, overall FPR | null, 400 pairs, looks 100/200/400, 4000 reps | **2.5%** | <= 6% |
| TOST false "equivalent" | true diff = +5 pts exactly, n=300, 20% discordance, 4000 reps | **3.95%** | <= 6.5% |
| TOST power | true diff 0, 20% discordance, formula n = 686, 2000 reps | **80.2%** | 76-84% |
| McNemar power, alpha .05 | MDE 10 pts, 20% disc., formula n = 122, 2000 reps | **75.4%** | 70-86% |
| McNemar power, alpha .05/3 | same, formula n = 174 | **76.9%** | 70-86% |
| BCa coverage | 44 clusters, sizes 3+lognormal (heavy skew), user rates Beta(2,3), 300 reps x 400 boots | **90.7%** (SE 1.7) | 88-99% |
| Sign-flip FPR | 44 users, null, 500 perms, 1000 reps | **4.8%** | <= 7% |

Findings, stated plainly:
- **The McNemar sample-size formula under-delivers.** It is a normal approximation sized for an *unconditional* test;
  the pre-registered test is the *exact* (conservative) one, so power at the formula's n is about 75-77%, not 80%.
  Not tuned away. If true 80% is wanted, use a simple exact power search (not implemented), or inflate n by about 10%.
- TOST at the boundary rejects 3.95% (<= alpha): conservative, as expected from the normal-reference with n=300 and
  discordance 20%. The "false equivalent" rate should not be read as exactly alpha at small n or low discordance.
- **BCa coverage is 90.7% against a nominal 95%**: under-coverage of about 4 points with 44 skewed clusters. Reported,
  not corrected. Intervals in 5.6 should be read as somewhat optimistic; the non-inferiority bound inherits this
  (a one-sided "95%" bound is probably closer to 90-92%).
- Sequential Bonferroni screening is very conservative (2.5% for alpha 5%).
