# Scoring Test 2 (`ecosim/evaluation/scorer.py`, micro-phase 3.3)

Session logs in (`docs/logs.md`, one dict per session), the pre-registered numbers and verdicts out. Pure Python: no
browser, no model. Statistics come from `ecosim/evaluation/stats.py` (`docs/stats.md`). The scorer reports; the human
decides. This file was rewritten from the code after the original was lost (uncommitted, in a worktree cleanup), then
revised after an independent review of the scorer against the pre-registration. `docs/PREREGISTRATION.md` A4 refers
to it.

The pre-registered path has no analyst knobs: `score()` and `go_no_go()` hard-wire the outcome (`first_step`), the
alphas (0.05; Holm over each family of 3), the margins (10 and 5 points), the error rule and the pairing keys. The
only human input is `warning_explained` on `go_no_go`. Edit names come from `stores/tamsin-hollow/edits/manifest.json`
(`edit_roles()`).

## Choices that go beyond the pre-registration's text

1. **Error sessions.** A pair is dropped if either side ended in `error`. Dropped pairs and error counts are always
   reported, under every comparison line of the report. (The old `errors="as_failure"` option is gone.) **A4 cutoff:**
   if MORE than 5% of the sessions on either side ended in error, the comparison is **unusable**: its verdict says
   so, it cannot pass, and it is never interpreted. The share is measured over the sessions whose key is on both sides,
   per side, before errors are excluded. Exactly 5% is still usable. An unusable invariance edit is classified
   `unusable` and blocks go criterion 4 until it is re-run (our reading; A4 says "unusable, re-run").
2. **Unpaired personas** are listed and counted, never scored and never silently dropped.
3. **Duplicates are errors.** If two selected sessions on one side share a pairing key (a retry, a pooled crowd), the
   scorer raises `DuplicateSessions`. It never picks one by file order. A session on both sides of a comparison
   (a selection that pools the baseline with its re-run) raises `ValueError`.
4. **Pairing key.** `(persona_id, seed)` for shared-seed comparisons; `persona_id` alone for the A/A re-run (fresh
   seeds). A session with no persona id is keyed `seed-<seed>`.
5. **Selections are `crowd_id`-scoped.** `score()` takes the baseline crowd and the two re-run crowds by name: A is the
   baseline crowd's version-A sessions, an edit's B is the baseline crowd's version-B sessions for that edit (that is
   what `compare_edit` writes), and each 4a re-run is its own crowd. `aa_null_symmetry`, `determinism_rate` and
   `compare` take no default selectors; `defect_test`, `invariance_test` and `compare` take no default edit (no
   pooling of several edits' B sessions).
6. **Provenance is derived.** The model and prompt commit come from the records, not from the caller. A comparison
   whose sessions used more than one of either raises `MixedProvenance`. The report prints both.
7. **Required pairs, incomplete, underpowered.** Each edit's required pairs is its pilot's target (`SampleSize.n`), or
   the pilot size (100) if none is given. An edit with fewer pairs RUN (errored pairs included) is **incomplete**:
   never a pass, never a fail, listed with "n of required". If the pair cap bound the sample size, a defect that
   did not pass reads "underpowered", and an inconclusive invariance edit reads "underpowered". A family is scored only
   when all three of its edits have sessions; missing edits are listed under "Not run".
8. **Zero discordant pairs.** Wording: "zero discordant pairs on the first-step outcome". For an invariance edit with
   at least the required pairs, it counts as a **pass** (A4), labelled a pipeline check. With fewer pairs the edit is
   incomplete ("zero discordant pairs so far"). For the A/A check it passes with p = 1, labelled the same way. For a
   defect it simply fails ("no significant fall").
9. **Step-cap warning** fires only when the share is strictly above 20%. Criterion 5 fails when there are no sessions.
   `warning_explained` is the human's input; the scorer never sets it.
10. **Steps to the first step** = `first_step_at + 1` (counts from 1; the logs count from 0).
11. **Price-related action** = a step whose target text matches `price|\$|\bcost|shipping|discount|\bsale\b|compare|\bdeal|\bfree\b`
    (case-insensitive); the metric is the share of sessions with at least one. Thirds are by `persona.price_sensitivity`.
12. **Endings outside the known four** (`leave`, `step_cap`, `checkout`, `error`) are counted as `other`, never dropped.
13. **Intervals.** Test 2's paired-bootstrap intervals (percentile, 10,000 resamples, seed 0) are **not coverage-checked
    by simulation**; each is printed with that label.
14. **Holm.** The defect family and the invariance fail test use `stats.holm` at 0.05. Each result shows the level it
    was tested at; a hypothesis behind an earlier non-rejection is "not tested" (no level shown). An unusable or
    incomplete edit enters Holm with p = 1 and cannot pass.
15. TOST statistic, fail-beats-pass precedence, the two-sided p convention and the sample-size formulas: `docs/stats.md`
    and A3.

## Definitions

### The binary outcomes (`outcome_value`)
One 0/1 per session from `record["outcome"]`: `first_step`, `add_to_cart`, `reached_checkout` are the logged booleans;
`leave`, `step_cap`, `checkout`, `error` are 1 when `outcome.end` equals that word. The **primary outcome** is
`first_step`; the secondary ones in a comparison are `add_to_cart`, `leave`, `reached_checkout`, `step_cap`.

### Funnel (`funnel`)
One row per page version (`A`, `B`, or `B:<edit>`), over **all** sessions, errors included. The report says that these
rates differ from the comparisons' rates: a comparison counts only matched pairs, with error pairs dropped, and an
edit's B column covers only the personas run for it.

### Pairs (`pairs`) and an effect (`effect`)
`pairs` selects, checks (shared sessions, duplicates, provenance), pairs and drops error pairs, and reports what it did
not pair (`PairSet.counts()`). An effect is the rates, **difference = (n01 - n10) / n** (B minus A), the 95%
paired-bootstrap percentile interval, `n01` (B only), `n10` (A only), discordance `(n01 + n10) / n`, and exact McNemar
p-values (two-sided `min(1, 2 x smaller tail)`, B lower, B higher). No discordant pairs: p = 1.
`exposed_only` is a clearly secondary breakdown (pairs whose B session was exposed); it never decides a verdict.

### 4a (`aa_null_symmetry`, `determinism_rate`)
- **Null symmetry:** re-run vs baseline on persona alone; two-sided exact binomial on the A-only / B-only split. Pass iff
  n > 0, p >= 0.05 and the comparison is usable.
- **Determinism:** same page, same seed. Share of pairs whose first-step outcome differs, and share whose whole action
  sequence differs. No pass or fail in the pre-registration, so none here.

### Sample size from the pilot (`pilot_sample_size`)
Uses only the direction-blind discordance of the 100 pilot pairs. Defect: 80% power at a 10-point difference,
one-sided exact McNemar at alpha 0.05/3, inflated by 10%, clamped to 100..250. Invariance: 80% power of TOST at a true
difference of 0, margin 5 points, inflated by 10%, clamped to 100..300. `underpowered`: the inflated count exceeded the cap.

### 4b (`mechanical_check`, `defect_test`, `defect_family`)
One-sided exact McNemar, B lower, on `first_step`. The mechanical check is tested alone at 0.05 (a fixed 100 pairs) and, by amendment A6, on the **add-to-cart rate**, not first step: `remove-add-to-cart` removes only that button, while first step also counts option selects and checkout controls, which remain. The report names the outcome used and why.
The three behavioural defects are one Holm family at 0.05. A rate that moved the wrong way is called out.

### 4c (`invariance_family`, `invariance_test`)
Per edit, Holm over the two-sided exact McNemar p-values: **fail** if significant after Holm; else **pass** if TOST
(+/-5 points, alpha 0.05) declares equivalence; else **inconclusive**. `invariance_test` on one edit is not
Holm-adjusted, and its verdict says so.

### 4d (`ending_mix`, `persona_coherence`)
- **Endings:** count and share of `leave`, `step_cap`, `checkout`, `error`, `other`, with Wilson intervals, on the
  baseline. The warning is raised above 20% `step_cap`.
- **Coherence:** sessions with a `price_sensitivity`, sorted by it (ties by persona id, then seed); the bottom and top
  `floor(n / 3)` compared on leave rate and on the share with a price-related step; top minus bottom, unpaired
  percentile bootstrap (2,000 resamples). The thirds are partly income thirds (printed with every table). Descriptive.

### Go criteria (`go_no_go`)
1. 4a null symmetry passes. 2. The mechanical check passes. 3. At least 2 of the 3 behavioural defects pass, and
`hide-price` is one. 4. At least 2 of the 3 invariance edits pass and none fails; inconclusive counts against it;
an unusable or incomplete edit blocks it; a zero-discordance pass counts. 5. The step-cap warning is not raised (or
`warning_explained`), and there are sessions. A missing result fails its criterion as "not run".

### Report (`score`, `render_markdown`)
`score(records, baseline_crowd=..., aa_crowd=..., determinism_crowd=..., sample_sizes=...)` runs everything the records
support. `render_markdown` prints the label **"mock store, simulated shoppers, no human data"**, the commit, the model
and prompt commit read from the records, a pairing line under every 4a/4b/4c line, the "Not run" list, the sample
sizes (with UNDERPOWERED), and labels every interval. Missing numbers print as `n/a`.
