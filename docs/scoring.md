# Scoring Test 2 (`ecosim/evaluation/scorer.py`, micro-phase 3.3)

Session logs in (`docs/logs.md`, one dict per session), the pre-registered numbers and verdicts out. Pure Python: no
browser, no model. Statistics come from `ecosim/evaluation/stats.py` (`docs/stats.md`). The scorer reports; the human
decides. This file was rewritten from the code after the original was lost (uncommitted, in a worktree cleanup), so it
describes the code as it stands. `docs/PREREGISTRATION.md` A4 refers to it.

## Choices that go beyond the pre-registration's text

Everything below is a decision the text left open. A4 records most of them; the rest are listed so they can be
amended before the run they affect.

1. **Error sessions.** A pair is dropped if either side ended in `error` (`errors="exclude"`, the default). The
   dropped pairs and the error counts are always reported. `errors="as_failure"` keeps those pairs with the outcome as
   logged; it is a sensitivity option and never the default. **A4 cutoff:** if MORE than 5% of the sessions on either
   side ended in error, the comparison is **unusable**: its verdict says so, it cannot pass, and it is never
   interpreted. The share is measured over the sessions whose pair key is on both sides (the ones a pair could be made
   from), per side, before errors are excluded. Exactly 5% is still usable. The cutoff applies under both error rules.
   An unusable invariance edit is classified `unusable` (not `inconclusive`) and blocks go criterion 4 until it is
   re-run (this reading of criterion 4 is ours; A4 says only "unusable, re-run").
2. **Unpaired personas** (a key on one side only) are listed and counted, never scored and never silently dropped.
   If several sessions on one side share a key, the first in file order is kept and the extras are counted
   (`duplicate_sessions`).
3. **Pairing key.** Normally `(persona_id, seed)` across any `crowd_id`. For the A/A re-run (fresh seeds) it is
   `persona_id` alone. A session with no persona id is keyed `seed-<seed>`.
4. **Zero discordant pairs.** For an invariance edit the verdict is the classification followed by "pipeline check:
   all sessions identical", and criterion 4 counts it as a pass, read literally (A4). For the A/A check zero
   discordant pairs gives p = 1 and passes, labelled the same way. For a defect it simply fails ("no significant
   fall").
5. **Step-cap warning** fires only when the share is strictly above 20%. `warning_explained` is a human input to
   `go_no_go`; the scorer never sets it.
6. **Steps to the first step** = `first_step_at + 1` (counts from 1); the logs count steps from 0.
7. **Price-related action** = a session step whose target text matches the regular expression
   `price|\$|\bcost|shipping|discount|\bsale\b|compare|\bdeal|\bfree\b` (case-insensitive). The share of sessions with at
   least one such step is the metric. The top and bottom thirds are by `persona.price_sensitivity`.
8. **Intervals.** Test 2's paired-bootstrap intervals (percentile, 10,000 resamples, seed 0) are **not coverage-checked
   by simulation**, and every one is printed with that label. A3's coverage finding (about 91%) was for BCa intervals
   over 44 users in Test 1, a different procedure.
9. **Holm** for the defect family is `stats.holm` over the one-sided p-values (step-down, `p <= alpha / (m - rank)`).
   An unusable or empty edit enters with p = 1.
10. **Pass/fail precedence, TOST statistic, the two-sided p convention and the sample-size formulas** are the choices
    listed in `docs/stats.md`; A3 records them.

## Definitions

### The binary outcomes (`outcome_value`)
One 0/1 per session, from `record["outcome"]`:
`first_step` and `add_to_cart` are the logged booleans; `reached_checkout` likewise; `leave`, `step_cap`, `checkout`,
`error` are 1 when `outcome.end` equals that word. The **primary outcome** is `first_step`; the secondary ones in a
comparison are `add_to_cart`, `leave`, `reached_checkout`, `step_cap`.

### Funnel (`funnel`)
One row per page version (label `A`, `B`, or `B:<edit>`), over **all** sessions, errors included: sessions; first-step
rate with a 95% Wilson interval (nominal); add-to-cart, checkout and leave rates; ending counts; median steps to the
first step (over sessions that reached it); mean steps per session (`len(steps)`); error share; and, for sessions that
ended in `leave`, the count by `outcome.section` (`(none)` when unset).

### Pairs (`pairs`)
A selector is a version string (`"A"`), a dict of field values, or a function. Given an `edit`, B is narrowed to that
edit and A may carry no edit or the same one. `exposed_only=True` keeps pairs whose B session has a
`first_exposure_step` (a secondary breakdown only; never a verdict). The result lists the pairs and everything not
paired: unpaired keys on each side, error pairs excluded, error counts, duplicates, the error rule, the matched count
and per-side matched errors for the 5% cutoff.

### An effect (`effect`)
For a list of `(a, b)` pairs: rates `a` and `b`; **difference = (n01 - n10) / n** (B minus A); the 95% paired-bootstrap
percentile interval; `n01` (B only), `n10` (A only); discordance = `(n01 + n10) / n`; exact McNemar p-values, two-sided
(`min(1, 2 x smaller tail)`), B lower (`less`) and B higher (`greater`). No discordant pairs: p = 1.

### A comparison (`compare`)
The primary effect, the four secondary effects, steps to the first step (median per side, and the mean paired
difference among pairs where both sides reached it), pairing counts, the exposure breakdown (share of B sessions with a
first exposure) and the exposed-only effect. Notes name error and unpaired counts.

### 4a (`aa_null_symmetry`, `determinism_rate`)
- **Null symmetry:** pairs the unedited re-run with the baseline (`match="persona"` by default: fresh seeds), takes the
  two-sided exact binomial p on the A-only / B-only split (`stats.null_symmetry_test`). **Pass iff n > 0, p >= 0.05 and
  the comparison is usable.** Reports the difference, its interval and the discordance.
- **Determinism:** same page, same seed (`match="persona_seed"`). Reports the share of pairs whose first-step outcome
  differs, and the share whose whole action sequence (type and target at every step) differs. No pass or fail in the
  pre-registration, so none here.

### Sample size from the pilot (`pilot_sample_size`)
Uses **only** the direction-blind discordance of the 100 pilot pairs. Defect: pairs for 80% power at a 10-point
difference, one-sided exact McNemar at alpha 0.05/3 (Connor's normal approximation), inflated by 10% (A3), clamped to
100..250. Invariance: pairs for 80% power of TOST at a true difference of 0, margin 5 points, alpha 0.05 (Chow-Shao-Wang),
inflated by 10%, clamped to 100..300. `underpowered` means the inflated formula count was above the cap.

### 4b (`mechanical_check`, `defect_test`, `defect_family`)
One-sided exact McNemar, expected direction B lower, on `first_step`. The mechanical check is tested alone at alpha
0.05. The three behavioural defects are one Holm family at alpha 0.05; `passed` is Holm's step-down decision and
`threshold` is the level at that edit's rank. A rate that moved the wrong way (higher, one-sided p <= 0.05) is called
out in the verdict.

### 4c (`invariance_family`)
Per edit, with the family Holm over the two-sided exact McNemar p-values: **fail** if significant after Holm; else
**pass** if TOST (two one-sided z-tests on the mean of the paired differences, margin +/-5 points, alpha 0.05) declares
equivalence; else **inconclusive**. Fail wins over pass. `underpowered` is set when the edit ran fewer pairs than its
pilot-required count.

### 4d (`ending_mix`, `persona_coherence`)
- **Endings:** count and share of each of `leave`, `step_cap`, `checkout`, `error` with Wilson intervals, on a chosen
  version (the baseline). The warning is raised when the `step_cap` share is above 0.20.
- **Coherence:** sessions with a `price_sensitivity` are sorted by it (ties by persona id, then seed); the bottom and
  top `floor(n / 3)` are compared on leave rate and on the share with a price-related step. Differences are top minus
  bottom with an unpaired percentile bootstrap (2,000 resamples). Price sensitivity partly follows income in the
  sampler, so the thirds are partly income thirds (printed with every table). Descriptive only.

### Go criteria (`go_no_go`)
Five criteria, evaluated literally; a missing result fails its criterion as "not run":
1. 4a null symmetry passes.
2. The mechanical check passes.
3. At least 2 of the 3 behavioural defects pass, and `hide-price` is one of them.
4. At least 2 of the 3 invariance edits pass and none fails. Inconclusive counts against it; an unusable edit blocks
   it; a pipeline-check pass counts as a pass.
5. The step-cap warning is not raised, or `warning_explained=True` was passed by the human.

### Report (`score`, `render_markdown`)
`score` runs everything the records support (a family needs all of its edits present). `render_markdown` always prints
the label **"mock store, simulated shoppers, no human data"**, the commit and the model, labels every interval, and
prints missing numbers as `n/a`.
