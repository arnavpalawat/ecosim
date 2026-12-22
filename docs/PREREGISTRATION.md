# Pre-registration: ecosim shopper simulator (MVP)

Status: **v3, approved by the human (2026-12-22)** (micro-phase 0.4). v2 addressed an adversarial review of v1
(statistical and forking-path issues). v3 fits everything under the human's budget (§0). Once approved, this file is frozen at its commit. Later changes go in §9,
**committed before the run they affect**, and every result records the commit hash it ran under.

What this fixes in advance: the metrics, baselines, splits, sample sizes, tests and decision rules for **Test 1**
(OPeRA, micro-phases 5.4–5.6) and **Test 2** (mock stores, 4.2–4.5).

## 0. Budget: under $20 in total

**Hard cap: $20 for all model inference in Phases 4 and 5**, including prompt development, smoke runs, debugging and
GPU idle time. It's enforced in code by the spend meter (2.1, 3.1): **a run that would exceed its allocation stops
and is reported as incomplete or underpowered. It is never silently extended.**

| Allocation | Cap |
|---|---|
| Test 1: prompt development on tuning users | $1.00 |
| Test 1: test runs (2 models + persona ablation) | $5.00 |
| Test 2: all crowds | $11.50 |
| Reserve: smoke tests, cold starts, re-runs after infrastructure failures | $2.50 |

**Worst case at the caps, at the planning figure:**
- **Test 1:** about $3.96. That's 1,376 steps × 3 runs, assuming OPeRA pages cost about 3× a mock-store step and
  Qwen3-8B about 40% of the 30B.
- **Test 2:** about $11.40. That's about 1,900 session-equivalents of 15 steps, assuming an edited re-run covers about
  60% of a session.

Typical costs should be lower: edits that change nothing visible are free, and the pilots usually stop below the caps.

**Planning figure:** about $0.0004 per shopper step on Qwen3-30B-A3B. This is an **unverified estimate** (an H100 at
roughly $4/h serving about 2,500 calls in 10–15 minutes). The first real measurement (2.5) replaces it and is entered in
§9. If the measured cost projects over a cap, scope is cut **in this order**, each step recorded in §9 before running:
1. Invariance pair cap 300 → 200.
2. Behavioural-defect pair cap 250 → 200.
3. Baseline crowd 500 → 400 (the pair caps above shrink with it).
4. Stop and ask the human.

**Order of runs (saves running Test 2 twice):** Test 1 runs first and picks the model. **Test 2 runs once, on the
picked model.** If Test 1 can't run (gate G3 not given), Test 2 runs on Qwen3-30B-A3B and the pick waits.

## 1. Questions

- **Q1 (Test 1):** given a real shopper's persona, their **true** history and the current page, how well does the
  model predict their next action? Which candidate model is good enough at the lowest cost? This is **step-level
  next-action prediction under true history**. It is not evidence that free-running simulated sessions are realistic.
- **Q2 (Test 2):** on a mock store, does the simulated crowd (a) behave the way the statistics assume when nothing
  changes, (b) react to real defects, and (c) ignore edits that don't change meaning?

Neither test shows the simulator predicts **real** A/B outcomes. That needs Phase 7 (§8).

## 2. Shared definitions

- **Action types:** the frozen vocabulary of micro-phase 1.4 (`click`, `scroll_to`, `search`, `select_option`,
  `set_quantity`, `back`, `read`, `leave`). For metrics, `click` is split into `click_purchase` (a purchase-intent
  element, below) and `click_other`. That makes **9 types**.
- **Purchase-intent action ("first step"):** add to cart; selecting a product option or plan; clicking a buy,
  subscribe or checkout control. The element list for the mock store is fixed in 4.1 **before** any Test 2 run.
- **Session outcome:** `first_step` (a purchase-intent action happened), `add_to_cart`, `leave`, or `step_cap`
  (reached 20 steps).
- **Pairing and seeds:** each crowd unit is a **pair** (one persona with one seed, on version A and version B). The
  seed derives from `(store, persona_index)`, so A and B share it. With shared seeds, any difference between A and B
  comes from the edit **plus** any nondeterminism in the inference backend. §4a measures that second part.

## 3. Test 1: OPeRA step prediction (research data, 51 Amazon shoppers)

**Models compared (fixed list):** Qwen3-8B (non-thinking mode) and Qwen3-30B-A3B-Instruct-2507. No third reference
model (budget, §0).

**Split and sample (fixed numbers):**
- Users are split at random with seed `20261222`: **10 tuning users**, **41 test users**. Not stratified.
  Prompts are developed only on tuning users.
- **Uniform sample:** up to **20 steps per test user**, drawn at random with the same seed (all of a user's steps if
  they have fewer). That's at most 820 steps, and no user dominates.
- **Rare set:** **every** test-user step whose true action is `leave` (the session ends without purchase) or a
  purchase action.
- The OPeRA mapping (5.2) and page conversion (5.3) are frozen, with coverage reported, before any test run.
  Unmappable **ground-truth** steps are excluded and counted. **Invalid model output always counts as wrong**, never
  as excluded.

**Procedure:**
- Teacher forcing: at step t the model sees the persona (from the user's survey), the true actions 1..t−1, and the
  true step-t page through our reader.
- **One prediction per step, greedy decoding.** No sampled predictions: they only fed a top-3 metric that's nearly
  meaningless with 9 types, and they'd cost about 10× the budget (§0).
- Prompt and settings are frozen. Their commit hash is entered in §9 **before** the test run.
- One run per model. A run may resume after an infrastructure failure, keeping finished steps. Every restart is
  logged. Re-running with changed prompts or settings is not allowed.

**Metrics:**

| | Metric | Definition |
|---|---|---|
| **Primary** | **Macro recall** | Over the 9 types. Each type's recall uses **all** its true steps in uniform ∪ rare. Types with fewer than 20 true test steps are merged into `other` (rule fixed now; the merged list is reported). |
| Secondary | Uniform accuracy | Plain accuracy on the uniform sample, plus the full per-type recall table |
| Secondary | Leave and purchase precision, recall, F1 | Recall on uniform ∪ rare. **Precision on the uniform sample only**, so predicting `leave` everywhere is penalised. |
| Secondary | Exact match | Type and target both match. The paper's 41% used a different setup, so **this is not comparable** and isn't claimed as such. |
| Secondary | Invalid-output rate | |
| Cost | $/step, s/step | Measured |

**Uncertainty and tests:**
- 95% CIs from a **cluster bootstrap over test users** (resample users and carry all their uniform and rare steps;
  10,000 resamples; **BCa** intervals).
- The spread of per-user scores is reported.
- **Confirmatory paired comparisons** (same steps, two predictors) use a **user-level sign-flip permutation test**
  (10,000 permutations) on per-user differences, with **Holm** correction within each family below.

**Baselines** (fit on tuning users):
- B0: uniform random over the 9 types (a floor).
- B1: always the most common type.
- B2: same type as the previous action.
- B3: first-order Markov over types, add-one smoothing, ties broken toward B1's type.
- B4: the **picked** model with the persona removed.

**Decision rule (5.6):**
1. **Usable:** a model must beat both B1 and B3 on macro recall. That's one family of 2 tests per model, Holm-adjusted
   across all models' tests, at alpha 0.05. If no model is usable, stop and report.
2. **Best:** the usable model with the highest macro recall. On a tie, the cheaper one.
3. **Eligible:** a usable model is eligible if it is **non-inferior** to best: the BCa one-sided 95% lower bound of
   (model − best) is above **−3 percentage points**. Best is always eligible.
4. **Pick:** the cheapest eligible model, by measured $/step. If it later fails Test 2's go criteria, the next
   cheapest eligible model goes through Test 2. If none passes, stop and report.
5. **Persona check:** the persona is kept only if the picked model beats B4 (permutation test, alpha 0.05). Otherwise,
   report that personas didn't help on OPeRA.
6. Optional and descriptive: on tuning users only, free-running sessions (the model's own history) vs real sessions,
   comparing session length and outcome. No decision depends on this.

## 4. Test 2: crowd sense checks on the mock store (no human data)

**Outcome:** first-step rate (primary); add-to-cart rate, leave rate, leave section, steps to first step (secondary).
**Test:** exact McNemar on paired binary outcomes. Effect = difference in rates (B − A) with a paired-bootstrap 95% CI.

**No early stopping on effects in Test 2.** The sequential-stopping rule (3.4) is for **screening** runs only. It's
validated by simulation in 3.4: the false-positive rate must be ≤ alpha under a simulated null.

**One baseline crowd, reused.** The unedited page is run once with **500 personas** (seeds fixed). That's the A side
of every comparison below. Each edit only re-runs each shopper **from the step where they first see the edited part**
(3.2). Shoppers who never see it keep their baseline outcome at no cost. When an edit leaves the reader's output
unchanged (e.g. renamed CSS classes), no shopper is exposed, and that result is reported as a **pipeline check**.

**Sample size by blinded internal pilot (4b, 4c).** Each edit first runs **100 pairs**. From those, only the **total
number of discordant pairs** is used, **not their direction**, to compute the pair count for 80% power. The run then
continues to that count, between 100 and the cap. Using only the direction-blind total is the standard way to
re-estimate sample size without inflating error rates.

**4a. Noise and determinism (4.2), run first.**
- **Determinism check:** 50 pairs of the **same page with the same seed** (A from the baseline, B re-run). The share
  that differs is the backend's nondeterminism rate. Reported. If it's above 0, it's part of every comparison's noise.
- **Null-symmetry check:** **300 personas re-run on the unedited page with fresh seeds**, paired with their baseline
  sessions.
  - Under "no difference", discordant pairs split 50/50 between A-only and B-only.
  - **Pass:** a two-sided exact binomial test on that split gives p ≥ 0.05. The difference in rates, its CI and the
    discordance rate are reported.
  - The McNemar procedure's own false-alarm rate is checked by simulation (3.4), not by these runs.
- If 4a fails, Phase 4 stops and is reported. No A/B result is interpreted.

**4b. Defects (4.3).** Four defect edits, fixed in 4.1, each with its expected direction (first-step rate down).
- **Mechanical check:** remove Add to cart, at a fixed 100 pairs. The outcome changes mechanically because the control
  is gone, so this only checks the plumbing. It's reported separately and **must** pass.
- **Behavioural defects:** hide the price; vague CTA text; pricing pushed below the fold.
- **Minimum detectable effect:** 10 percentage points.
- **Sample size:** blinded internal pilot. The target gives 80% power for a one-sided exact McNemar at alpha
  0.05 / 3 (the strictest Holm level). Minimum 100 pairs, **cap 250**.
- **Pass:** one-sided exact McNemar significant after **Holm across the 3 behavioural defects**, in the expected
  direction.

**4c. Invariance (4.3).** Three meaning-preserving edits, fixed in 4.1: paraphrased copy, reordered footer, renamed
CSS classes.
- **Equivalence margin: ±5 percentage points.** At v1's ±3 points the test could never pass at 400 pairs; see the
  note below.
- TOST at alpha 0.05 per edit.
- **Sample size:** blinded internal pilot. The target gives 80% power for TOST when the true difference is 0.
  Minimum 100 pairs, **cap 300**. If the cap isn't enough, the edit is run at the cap and reported as underpowered.
  (At 20% discordance, 80% power needs about 690 pairs. If the edit changes little, discordance with shared seeds
  should be far lower.)
- Each edit is classified as:
  - **pass:** equivalent;
  - **fail:** a significant difference, two-sided, Holm across the 3 edits;
  - **inconclusive:** neither.

**4d. Persona coherence and endings (4.4).** Descriptive with CIs, not a gate.
- **Coherence:** top vs bottom third by price sensitivity, compared on price-related actions and leave rate.
- **Endings:** shares of each outcome, with a **warning flag** if more than 20% of sessions hit `step_cap`.
- **Test 2 does not validate that personas matter.** Only Test 1's persona check (§3 rule 5) speaks to that.

**Go criteria for leaving Phase 4 (4.5).** All of:
1. 4a passes.
2. The mechanical check passes.
3. At least **2 of 3** behavioural defects pass, and **"hide the price" must be one of them**.
4. At least **2 of 3** invariance edits pass, and **none** fails. Inconclusive counts against criterion 4.
5. The 4d warning flag doesn't trigger, or it's explained to the human before going on.

The human makes the go/no-go call with the report.

## 5. Checker tier (3.5)

About 10% of sessions are re-run on the checker model (gate G5). Agreement is reported on step type and session
outcome. Descriptive only. **It can't override the go/no-go.**

## 6. Labels and data handling

- Every number derived from OPeRA: **"OPeRA, 51 Amazon shoppers, research data; step-level prediction under true
  history"**. No model trained on OPeRA ships.
- Mock-store numbers: **"mock store, simulated shoppers, no human data"**.
- Run logs and reports go in `results/` (committed), each with the commit hash it ran under. Downloaded data goes in
  `data/` (not committed).

## 7. Known limits (stated before any result)

- 41 test users means wide intervals. Small differences between models may not be resolvable. The non-inferiority
  rule then falls back to the best model.
- Teacher forcing hides compounding errors. Free-running realism isn't tested here.
- OPeRA is Amazon. The mock store is one small store. A text reader can't see purely visual edits.
- Test 2 shows the crowd is **sensible**, not **realistic**.
- Sample sizes in 4b and 4c depend on the measured noise. With a noisy backend they'll hit their caps (250 and
  300), and the results will be reported as underpowered. That's the price of the $20 budget.
- One mock store and one baseline crowd: every Test 2 comparison shares the same 500 personas.

## 8. What these results cannot show

That the simulator predicts **real** A/B outcomes on real stores. That needs real visitors and real A/B tests
(Phase 7), with their own pre-registration.

## 9. Amendments

### A1 (2026-12-22): after download and verification, before any model run

Based only on descriptive counts of the downloaded data (no model output has been seen):
- **Users:** the files contain **54** unique users (the card says 51). The split stays random with seed `20261222`:
  **10 tuning users and the remaining 44 test users**. The uniform sample becomes at most 20 × 44 = 880 steps.
- **Missing surveys:** 6 of 66 user rows have an empty survey. Those users stay in the split. Their persona is
  "not available", and they're scored like everyone else. Persona-dependent results are also reported on the users
  with a survey, as a secondary breakdown.
- **Observation size:** the median `simplified_html` is about 118,000 characters (roughly 30k tokens), far above the
  §0 planning figure. The page reader's no-layout mode compresses every OPeRA observation to a **fixed cap of 4,000
  tokens**, with a documented truncation order, set in 1.3/5.3 **before** the test run. The cap is the same for every
  model and baseline. Its share of truncated steps is reported.
- **Test 1 cost fallback** (new, in this order, each step recorded here before running): uniform sample 20 → 15 → 10
  steps per test user. Then the rare set is capped at 300 steps, chosen at random with the split seed. Then stop and
  ask the human.
- **Leave:** the full version has no terminate action. Each session that doesn't end on a purchase click gets a
  final synthetic `leave` step. That mapping is frozen in 5.2 with the rest.

### A2 (2026-12-22): measured cost per step replaces the planning figure

Measured on the deployed Qwen3-30B-A3B-Instruct-2507-FP8, H100, vLLM 0.35.0, with a synthetic ~4,000-token
shopper-step prompt and ~300 output tokens (`results/2.1-smoke.md`):
- $0.00186 per step at 1 concurrent call, $0.00027 at 16, and $0.00020 at 48 (warm server).
- Each cold start costs about $0.16 (131 s).

**Planning figure for §0: $0.0003 per step**, a conservative all-in figure, replacing $0.0004. This only holds if
**crowd and replay runs keep at least 16 calls in flight**, which is now a requirement for 3.1 and 5.4. Runs below
that concurrency must be costed at the measured single-call rate. The §0 caps are unchanged; the worst cases now
project about 25% under them. Already spent: $0.38 of the reserve, on the 2.1 deploy and smoke test.

### A3 (2026-12-22): Test 1 page cap, target matching, and the statistics details. Before any model run.

Based on converting every OPeRA page through the page reader (CPU only; `results/5.3-opera-pages.md`) and on
simulation checks of the statistics library (`docs/stats.md`). No model output has been seen.

**Page cap for Test 1: 8,000 tokens** (was 4,000 under A1). The human approved this.
- At 4,000 tokens, 92% of pages were cut, and the cap removed 13% of recorded click targets. 8,000 recovers about
  46% of those. The live simulator keeps 4,000 (mock-store pages are 200–600 tokens).
- **Cost check:** about 1,436 steps × 3 runs × ~8,000 prompt tokens comes to roughly $4 at the measured rates, inside
  the $5 Test 1 allocation. The A1 fallback order still applies if it projects over.

**Exact match is scored on the matchable subset only.**
- Only 53% of recorded clicks and inputs can be matched to an element. For 29%, OPeRA's simplified HTML doesn't
  contain the clicked control at all (a limit of the data). The rest are lost to the cap, or are ambiguous or
  duplicated.
- So: exact match is reported **only on steps whose target resolves** (or resolves to a set of indistinguishable
  duplicates, any of which counts). The matchable share is stated next to it, overall and by click type. It is never
  compared with other papers' figures.
- **The primary metric is unaffected.** Action types come from OPeRA's own labels, not from matched elements.

**Statistics details, where the text above was silent** (`docs/stats.md` lists all of them):
- **Equivalence test (4c):** two one-sided z-tests on the mean of the paired differences, with the paired standard
  error. If an edit is both "equivalent" and "significantly different", it counts as **fail**. With zero discordant
  pairs (identical sessions), it's reported as a pipeline check, as §4 already says.
- **Two-sided exact McNemar:** min(1, 2 × the smaller tail).
- **Sample sizes (4b, 4c):** the formula's pair count is **inflated by 10%**. Simulation showed the exact test reaches
  75–77% power, not 80%, at the uninflated size. The caps (250 and 300) are unchanged.
- **Intervals with 44 users under-cover.** A nominal 95% BCa interval covered 90.7% in simulation (44 unequal
  clusters). So the **decision rules** (§3 rules 1 and 3) use a nominal **97.5%** level. Reported intervals are
  labelled "95% nominal; about 91% coverage in simulation".
- **Model comparisons on macro recall** (§3 rules 1, 3 and 5) use a **paired-swap permutation test**: each user's
  two predictors are swapped at random, and the pooled metric is recomputed (10,000 permutations). Macro recall is
  pooled across users, so "per-user differences" aren't defined for it.
- **The merge of rare action types** (< 20 true test steps → `other`) is fixed once, from the full test sample,
  before any model's predictions are scored.


### A4 (2026-12-22): how Test 1 actions are typed, and Test 2 scoring details. Before any model run.

Based on mapping every recorded OPeRA action (`docs/opera-mapping.md`, `results/5.2-opera-mapping.md`; counts only,
no model output) and on the scorer's written rules (`docs/scoring.md`).

**Test 1 scores six action types:** `scroll_to`, `click_other`, `search`, `click_purchase`, `leave`, `back`.
- §2's nine types can't all be determined on both sides for Amazon pages. Option and quantity choices there are
  swatches and +/- buttons, which the model can only express as clicks. So `select_option` and `set_quantity` merge
  into `click_other`.
- `read` never occurs in the data. A predicted `read` counts as wrong and isn't a class.
- **Purchase click, for Test 1, means OPeRA's `purchase` click type** (add to cart, buy now, checkout, subscribe).
  Option selection isn't included here. §2's wider "first step" definition still applies to Test 2 on the mock store.
- **Typing the model's predicted clicks:** a fixed rule on the element's role and name (add to cart, buy now,
  checkout, place order, subscribe, or a button named exactly `Submit`, which is how Amazon's unlabelled Buy Now
  input reads). Measured against OPeRA's own labels on all 2,996 matchable click targets: **precision 96.9%, recall
  100%** (test users: 98.6% / 100%). The 11 false positives are a price-filter Submit button.
- **Ceiling:** 11.9% of true purchase clicks have no element in the observation, so no model can select them.
  Purchase recall is therefore reported with this ceiling stated.
- **A search is one step:** the box click, the typing and the submit collapse into one `search`.
- **Coverage:** 87.2% of recorded rows map. The rest are tab switches (6.7%) and new-page, reload and forward
  navigations (6.0%), which aren't shopper actions in our vocabulary. They're excluded and counted, as §3 says. 306
  synthetic `leave` steps are added (A1).
- **Step pool for the 44 test users: 21,565 steps.** `scroll_to` 16,887; `click_other` 3,376; `search` 610;
  `click_purchase` 312; `leave` 249; `back` 131. No class is under 20, so no merge into `other`.
- **The Test 1 sample:** at most 20 random steps per test user (≤ 880), plus the rare set (`leave` + `click_purchase`
  = 561 steps), so about 1,441 steps per run. Scrolling is 78% of the pool, which is why the primary metric is macro
  recall.

**Test 2 scoring details:**
- **Sessions that end in `error`:** a pair is dropped if either side errored. The dropped pairs and error counts are
  always reported. **If more than 5% of sessions on either side end in error, the comparison is unusable.** It's
  reported as such and re-run after the cause is fixed. It's never interpreted.
- **Unpaired personas** are listed and counted, never scored and never silently dropped.
- **Go criterion 4** is read literally: at least 2 of 3 neutral edits pass and none fails. An edit with zero
  discordant pairs (identical sessions) counts as a pass, labelled as a pipeline check.
- "Steps to the first step" counts from 1. The price-related actions used in §4d are a fixed pattern on target names
  (`docs/scoring.md`).


### A5 (2026-12-22): Test 1 sample, per-model cost and data handling. Before any model run.

Based on building the real Test 1 sample and fitting the baselines on the **tuning users only** (no model output; no
test-user predictions).

- **`back` joins the rare set.** The sample is at most 20 random steps per test user, plus **every** test-user step
  whose true type is `leave`, `click_purchase` or `back`. Reason: under A4's sample, `back` had 5 true steps but
  carried one sixth of the primary metric. The merge rule (types with fewer than 20 true steps in the **scored
  sample** merge into `other`) is unchanged. The exact counts and the sample's hash are recorded here before the run.
- **Cost per step, for rule 4** ("cheapest eligible"): measured **per model on its own Test 1 run**, as GPU dollars
  per second × the run's wall-clock seconds ÷ steps, with at least 16 calls in flight. The meter's token prices are
  the same for every model, so they can't rank models. If a run averaged fewer than 16 in flight, rule 4 isn't
  applied, and that's reported.
- **Like for like:** Qwen3-8B is a hybrid model that reasons by default. It runs with thinking **off**, like the 30B
  Instruct model. That's verified on the live server during prompt development, before the freeze.
- **Per-step Test 1 result files are derived OPeRA data.** They stay local and aren't committed. Only aggregate
  reports (counts and rates, no user or session ids) are committed.
- **For context, not a test:** on the 10 tuning users, the baselines' macro recall is 20–23% (chance), while
  "always scroll" reaches 82% plain accuracy. This is why macro recall, not accuracy, is the primary metric.
- **Projected cost:** about $4.1–4.4 for the three runs at an 8,000-token page cap, with nothing cached, inside the $5
  allocation.
- **The sample as built (recorded before any model run):** for the 44 test users, 845 uniform steps (some users have
  fewer than 20) and 692 rare steps (249 `leave`, 312 `click_purchase`, 131 `back`), 1,497 steps in total after
  removing overlaps. For the 10 tuning users, 339 steps. Sample hash: `ad5521987c80…` (the full value is in the
  local sample file, which the replay checks on every run and resume).
- **`back` is offered** to the model from a session's second recorded step on (`can_go_back`), since OPeRA doesn't
  record browser history.


### A6 (2026-12-22): fixes from independent reviews of both test paths. Before any model run. Approved by the human (2026-12-22).

Two independent reviews of the code that runs Test 1 and Test 2 found places where the rules above were ambiguous,
or where a rule could not work as written. No model output on test users, and no Test 2 session, existed when these
were written. Each item says whether it **changes** a rule or only **clarifies** one.

Test 1:
- **One greedy prediction per step (clarifies §3).** An invalid reply is not retried and counts as wrong. A request
  that failed in transport (a timeout or a server error) may be re-sent unchanged. A step whose request still fails
  is scored as wrong, not dropped. The share of invalid replies and of re-sent requests is reported per model.
- **A run is scored only when complete (clarifies §3).** Every model and comparison row must have exactly one
  prediction for every step of the sample, from one prompt commit and one sample hash. Otherwise nothing is scored.
- **Search clicks are typed the same way on both sides (changes A4's typing).** A4 types a real shopper's click on a
  search box, a search button or a suggested term as `search`. A model's click on the same kind of element is now
  typed `search` too, by the same function. Before this, such a prediction was typed `click_other` and could never
  match.
- **Cost per step for rule 4 (clarifies A5).** It is GPU dollars per second × the seconds of the **inference
  window** ÷ steps. Building the prompts happens before that window. The budget is still charged for the whole time
  the server is up.
- **The persona comparison (clarifies §3).** The no-persona run must use the picked model, the same prompt commit
  and the same sample. A1's breakdown for users who have a survey is reported as a secondary result.
- **The sample hash now also covers the seed, the split hash and the baseline-fit users.** The sample's steps do
  not change. The new hash is recorded below before the run.

Test 2:
- **The mechanical check is scored on the add-to-cart rate (changes §4b).** Removing Add to cart leaves the option
  selectors and the checkout controls, which also count as a first step (§2), so the first-step rate does not
  change mechanically. The add-to-cart rate does. One-sided, expected down, alpha 0.05, a fixed 100 pairs, outside
  the Holm family, as before. The defects and the neutral edits stay on the first-step rate.
- **Minimum pairs for the noise check (changes §4a).** The null-symmetry check needs at least 270 of its 300 pairs,
  and the determinism check at least 45 of 50. With fewer, the check is "incomplete", which is not a pass.
- **A stage with failed sessions is incomplete (clarifies A4).** It is re-run, not scored. Baseline sessions that
  ended in an error count toward the 5% cutoff of every comparison that would have used them.
- **Each stage records the exact personas it attempted,** in sampled order, and only those are scored. Re-runs use
  the baseline's own personas. The goals file is fixed by hash when the baseline is recorded.
- **Shopper goals were reworded before any Test 2 session.** Two of the ten goals told the shopper to compare
  prices, which would have made the hidden-price defect easier to detect. Goals now say what is wanted only.
- **Every invocation of the runner is logged,** and the report flags any stage that was drawn more than once.
- **Budget:** if the defects are seen early, the worst case is about $11.86, which is over the $11.50 allocation.
  The runner checks cumulative spend before each stage and stops instead of overrunning. A scope cut then follows
  §0's order.

### A7 (2026-12-22): prompt development on the tuning users, serving settings and the freeze. Before any model run on test users.

Everything here used the **10 tuning users only** (339 sampled steps; *OPeRA, research data; prompt development, not
a Test 1 result*). No model has seen a test user's step.

- **The prompt stays as it was (the "control").** The protocol in `docs/prompt-dev.md` was fixed before any call: a
  candidate replaces the control only with a gain of at least 8 points of macro recall and twice the paired standard
  error. Qwen3-30B, control against the combined candidate (`replay`): 21.6% against 18.8% over the five classes with
  at least 20 tuning steps, a difference of -2.8 points (paired SE 2.0). Not eligible. The three single-change
  candidates were not run: the $1.00 allocation did not stretch to them, so they stay untested, not rejected.
- **Stated before the test:** on the tuning users the 30B with the frozen prompt is at chance. Its 21.6% sits among
  the baselines' 20.0% to 24.1% on the same five classes. Its recall by class: `scroll_to` 75.2%, `click_other`
  26.1%, `click_purchase` 6.6%, `leave` 0%, `back` 0%. Test 1 is run as registered regardless.
- **The page cap is in estimated tokens (characters / 4).** Real token counts are about 1.5 times higher: prompts
  reached about 13,000 tokens. The servers' context window was 16,384, and 33 requests in the first pass were refused
  as too long. The window is now 32,768 for both models. The cap, the pages and the prompt did not change. The refused
  steps were re-sent unchanged and answered.
- **Qwen3-8B runs with thinking off,** verified on the live server on both GPU types (the server default equals
  explicit off; no reasoning field, no think text).
- **Qwen3-8B runs on an H100, like the 30B.** On an L40S a 16-step smoke took 52 s with 14 calls in flight; on an H100
  a 32-step smoke took 25 s with 30 in flight. A full comparison of GPUs did not fit the allocation, so this is a
  choice from two smokes, not a measured optimum. Rule 4 uses each model's own measured cost on its Test 1 run.
- **Measured cost, 30B, tuning sample:** 172 s of inference for 339 steps with 31.6 calls in flight, $0.00061 per
  step. Projected Test 1 cost for the three runs: about $3.6, inside the $5.00 allocation.
- **Prompt development spent $0.92 of its $1.00.**
- **The Test 1 sample hash** (A6): `37572b6278fe9ea821c0488d5e511eef7455d11df56a8adf1b3fea4bee743c4a`; 1,497
  test-user steps and 339 tuning-user steps, the same steps as A5 recorded.
- **The freeze** is `docs/frozen_prompt.json`, written by `tools/freeze_prompt.py` at the commit that adds this
  amendment. It covers the files, functions and settings that decide what a model is shown and may answer, on both
  the live-session and the replay path. Test 1 runs refuse to start if anything in it has drifted.
- **Prompt freeze (2026-12-22):** prompt and settings frozen at commit `ad8245cdb0a086b25f4b269274cafe28751a0757`, content hash
  `a1618a083346c40355ed051dfdcd882c488e807bb170f1e1c59a415139a2f902`; `tools/freeze_prompt.py verify` checks it. Test 1's `--prompt-commit` is that commit.
- **Known at the freeze:** free-running shoppers on the mock store still loop on scrolling in half or more of
  sessions (`results/dev/shopper-memory.md`). Test 1 does not use free-running sessions. Any change to the page
  reader or the shopper prompt made to fix that before Test 2 needs a new freeze and a new amendment, and Test 2
  would then run on a different freeze from Test 1.

Before running:
- add the measured cost per step from 2.5, and any scope cut from §0;
- before 5.4's test run, add the frozen prompt and settings commit hash.

### Note on the v1 → v2 changes (for the reviewer's record)

At 400 pairs with about 20% of pairs discordant, the paired standard error is about 2.2 points. TOST at ±3 points
needs 1.645 × SE < 3, which is impossible at that SE. So v1's invariance test could never pass. The margin is now
±5 points, with sample size computed from the measured noise.
