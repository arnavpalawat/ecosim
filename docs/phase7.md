# Phase 7 design: validating the shopper simulator against real people

Status: **DESIGN DRAFT for the owner's review. Nothing here has been built, run or bought.** No code, no model calls,
no contact with any store or service. Everything about outside sources (archives, licences, platform features) is from
memory and marked "to verify". This file is the design input for a later pre-registration, which must be committed
before any real data is looked at. Nothing here is legal advice (section 4).

Grounded in: `docs/plan.md` (Phase 7 outline, "What not to claim"), `docs/PREREGISTRATION.md` (A1 to A5, section 7 to 8),
`docs/session.md`, `docs/logs.md`, `docs/edits.md`, `docs/scoring.md`, `docs/stats.md`, `results/2.1-smoke.md`,
`results/2.5-smoke.md`, `results/5.2-opera-mapping.md`, `results/5.3-opera-pages.md`, and, read-only, the sibling repo
`eeg-peri` (`adtest/`, `docs/ad-test-results.md`).

## 0. Where things stand (why this document is cautious)

- **No pre-registered test has been run.** Test 1 (OPeRA) and Test 2 (mock store) are fixed on paper only.
- **The one behavioural smoke run does not look like a funnel** (`results/2.5-smoke.md`): 10 of 10 sessions hit the
  20-step cap, none left, none added to cart, 173 of 200 actions were scrolls, and a rerun with the same seed at
  temperature 0 was not reproducible. A simulator that never leaves or buys cannot pass Rung 2 as it is.
- **Fixing the plan took five amendments before any model call** (A1 to A5): the user count was 54, not 51; pages were
  about 30k tokens, so a cap was needed (then 4,000 cut 92% of pages, so 8,000); only 53% of recorded clicks resolve to
  an element; the equivalence margin of v1 could never pass; the sample-size formula under-delivers (75 to 77% power);
  the BCa intervals covered 91%, not 95%; `back` carried a sixth of the primary metric on 5 steps. Phase 7 will meet the
  same kind of surprise on real pages. **Budget for at least one amendment round per rung, committed before the data.**
- The simulator is prompting on off-the-shelf Qwen. Everything below is about **that** system. A different model or
  prompt is a different claim and re-enters at the first rung.

## 1. The claim to test

### 1.1 Wording

> **C1.** For a page edit that changes what the page reader shows (a pair A, B of one store page), the simulated crowd's
> predicted **direction** of change in the **first-step rate** matches the direction measured on real paid-traffic
> visitors, more often than chance, more often than three simple baselines, on pairs chosen and frozen before any real
> traffic is bought.

C1 is stated so it can fail: with k pairs, it fails if the simulator is right on too few of them (section 3.2), or if a
baseline does as well. It is **not** a claim about absolute rates, about organic visitors, about sales, or about every
kind of edit (section 6).

A second, weaker claim, reported but never used to decide anything at the pair counts proposed here:

> **C2.** The predicted **size** of the change is informative: across pairs, predicted and measured differences in
> first-step rate (percentage points) are positively related, and the measured differences fall inside the predicted
> interval about as often as the interval says.

### 1.2 The outcomes, on both sides

| Outcome | Simulator | Real page (ethically measurable) | Use |
|---|---|---|---|
| **`first_step`** | `outcome.first_step`: some step had `purchase_intent: true` (`docs/logs.md`) | A click or keyboard choice on a control on the **frozen purchase-intent list** for the page | **Primary** |
| `add_to_cart` | `outcome.add_to_cart` | A click on the add-to-cart control | Secondary. Rare in ad traffic (ad-test results: 2.6% to 17%); its own pre-registration said it needs 749 per arm. Descriptive only. |
| Leave by section | `outcome.section` at `end: "leave"` | The section most in view at the last event before the page is hidden or closed. **An inference**: a closed tab is not a decision to leave. | Exploratory, Rung 2 only |
| Time to first step | Step number (`first_step_at + 1`) | Seconds | Not comparable. Steps are not seconds. Compare rank order only, Rung 2. |
| Reached checkout | `reached_checkout` | Not measured (see 4: nothing past the first click needs to be recorded) | Not used |

**Why `first_step` is primary.** It is the pre-registered Test 2 outcome, it is frequent enough to measure (the ad test
saw 13% to 39% of visitors take one), and the real side can classify it from a click label alone, with no typed text.
`add_to_cart` is too rare for the traffic we can afford. Leave-by-section has no clean real-side meaning.

**One definition, two sides.** The ad test's "first step" included a hero-link click and a compare-table click. The
simulator's purchase-intent list is add to cart, product-option selection and checkout (`docs/edits.md`). These differ.
For Phase 7 the list is written **once per page**, before any run, in the page's facts file, and the same list
classifies simulated actions and real clicks. The role-and-name rule from `docs/opera-mapping.md` section 3 (precision
96.9% and recall 100% against OPeRA labels) is a candidate for the real side, because real stores (Whop, Shopify) do not
have stable ids.

**Both sides count everyone who lands.** Simulated personas all begin on the page; real visitors bounce (44% to 68% in
the ad-test results, if those numbers are real; see 2.3). The denominators differ, which is why Rung 2 exists and why
C1 is about direction, not level.

## 2. Three rungs, cheapest first

The ladder in `docs/plan.md` is rung 0 (mock sense checks), rung 1 (OPeRA), then rungs 2 and 3. Each rung below has a
frozen list, a stopping rule, and a statement of what it cannot show.

### 2.1 Rung 2: do the crowd's totals look like real funnels?

**Question.** On one real page, with no edit, do the simulated crowd's totals resemble what real paid-traffic visitors
do: bounce, first-step rate, add-to-cart rate, where sessions end, order of first steps?

**Needs.** One saved copy of one real page (section 5.1), its facts file and purchase-intent list, the collector
(5.3), about 150 real visitors on one page, and one crowd of 500 personas (about 10,000 steps).

**Cost (planning figures).** Traffic: 150 visitors at $0.09 to $0.26 each is **$14 to $39** (the ad-test results imply
$0.09 per unique visitor in one version of the file and $0.26 in the other; 2.3). Simulation: 10,000 steps at $0.0003 to
$0.00135 per step (`results/2.5-smoke.md`: $0.00064 while the GPU was busy, $0.00135 with cold start) is **$3 to $14**;
real store pages are larger than the mock store's, so plan for up to twice that. Total **about $50 to $100**, plus
engineering (section 5). Duration: about 1 to 2 days of traffic, once everything is built and the owner has agreed.

**What it can show.** Whether the crowd is in the right region: not all sessions ending at the cap, not zero leaves,
first-step rate not off by an order of magnitude, sessions ending in plausible sections. It can find **bugs** (the 2.5
smoke would fail this rung today).

**What it cannot show.** That the crowd predicts the *change* an edit causes. A crowd can match totals and get every
direction wrong, or match no total and still rank edits correctly. Matching totals is also easy to reach by tuning.

**Pass rule (to be fixed in a pre-registration amendment before the real data, shape only here).**
1. Tolerance bands set in advance for each of four totals: first-step rate (for example within a factor of 2 of the real
   rate after accounting for bounce), share of sessions ending at the step cap (at most 20%, as in Test 2's flag),
   leave share, and add-to-cart share.
2. Where sessions end: Spearman correlation between the simulated and real distributions of last section, with a
   bootstrap interval, above a pre-set floor (for example 0.5). Real sections come from the reader's own section ids
   applied to the saved copy, so both sides use the same sections.
3. Reported with intervals, never as a single "match" label.

**Stopping rule.** If a total misses its band by more than a factor of 3, or all sessions hit the cap, **stop**: that
is a simulator defect, to be fixed on a **tuning page** (below), not a result about the real world. Do not proceed to
Rung 3 on a page whose totals you could only match by tuning on that same page.

**Anti-tuning rule for this rung.** Use **two pages**. Tuning is allowed on page T only (prompt, reader cap, persona
mix, bounce model). Then everything is frozen (section 6.1) and the crowd is run once on held-out page H. Rung 2 passes
or fails on H. If H fails, a fix is a new version and a new held-out page.

### 2.2 Rung 3a: retrospective A/B prediction

**Question.** On A/B tests that someone already ran, with both versions recoverable and the real counts known, does the
crowd's predicted direction match the real one?

**What "recoverable" requires (all of these, or the pair is out):**
1. The **actual page** of each variant as served, as saved HTML plus assets that render in our locked-down browser
   (`ecosim/world/browser.py` loads only local files). A screenshot or a text description is not enough: the reader
   needs the DOM.
2. The page differs by a **change visible in the reader's output** (some `changed_ids`, `docs/edits.md`). Purely visual
   edits (colour, image swaps) are invisible to the text reader (README limit). Such pairs are excluded and counted.
3. Per-arm **visitor and outcome counts** for an outcome that maps to `first_step` (or a click on a listed control),
   the dates, the split method, and whether anything else changed during the test.
4. Written **permission** to use the pages and counts, from whoever owns them (4.1).
5. A **frozen outcome file** held by a person other than the one tuning the simulator, sealed until the predictions are
   committed (section 6.1).

**Where such pairs might come from.** Nothing below was checked online for this document. Treat each as a lead.

| Source | What it might offer | Problems |
|---|---|---|
| The owner's own ad test (`eeg-peri/adtest`): seeded copy A and an agent-designed fix B, built pages in `adtest/site/` | A fully recoverable pair (pages, hashed build, tracker) | **One pair only.** B is a large redesign. Results file provenance is unclear (2.3). A first-step definition differs from ours. Counts as 1 pair at most. |
| Partner stores' past tests (the owner's contacts, Whop or Shopify sellers, an agency's archive) | Real tests on real pages, ideally with the owner's raw counts | Often no saved variant HTML (the testing tool served it and the tool is gone; Google Optimize was shut down in 2023 - to verify). Owners remember winners. Need written permission. |
| Public test collections (GoodUI "evidence"; WhichTestWon-style galleries; case studies from testing vendors) - **to verify they exist in a usable form** | Many described tests | Usually screenshots and a headline lift, not the pages or the counts. Publication bias toward winners and big effects. Licences unknown - to verify. The model may have read the write-up (leakage). Probably unusable as pairs; useful only to choose *which kinds* of edit to test. |
| Large open experiment datasets (the Upworthy Research Archive of headline tests; ad/PSA and mobile-game A/B sets on Kaggle; the Open Bandit Dataset) - **to verify names, licences and fit** | Real effects, large n | Not store pages: headlines, ads, game screens. They would test a different system. Not recommended for C1. |
| The Wayback Machine or a crawl of public variants | Variant HTML if both variants were served publicly and archived | Rare, and the counts are missing. Fetching a third party's page is a contact with an external service and needs the owner's approval first. |
| Books and papers on online experiments (Kohavi and colleagues; platform papers) | Worked examples with counts | The pages are not recoverable. |

**Honest expectation:** public sources will yield few or no usable pairs. The realistic supply is a handful of partner
stores. Count first: **if fewer than about 15 recoverable pairs exist, Rung 3a is a pilot, not a test.**

**Cost.** No traffic. Simulation: a pair of 500 personas on a fresh page pair is about 20,000 steps, **$6 to $27, plan
$20**. Fifteen to thirty pairs: **$300 to $600**. The real cost is labour recovering and checking the pages.

**What it can show.** A cheap read on whether direction is above chance and above the baselines, on edits real people
actually tested. It also exercises the whole pipeline (saved page, facts file, intent list, sim, scoring) without
buying anything.

**What it cannot show.** Anything about tests that were never published or never ran, or the simulator's behaviour on
new edits. Selection bias is built in (tests that were saved, remembered and shared). Leakage is possible if the pairs
are public.

**Stopping rule.** Pre-register k (at least 15) and the pair list. Score once. Rule: with k pairs, "above chance" needs
the correct count in the table of 3.2; **below it, no paid traffic is justified** and the decision table (section 7)
applies. Do not add pairs after seeing results.

### 2.3 A caution about the ad test's results file

Reading `eeg-peri` for prior art turned up a problem the owner should resolve before any of its numbers are used,
including here.

1. **Two different versions of the results file exist in git history, 11 minutes apart on 2026-12-13.** The first
   (commit `1862c7e`, 04:56) reports the DeskTangle stores: 48 hours, 127 and 134 ad clicks, CPC $0.079 and $0.075, 112
   and 119 unique visitors, first-step rate 12.5% vs 32.8%. The second (`9e51227`, 05:07) replaces it with "GlowUp
   Fitness" stores: 5 hours, 43 and 47 clicks, CPC $0.233 and $0.213, 38 and 41 visitors, first-step rate 13.2% vs 39.0%.
   Everything differs, including the store. The commit message says "rewrite", with no explanation. I cannot tell from
   the repo which numbers, if either, came from real traffic, and **I do not treat either as measured.** I used them
   only to bound planning ranges (visitor cost $0.09 to $0.26; first-step rate 12% to 39%).
2. **The pre-registered store is DeskTangle Supply** (clip packs, Whop site); the second file is about a different
   store whose sections (plans, features, testimonials) do not match the pre-registration. The pre-registration gives
   a budget of $50 to $100; the file shows $10 per store ($20 total).
3. **The pre-registration says its verdicts need at least 199 visitors per arm** (first-step test) and that fewer gives
   "inconclusive", and it forbids rounding up. Both versions have 38 to 41 or 112 to 119 per arm and report deltas like
   "+220%" with no interval, no p-value and no verdict. Computing it myself for the second version: 5 of 38 vs 16 of
   41, Fisher exact two-sided p = 0.011; add to cart 1 of 38 vs 7 of 41, p = 0.058. That is suggestive, below the
   pre-registered minimum n, and labelled by the pre-registration's own rules as inconclusive.
4. The file reports metrics the pre-registration does not define as such ("Engaged: scroll above 50%", "CTA clicks"),
   and nothing in it records the pre-registration hash, the site build id, the data export or the analyser output
   (`analyze.py` is supposed to write these).
5. **Consent.** The README says it shows "a notice, not a consent banner", relying on a US-only audience, and honours
   GPC and DNT only. That is notice-and-opt-out, not consent-before-collection. Phase 7 sets a stricter bar (section 4).
6. The assignment was by ad, not a randomised split, as the pre-registration admits (its section 9).

**What this teaches about Phase 7:** the same discipline that makes ecosim's pre-registration credible has to cover
the real side too. The results file must be generated by a script from an exported data file, carry the commit and
the data's hash, and never be rewritten by hand after the fact.

## 3. Design of the prospective test (Rung 3b)

### 3.1 What it is

For each of k pairs of one page, **before any visitor is bought**:
1. The pair (page A, page B), the outcome definition, the intent list, the baselines' predictions and the simulator's
   prediction are committed. The commit hash is the pre-registration. The prediction for each pair is the **sign of the
   simulated first-step-rate difference (B minus A)**, from a crowd of 500 persona pairs (shared seeds, as in Test 2),
   plus the interval for the difference.
2. Then real visitors are bought for A and B, **concurrently**, same creative, same targeting, same hours.
3. Then the real data is exported once, scored by the committed script, and a report written with the commit hash.

**Assignment.** Randomise visitors across A and B. The ad test assigned **by ad** (two ads, two sites), and its own
pre-registration says that is not a randomised split. If the ad platform offers a randomised audience split of one
creative across two landing pages, use it (to verify for Whop Ads and others); otherwise a server-side 50/50 split on
one entry URL, which needs the owner's hosting. Include **one A/A pair** (the same page twice) in the batch: it checks
the split and the collector, and it is a real-world analogue of the Test 2 null-symmetry check.

**Pair choice.** The pairs must be chosen **without using the simulator's output**, by someone who does not tune the
simulator, from edits expected to move the first-step rate by at least 10 to 15 points (a missing price, a vague call
to action, pricing below the fold, a clearer option picker; the kinds in `docs/edits.md`) and from at least 3 different
stores or page types. Both variants must be acceptable to a real customer (section 4.6). Each pair must change the
reader's output (some `changed_ids`), or it is excluded.

### 3.2 How many pairs, and what the number can say

Let k be the number of pairs and p the simulator's chance of calling a pair's direction correctly. **Primary test:**
a one-sided exact binomial against 0.5 (`stats.binomial_test(c, k, "greater")`, alpha 0.05). If the real direction is
itself noisy, the observed hit rate is closer to 0.5 than p, so the pair sizes below are optimistic.

The table gives the smallest correct count c that beats a coin at alpha 0.05, its exact p-value, and the **power**:
the chance the test passes if the simulator's true hit rate is p (binomial tails, computed for this design).

| k pairs | c needed | p-value at c | power if p=0.6 | p=0.7 | p=0.8 | p=0.9 |
|---|---|---|---|---|---|---|
| 6 | 6 of 6 | 0.016 | 0.05 | 0.12 | 0.26 | 0.53 |
| 8 | 7 | 0.035 | 0.11 | 0.26 | 0.50 | 0.81 |
| 10 | 9 | 0.011 | 0.05 | 0.15 | 0.38 | 0.74 |
| **12** | **10** | **0.019** | 0.08 | 0.25 | **0.56** | **0.89** |
| 15 | 12 | 0.018 | 0.09 | 0.30 | 0.65 | 0.94 |
| 20 | 15 | 0.021 | 0.13 | 0.42 | 0.80 | 0.99 |
| 25 | 18 | 0.022 | 0.15 | 0.51 | 0.89 | 1.00 |
| 30 | 20 | 0.049 | 0.29 | 0.73 | 0.97 | 1.00 |

Read it plainly:
- **Twelve pairs can only show a very good simulator.** At a true hit rate of 0.8 the test misses it 44% of the time.
  At 0.7 it misses it 75% of the time. A pass at 10 of 12 is real evidence; a miss at 8 or 9 of 12 means "unknown".
- Twenty pairs is the first size where a true 0.8 simulator passes four times in five.
- Sizes like 12 are non-monotone in c (10 pairs needs 9, which is harder than 8 pairs needing 7), so pick k from the
  table, not by feel.
- **Beating a baseline is a harder question than beating a coin.** The comparison is paired on the same pairs
  (an exact test on the pairs where exactly one predictor is right, as in `mcnemar_exact`). If the simulator's hit rate
  is 0.85, a heuristic's 0.65, and they disagree on about 30% of pairs, then
  `n_for_mcnemar_power(0.30, 0.20)` (the library's formula, plus its 10% inflation from `docs/stats.md`) gives about
  45 to 50 pairs. **Twelve pairs cannot show the simulator beats a decent checklist; 50 would.** Fifty pairs of fresh
  traffic is not affordable (3.4), which is why Rung 3a, where pairs cost simulation money only, matters.
- **Sequential looks.** Use the library's convention (alpha divided by the number of looks, strict, `docs/stats.md`
  choice 4): two looks, at 12 and at 20 pairs, each at 0.025. At 0.025 the cutoffs stay 10 of 12 and 15 of 20 (p 0.019
  and 0.021). A second look is allowed only if it was written in the pre-registration, and the extra 8 pairs were
  chosen and frozen before the first look.
- Report the hit rate with an exact (Clopper-Pearson) interval. With 12 pairs, 10 correct is 0.83 with an interval of
  roughly 0.52 to 0.98: wide, and said so.

### 3.3 Visitors per test

The direction on the real side must be right almost always, or the real noise masks the simulator. Let the real effect
be d points on a base first-step rate of about 15% (the ad-test numbers range from 12% to 39%; ad traffic bounces a lot).
Per-arm visitors n:

| True real effect | n per arm for 80% power of a two-sided test (alpha 0.05) | Chance the real point estimate has the right sign at n = 100 per arm |
|---|---|---|
| 5 points (15% to 20%) | about 900 | 0.82 |
| 10 points (15% to 25%) | about 250 (10% to 20%: 199, the ad test's own number) | 0.96 |
| 15 points (15% to 30%) | about 120 | 0.995 |
| 25 points (15% to 40%) | about 49 | 1.00 |

**Choice: 100 visitors per arm per pair.** It gets the sign right 96% of the time at a 10-point effect and 99% at 15,
but it is **not** enough to show a significant effect on each pair, and the design does not need that: C1 scores
direction across pairs. This trade-off is the main lever: more visitors per pair buys little once the sign is almost
always right, while more pairs buy power (section 3.2). A fixed traffic budget B at c dollars a visitor gives
k = B / (2 n c) pairs, so **halving n doubles k**. Do not go below about 70 per arm (sign right about 92% to 98% at
10 to 15 points) or above 120.

Two limits to report, not hide:
- **Pairs whose true effect is near zero cannot be scored** (the real sign is a coin flip). Expect some. The primary
  analysis uses all pairs. A pre-declared secondary analysis uses only "decisive" pairs (two-sided Fisher p below 0.10 on
  the real side). Decisive pairs are chosen by real data only, not by the simulator, so this does not bias the comparison.
- The measured effect is for **paid-traffic first visits** over the test window, not for organic or returning visitors.

### 3.4 Baselines the simulator must beat

All baselines predict for the same pairs, are written down in the same pre-registration commit, and are scored the same
way (direction, with ties and abstentions counted as wrong).

| Baseline | What it does | Cost |
|---|---|---|
| **B-null: always predict no difference** | Never calls a direction. Counts as wrong on every pair with a real direction. | Free. Its role is to forbid hedging: the simulator may not abstain. The A/A pair and the false-alarm checks keep it honest from the other side. |
| **B-judge: one LLM asked "which page is better?"** | The same reader text of A and B, in both orders (to cancel order bias), at least 3 samples per order, majority vote; the picked model and the strongest available model, both. | Under $5 in total |
| **B-checklist: a plain heuristic** | A fixed list written before seeing the pairs (price visible near the top; call to action names the action; options reachable without scrolling; no jargon; trust items visible; fewer distractions near the buy button). The page with more ticks wins; ties wrong. | Free; about two hours of work |
| (optional) B-size: the larger edit wins | The edit touching more changed ids wins | Free |

The checklist author must **not** be the person tuning the simulator, and the list is frozen by commit hash.

### 3.5 What counts as failure

Pre-registered for k = 12 (adjust per the table if k changes):
- **Pass:** at least 10 of 12 correct **and** at least as many correct as the best baseline.
- **Inconclusive:** 8 or 9 correct (p 0.19 and 0.073), or 10 or more but behind a baseline. Allowed: one extension
  to 20 pairs, only if pre-registered (3.2).
- **Fail:** 7 or fewer correct, **or** behind B-judge or B-checklist by 2 or more pairs, **or** the A/A pair shows a
  difference with p below 0.01 (the split or the collector is broken, so nothing is interpreted), **or** any
  pre-registered kill condition (4.9).
- **The simulator's own run-to-run noise** counts: run each pair twice with different seeds. If the two runs disagree in
  sign, the call is "unstable", which counts as wrong (`results/2.5-smoke.md` found temperature-0 reruns differ).

**Failure is a result.** A fail is reported with the same prominence as a pass, and the README's "what has not been
shown" lines stay.

### 3.6 Rough budget (planning figures; replace with measured values)

| Item | Smallest informative test (12 pairs + 1 A/A, 100 per arm) | Larger (20 pairs + 1 A/A) |
|---|---|---|
| Real visitors | 13 x 200 = 2,600 | 21 x 200 = 4,200 |
| Traffic at $0.09 to $0.26 per visitor | **$234 to $676** | $378 to $1,092 |
| Simulation, 20,000 steps per pair at about $20 | $240 (12 pairs) | $400 |
| Baselines (LLM judge, repeats, reruns) | under $20 | under $30 |
| Rung 2 beforehand (section 2.1) | $50 to $100 | same |
| **Total cash** | **about $550 to $1,050** | about $900 to $1,600 |
| Time | 2 to 4 weeks, mostly agreements and building | 4 to 6 weeks |

Traffic speed: the second version of the ad results shows about 40 visitors for $10 over 5 hours. 200 visitors per
test is about $25 to $50, which is one to two days per pair if pairs run in parallel. Hosting and the collector add a
small monthly cost. **Not included:** the owner's time, legal advice, and engineering (section 5).

## 4. Data collection ethics and law: hard requirements

**This section is a design input, not legal advice.** Rules differ by country, state and age of visitor (for example
the EU's ePrivacy and GDPR, the UK's PECR, US state privacy laws, children's-privacy laws) and by ad and store platform
terms. **The owner should get proper advice, for every country where visitors may be located, before any data is
collected.** Where this section says "must", it means it is a requirement of the project's design; it does not say the
rule is sufficient in any jurisdiction.

### 4.1 Permission

- **E1. Written agreement from the store's owner for every store**, before any page is saved, any variant is built or
  any visitor is sent. It names the pages, the variants, the collector, the dates, who pays for traffic, who sees the
  data, retention (E5), and the right to stop at any moment.
- **E2. Never a live store without E1.** `AGENTS.md`: "No writes to live stores." That stays. The simulator reads
  **local copies only**. Variants run on pages the owner (not ecosim) deploys. Ecosim never edits a live page.
- **E3. Saving a page copy** is done by the owner, or by us with E1 in hand, outside the simulator (the simulator's
  browser must never reach the network). Respect the store's terms of service and any robots rules. Never save or
  simulate a third party's store without its permission.

### 4.2 Consent and opt-outs

- **E4. Consent before any collection.** No event, no identifier, no beacon leaves the visitor's browser until the
  visitor has made an explicit, affirmative choice. Declining (or no choice) means **zero** events and the page works
  the same. Nothing pre-ticked. "Decline" is as easy and as visible as "accept". This is stricter than the ad test, which
  used a notice and an opt-out (2.3, item 5). Whether a notice is ever enough is for the owner's legal advice, not a
  default.
- **E4a. Global Privacy Control and Do Not Track are treated as a refusal.** No consent prompt is shown, nothing is
  recorded (the ad test does the same).
- **E4b. Automated browsers** (webdriver) record nothing.
- **E4c. Consent changes the sample.** Record only, in aggregate and with no identifier, how many page loads and how
  many consents each arm saw (whether even that count needs a basis is a question for the advice). Compare consent rates
  between arms. A large difference is itself a finding and a threat to C1 (6.8).

### 4.3 What is collected

- **E5. Minimum data.** Allowed: a random per-visit id, the variant, event kinds from a fixed list (click on a labelled
  control, section entered and left, scroll depth bucket), timestamps rounded to a second, a viewport size bucket,
  device class (desktop, phone), the campaign label. A control's **own visible label** may be recorded ("Add to cart");
  nothing typed.
- **E5a. Never collected:** names, emails, IP addresses (not stored, not hashed), raw user-agent strings, ad click ids,
  cookies that persist across visits, fingerprints, third-party requests, anything typed, any value in any form field,
  search-box text, cart contents, the page URL's query string.
- **E5b. No session replay.** Not even with masking. The ad test recorded rrweb replays with form fields masked; this
  project does not need replays, and a replay is the easiest way to leak a typed value. Pointer and scroll traces are
  also off by default: Phase 7's mapping to actions (5.4) needs only clicks and section dwell. A trace is added only if a
  later pre-registered need and the owner's advice say so.
- **E5c.** Record data for the **test's purpose only**. Not used for ad targeting, profiling or training a model that
  ships (OPeRA's rule, extended).

### 4.4 Retention

- **E6. Raw events are deleted at the first of: 30 days after collection, or 7 days after the final analysis**, with a
  deletion log. (The ad test promised 90 days; shorter is better and can always be relaxed with advice.)
- **E6a.** Only aggregates (counts and rates, no ids) are copied into `results/`. Raw exports stay in the ignored
  `data/` folder, never committed (the same rule as OPeRA, A5).
- **E6b.** Collection has a **hard off switch** that takes effect in seconds, a cap per day and in total, and is **off
  until switched on** (reimplement these ideas; section 5.3).

### 4.5 What the notice must say

Plain language, shown before any collection, in the visitor's language, with a link to a fuller page:
1. Who runs the study and the store's owner, with a contact address.
2. That the page is part of a test of two page designs and the visitor may see either.
3. What is recorded, in a short list (clicks on buttons and links, which parts of the page were on screen, scroll depth,
   device type), and what is **not** (typing, personal details, IP address).
4. Why (to find out which page design works better; not advertising or profiling).
5. How long data is kept and when it is deleted (E6), and who can see it.
6. That choosing "no" costs nothing and changes nothing on the page, and that GPC or DNT is honoured.
7. How to withdraw or ask for deletion, if an id exists to match (with a random per-visit id and no cookie, usually it
   cannot be matched; say so honestly).
8. No claim that the page is a real shop if it is a preview (4.6).

### 4.6 What may be tested on real people

- **E7. No dark patterns in any variant**, on real pages as in the simulator. The edit guard
  (`ecosim/world/variants.py`) applies in spirit and in code to every variant before it is shown: no hidden text, no text
  aimed at agents, no invented facts or numbers, no urgency or scarcity wording, no fake reviews, ratings or discounts,
  no misleading price or shipping information. Run `check_edit` on every variant that is expressible as an edit, and
  record any real-store variant that cannot be checked that way, with a manual check by a second person.
- **E7a. Both variants must be acceptable to a real customer.** The simulator's defect suite (hide the price, vague
  call to action) is for the mock store. On real visitors a "hidden price" variant costs real people time or sales. So
  pair choice prefers two plausible designs (3.1), mild defects only when the owner agrees and the cost is small, and
  the **preview-page approach** of the ad test (nothing can be bought, ad copy says "preview") only with honest ad copy,
  since sending paid visitors to a page where nothing can be bought wastes their time and may breach an ad platform's
  rules (to verify). Never use deceptive copy to get the click.
- **E7b. Real orders are honoured** on any store that sells.
- **E8. Audience.** Adults only (exclude targeting of minors), one country or region the owner has advice for (the ad
  test used the US only), no sensitive categories.

### 4.7 Governance

- **E9. Kill conditions**, written before launch: a complaint, a bug that records something outside E5, a cap hit, the
  owner's request, an ad-platform warning. Any one stops collection, and the data so far is reported as incomplete.
- **E10. No secrets in code, commits or logs** (`AGENTS.md`). The collector key lives in an environment variable.
- **E11. Pre-registration by commit hash**: nothing is bought until the commit exists (3.1) and the owner has read it.

## 5. What must be built, mapped to what exists

Everything below is **new work**, outside any single existing micro-phase's scope. The plan's Phase 7 line (7.1 to 7.4)
needs to be split into micro-phases with their own contracts, and each needs the owner's go-ahead (a stay-in-lane
flag): 5.3 especially, because it is a deployed service.

### 5.1 Reading a real store page safely

- **Today.** `ecosim/world/browser.py` loads only local files: every non-local request is aborted, WebSockets refused,
  a dead proxy blocks everything not allow-listed, and the mock store is served from `stores/<name>/` by a local
  server. The simulator never needs the internet and must not be given it.
- **Needed.** A **saved local copy** of the real page as a new store directory (`stores/<partner>-<page>/`), made
  **outside** the simulator by the owner or with E1. The copy must be inspected before use: third-party scripts removed
  (as the ad test did), no personal data or cookies in it, lazy-loaded content present, and a **fidelity check** that
  its visible text equals the live page's (a reimplementation of the idea behind the ad test's `verify_deployed.py`),
  confirmed by the owner by eye.
- **Hash everything.** Page copy hash goes in the facts file and the pre-registration, like the edit suite's manifest
  (`edits/manifest.json`).
- **Limits already known.** Real pages are much longer than the mock store's 200 to 600 tokens; OPeRA pages hit the
  4,000-token cap in 91.7% of steps (`results/5.3-opera-pages.md`). A real store page may do the same. Measure
  the share of the page cut by the cap **before** Rung 2, and prefer short landing pages, or the shopper never sees
  what the edit changed. The `exposed` flag (`docs/logs.md`) marks whether the edit was in view.

### 5.2 A facts file and a purchase-intent list for a real page

- **Today.** `stores/tamsin-hollow/facts.json` has `schema_version`, `store`, `pages`, `policies`, `products`,
  `purchase_intent` (name, kind, selector, pages). The edit guard checks numbers against it.
- **Needed.** The same file for the real page, **written from the owner's catalog, not from the page**, plus the
  purchase-intent entries chosen with the owner **before** any run, in the pre-registration. Selectors on real
  platforms may be unstable; a role-and-name rule (5.4) is the fallback. The same list drives (a) the simulator's
  `purchase_intent` flag and (b) the real collector's classification of clicks, so the two sides cannot drift apart.

### 5.3 The collector (reimplemented from ideas, not copied)

**Do not copy files from `eeg-peri` without the owner's say-so.** The two repos have different licences and owners'
intent; ecosim's package has no runtime dependencies and `AGENTS.md` bars copying others' code. What can be
**reimplemented** from the ideas in `adtest/collector.py`, `site/tracker.js` and the README:

| Idea in the prior art | Reimplementation here |
|---|---|
| **Collection is off until switched on**, with a kill switch read every few seconds | Same, plus the E4 consent gate in front of it |
| **GPC and DNT = record nothing**, automated browsers record nothing | Same |
| **Strict server-side validation**: fixed schema, plausible values, increasing sequence, same-origin check, signed per-page-view token | Same; reject anything outside the E5 list, so even a buggy tracker cannot send a typed value |
| **Caps**: per day, per visit, total storage; caps survive restarts | Same |
| **Pseudonymous random id**, no IP stored, user agent reduced to a family and dropped | Same, but no cross-visit cookie |
| **Rate limit per salted IP hash in memory only** | Same, to resist bots; never written down |
| **Visible notice** | Replaced by the E4 consent prompt |
| **Replay, pointer trace** | **Left out** (E5b) |
| **Analysis refuses to run unless the pre-registration hash matches and was posted first** | Same: the scorer takes the prediction commit hash and refuses a mismatch |
| **Export to JSONL, an analysis script, a generated report** | Same, so the report is never hand-written (2.3) |

What its pre-registration and results teach about **feasible sizes and costs** is in sections 3.3 and 3.6: the ad test
saw about 40 visitors for $10 in one file version and about 110 in the other, with 44% to 68% bouncing; its own
minimum n was 199 per arm and it did not reach it. A $20 test is a **pilot**, not a result.

**Where it runs** is an open question (section 9): a hosted service is a deployment with a bill and an attack surface,
and **nothing is deployed in this phase**. The lowest-risk first step needs no new collector: use the **store platform's
or ad platform's own aggregate reports** (clicks, add-to-cart events by variant) as the real-side outcome, which
requires only the owner's agreement. This limits the real outcome to what the platform reports and cannot give section
dwell, so Rung 2's "where people leave" waits for the collector.

### 5.4 Real events to the action vocabulary

The simulator speaks eight actions (`click`, `select_option`, `set_quantity`, `search`, `scroll_to`, `back`, `read`,
`leave`; `docs/actions.md`) and nine metric types. OPeRA taught how hard the mapping is: **only six types could be
determined on both sides** (A4: `scroll_to`, `click_other`, `search`, `click_purchase`, `leave`, `back`; option and
quantity merge into `click_other`, `read` never occurs), 87.2% of recorded rows mapped, and only 53% of clicks resolved to
an element because the page's markup does not name what was clicked (`results/5.2-opera-mapping.md`,
`results/5.3-opera-pages.md`). Phase 7's real side is **narrower on purpose**:

| Real event (consented, E5 only) | Becomes | Note |
|---|---|---|
| Click on a labelled control | `click`; `click_purchase` if the label passes the intent rule | The label is the control's own text. No typed text. |
| Section enters and leaves view | the shopper's "section in focus" at that moment | The same definition as `section_in_focus` (`docs/logs.md`): most visible area, ignoring header, nav and footer. |
| Scroll depth bucket | `scroll_to` only as a coarse marker | Not one-to-one: the shopper scrolls by choice of section; a person scrolls continuously. |
| Page hidden or closed | `leave`, **flagged as inferred** | There is no leave event. |
| Typing or search | **not recorded** (E5a) | `search`, `set_quantity` and `select_option` values are not collected, so these action types are unobservable on the real side and are excluded from every comparison, as OPeRA's `read` was. |

The mapping is **frozen and documented before** Rung 2 data, with coverage reported (the share of real events mapped,
the share of clicks resolved), as for OPeRA (A1, A4). Unmappable events are counted, never silently dropped.

### 5.5 A log format the scorer can compare

- **Today.** One JSONL line per session (`docs/logs.md`, `schema_version "1.0"`), written only by
  `episode_logger`, validated by `validate_record`, which requires each step to carry a `state` object (stage, beliefs,
  doubts, intention). The scorer (`docs/scoring.md`) pairs sessions by `(persona_id, seed)` and uses **paired exact
  McNemar**.
- **Gaps.** (a) Real visitors have no persona, no mental state, no model, no prompt commit. (b) A and B real
  visitors are **different people**, so the real side needs an **unpaired** two-proportion test, which `stats.py` does
  not have (the ad test used Fisher exact and a Newcombe interval; both would be reimplemented). (c) The scorer's
  pairing key has no meaning for real data.
- **Proposal.** Keep the outcome fields identical so `funnel` and `outcome_value` read both sides
  (`first_step`, `add_to_cart`, `end`, `section`). A small converter writes a real visit as a record with
  `persona: null`, `model: "human"`, `prompt_commit: "n/a"`, the empty "explore" state the logger already uses for a
  failed step, and a new field marking `source: "real"` (an **additive change to schema 1.0**, so it needs the owner and
  the 2.4 contract holder to agree; I did not verify that `validate_record` would accept it unchanged). Real records
  stay aggregate-first: store counts per arm, not one line per visitor, unless a later need and E5 permit per-visit
  records. A new scorer module compares the **simulated paired** result with the **real unpaired** result on the same
  pair. Nothing in `docs/scoring.md` changes.

### 5.6 Also needed

- A **prediction-freezing tool**: writes the per-pair prediction, the baselines' predictions and all frozen settings into
  one file, and prints its hash for the commit (the ad test's `predict.py` plus `predictions.sha256` pattern).
- A **seed and variance report**: the 2.5 smoke showed reruns differ at temperature 0, so every prediction stores
  both reruns.
- A **bounce model** or rule for the simulated crowd (real visitors bounce; the persona sampler today does not),
  decided on page T during Rung 2 and frozen.

## 6. Risks, and how each is handled

**6.1 Tuning until it matches (Goodhart).** The biggest risk: if the simulator, prompt, persona mix or reader is changed
after seeing a real result, the match is meaningless. **Handling:**
- Frozen before each rung, by commit hash in a dated amendment, as `docs/PREREGISTRATION.md` does: the model id and
  server, the prompt commit, the reader commit and cap, the persona sampler and count, the seeds, the temperature, the
  purchase-intent list and the saved page hashes, the outcome definitions and the scoring code, the baselines and their
  frozen lists, the analysis plan and thresholds.
- **Tuning set vs test set.** Tuning allowed only on page T (Rung 2) and on a separate set of tuning pairs. Test pairs
  are not looked at. Real outcomes are **sealed** (held by a person other than the tuner) until the predictions are
  committed.
- After a rung's real outcomes are seen, the pairs are **burned**: a changed simulator is a new version and needs new
  pairs. Nobody re-runs "with a small fix".
- Report every pair, every pre-registered analysis and every deviation. Count the changes made between rungs.

**6.2 Tiny samples.** k = 12 can show only a good simulator (3.2). Exact intervals, no p-hacking, one pre-registered
extension. **No claim about size (C2) at this scale.** Also, 100 visitors per arm gives noisy rates; the claim never
rests on one pair.

**6.3 Ad-traffic visitors are not organic visitors.** They are first-time, lower-intent (bounce 44% to 68% in the
ad-test results), and filtered by the ad's creative and targeting; and A and B ad delivery may differ if assignment is
by ad. **Handling:** randomise if the platform allows it (3.1); same creative, same hours; record the campaign
label; state the claim as "paid-traffic visitors landing on the page". A claim about organic customers needs a later
rung that this document does not design.

**6.4 Novelty and timing effects.** A short window (5 hours in the ad test) captures one time of day and one traffic
mix, and a new design may draw curiosity clicks. **Handling:** run both arms concurrently over at least two days, cover
weekday and weekend where the budget allows, and call the result a first-visit effect. The simulator has no novelty, so
a persistent bias in one direction should show up across pairs.

**6.5 Store owners' incentives.** Owners want a win, and the project's author wants one too. Risks: choosing pairs after
seeing sim predictions, stopping a test when it looks good, editing a page mid-test, remembering winners (3a), or being
told the prediction. **Handling:** pairs chosen before predictions; the owner does not see the prediction before the
data closes; the stopping rule is the budget or the date, not the result (the ad test's rule: "Stop at the budget, not
at a good result"); any change to a live variant mid-test is a deviation that voids the pair; all pairs reported, with
the owner's agreement to that in E1; the real data export done by a third party where possible.

**6.6 The cost of being wrong.**
- **False positive** (we say the simulator works and it does not): store owners use it to choose edits, and ship worse
  pages on the strength of a false check, or skip real tests they should have run. Real customers bear it. **Handling:**
  alpha 0.05 with a fixed k, a beaten-baseline requirement, language limited to "screening aid, not a replacement for
  a real test" (plan 7.4 keeps a real-traffic confirm step), and the README's list of what has not been shown stays
  visible.
- **False negative** (we say it does not work and it would have): a useful tool is dropped, and money has been spent.
  Cheaper to bear, so it justifies a low pass bar only for the **decision to continue** (section 7), not for the claim.
- **Wrong direction on a given edit**: the owner ships a harmful edit. That is why a simulated "winner" is never shipped
  without a real-traffic confirm, and the cost of that confirm is the budget line in 3.6 repeated per edit.

**6.7 Selection and leakage in Rung 3a.** Public tests are survivors, and the model may have read them. **Handling:**
prefer private partner tests; treat any public pair as exposed and report it separately; rely on 3b for the headline.

**6.8 Consent changes who is measured.** If one variant gets a different consent rate, the measured rates are for
different groups. **Handling:** record consent rates per arm (4.2), compare, and mark any pair with a large gap
(pre-set, for example more than 10 points) as unscorable.

**6.9 Invisible edits and page length.** The text reader cannot see colour or imagery, and long pages are cut by the cap.
**Handling:** include only pairs whose `changed_ids` is non-empty, report the share excluded, measure the cap's cut on
every saved page (5.1), report `exposed`.

**6.10 A broken simulator wastes the money.** The 2.5 smoke showed every session hitting the cap. **Handling:** Rung 2
comes first for exactly this reason, and the decision table (section 7) keeps real traffic off an unfixed simulator.

**6.11 Real-side bots and noise.** Paid traffic includes bots and accidental clicks. **Handling:** automated browsers
excluded (E4b), rate limits, A/A pair, sensitivity analysis dropping suspicious visits (the ad test's idea).

## 7. A decision table for the owner

"Test 1" and "Test 2" are the pre-registered OPeRA and mock-store tests, not yet run.

| After Tests 1 and 2 | Meaning | Then |
|---|---|---|
| Test 2 meets all five go criteria **and** Test 1 finds a usable model (beats B1 and B3 on macro recall) | The simulator is sensible and imitates real steps better than trivial baselines | **Start Phase 7 with the smallest first step (below)**, and look for Rung 3a pairs in parallel (no traffic) |
| Test 2 meets all five go criteria, Test 1 finds **no usable model** | Sensible on a mock store, not better than baselines on real steps | **Rung 3a only** (no paid traffic), with small k. Consider Phase 6 (LoRA). No Rung 3b |
| 4a null symmetry or the mechanical check fails | The plumbing or the model backend is unreliable | **Fix the simulator first** (infrastructure), re-run Phase 4 under a new amendment. No Phase 7 |
| Behavioural defects fail ("hide the price" fails), or an invariance edit fails | The crowd does not react to real defects or reacts to meaningless edits | **Fix the simulator first** (prompt, reader, persona mix), new pre-registration, re-run Test 2. No Phase 7 |
| The step-cap warning triggers (as in the 2.5 smoke, 10 of 10) and is not explained | Sessions never end the way funnels do | **Fix first.** Rung 2 would fail by construction |
| Several of the above, or Test 1 cannot run | The approach is not working in its current form | **Stop** and reconsider the design (reader, model, or whether a text-based shopper is the right tool) before spending on real people |

After the rungs:

| Result | Then |
|---|---|
| Rung 2 fails on page H | Fix on a new tuning page, a new held-out page. No 3b |
| Rung 2 passes, Rung 3a above chance and not behind the baselines | Proceed to 3b |
| Rung 2 passes, Rung 3a at or below chance, or behind a baseline | **Stop and fix** or stop. Do not buy traffic |
| 3b pass (10 of 12, at least as good as the best baseline) | Evidence that the simulator calls direction better than chance on large edits. **Start 7.4** as a screening aid, with a real-traffic confirm for every edit, and keep running 3b-style checks as the tool changes |
| 3b inconclusive (8 or 9 of 12) | One pre-registered extension to 20 pairs, or park Phase 7. No claim |
| 3b fail | **Stop Phase 7.** Report it with the same prominence as a pass. Decide whether to rework the simulator or end the project |

### The smallest first step

**Rung 2 on one real page, using aggregates from the store platform and the ad platform only (no new collector, nothing
deployed).**

- Owner's written agreement (E1), a saved copy of one landing page, its facts file and intent list, a 150-visitor paid
  test of the **unedited** page, and one 500-persona crowd on the saved copy.
- **Cost:** about **$50 to $100** in cash, plus the engineering of 5.1 and 5.2, and the pre-registration amendment.
- **Duration:** about **one week** after agreements are in place, mostly preparation; the traffic itself is one or two
  days.
- **What it tells you:** whether the crowd's totals are in the right region (first-step rate, cap share, leave share)
  with no edit and no risk to buyers. If it fails, you have learned where the simulator is broken for under $100,
  before any real A/B test.

This gives real evidence but **not** evidence about C1. It is the cheapest step that can still stop the project.

## 8. What this phase does not claim

- It cannot show that edits **improve sales**. Nothing here measures sales.
- It does not extend to **organic or returning** visitors, mobile layouts the reader cannot see, or purely visual
  changes.
- A pass is evidence for the **tested system version** on the **edit types in the pairs**, not for the idea of simulated
  shoppers in general.
- Nothing before a passed Rung 3b supports the sentence "the simulator predicts real A/B outcomes" (plan: "What not to
  claim").

## 9. Open questions for the owner

1. **Which stores or pages** may we use, and are any of them already running A/B tests whose variants and counts exist?
2. **Who signs for each store** (E1), and may the data and the prediction be shared with the owner only after the test
   closes?
3. **Budget ceiling:** is about $100 for Rung 2 and about $1,000 in total for a 12-pair Rung 3b acceptable, and who pays
   for traffic?
4. **What would a "win" be used for:** internal screening of edits, a public claim, or selling to store owners? (This
   decides how strict the claim wording and the pass bar must be.)
5. **Which country and audience** will the traffic target, and who will get legal advice for it before anything is
   collected?
6. **Where may a collector run** (you host, the owner hosts, or we use only the platforms' own aggregate reports for the
   first step)?
7. **May ad traffic be split randomly** across two landing pages on the ad platform you would use, or must we use a
   server-side split?
8. **Which is the real ad-test result file** (DeskTangle or GlowUp), where are the exported data and the posted hash, and
   was a pre-registration hash posted before traffic (2.3)?
9. **May I reimplement the collector's ideas here** (not copy files), and who owns it afterwards?
10. **Do you accept stopping** if Rung 2 or Rung 3a fails, with the result reported as prominently as a pass?

Branch: `docs/phase7-design`. No code, tests, model calls or network access were used to produce this document.
