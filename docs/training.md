# Phase 6 training data (micro-phase 6.1, speculative)

**RESEARCH ONLY.** Everything here is built from OPeRA (CC BY 4.0, research purposes only). Any model trained on it is
research-only and can never ship (plan Phase 6 banner; `AGENTS.md` hard rules). Never commit OPeRA data, excerpts or
anything derived from it. This file holds rules and aggregate counts only.

Phase 6 happens only if Test 1 shows that prompting alone is not good enough. The builder (`ecosim/train/data.py`) does
not depend on that result, so it is prepared now. **No model call, no GPU, no training has been done.** Nothing below
starts until the human decides (section 4).

## 1. The design problem: who do we train on?

Test 1's 44 test users are held out for Test 1 and any later evaluation. That leaves 10 tuning users. Counts below are
mapped steps (the pre-registered mapping, 5.2) for the 54 users; "kept" is what the builder writes (section 3).
Counts for the 10 tuning users were measured. Counts for other user sets are **extrapolated** from the tuning users'
keep rates (10 users; treat as rough: +/-25%).

| Type | tuning (10 users) | test (44) | all 54 |
|---|---:|---:|---:|
| scroll_to | 2,330 | 16,887 | 19,217 |
| click_other | 547 | 3,376 | 3,923 |
| search | 154 | 610 | 764 |
| click_purchase | 76 | 312 | 388 |
| leave | 57 | 249 | 306 |
| back | 20 | 131 | 151 |
| **all** | **3,184** | **21,565** | **24,749** |

Tuning users range from 16 to 949 steps each (median 387): a few users dominate.

**(a) Train on the 10 tuning users, evaluate on the 44.** Honest (Test 1's numbers stay exactly as pre-registered) but
tiny: 480 examples with the conservative target scheme (`drop`), 2,810 with `type_only`. In the `drop` set `back` has
20 examples, `leave` 57, `click_purchase` 67, and per user as few as 2. The model would learn the format, not the
people; a null result would say nothing about imitation learning. Cost: nothing extra to re-run. Use: a **smoke test**
of the pipeline (the adapter loads, the output parses, the loss falls), never the headline.

**(b) A new split for Phase 6, made only after Test 1 is reported: leave-users-out K-fold over all 54 users.** Every
user is held out in exactly one fold; a fold's adapter never sees its held-out users' sessions. With K = 6 (9 held-out
users, 45 training users): about 2.5k `drop` examples or 18.5k `type_only` examples per fold (extrapolated; roughly
5x the tuning-only set for `drop`).
- What must be re-run: **K trainings** (one adapter per fold) and, for the 10 users that were tuning users, the prompted
  baseline on their Test 1 steps (Test 1 only scored the 44). That is at most 20 x 10 + 153 rare steps = 353 steps per
  prompted model (the same procedure, `opera_replay.build_sample`, already builds this sample for the tuning users).
- What stays comparable: Test 1's sample is chosen *per user* (a per-user seeded draw plus every rare step), so a
  fold's held-out users have exactly the steps Test 1 already scored, with the same teacher-forced prompt, the same 8,000
  token cap, the same typing and the same statistics (user-level bootstrap and permutation, A3). The prompted baseline
  per held-out user is read straight from Test 1's result rows (44 users) or the 353-step re-run (10 users). The
  trained model's predictions on a user come from the one adapter that did not see that user, so the pooled 54-user table
  is a like-for-like paired comparison with the prompted model.
- What is NOT comparable: the 54-user numbers are a new pooled quantity (the pre-registered Test 1 is 44 users). Report
  them as Phase 6 results, next to (not replacing) Test 1's.

**(c) Recommended: (b), with (a) as a one-adapter smoke test first and a small K.** Reasons: (b) is the only option with
enough data to learn from and a fair test; leaving users (not steps) out keeps the person-level honesty of Test 1.
Choose K by cost: K = 3 gives 18 held-out users per fold, 36 for training, and 3 trainings (cheapest, widest intervals
on the training side); K = 6 gives 6 trainings. The human sets K and the GPU budget at G4 from the token figures in
section 3 (extrapolated: about 115M input tokens per epoch per fold at K = 6 with `type_only`, about 16M with `drop`).
Cheaper alternative if (b) is too costly: train **one** adapter on a random 27 of the 54 users and evaluate on the other
27 (one training, a 27-user paired comparison). It gives up the pooled 54-user table for a quarter of the cost.

Why not "train on the 44 test users, evaluate on the 10 tuning users"? The 10 are too few and were used to fix the
mapping rules, so they are the weakest evaluation set; (b) subsumes it.

## 2. The guard (implemented)

- With no fold file, `build_examples` / `iter_examples` / `write_dataset` accept **only the 10 pre-registered tuning
  users**. Any other user raises `TestUserRefused` before a step is read, even mixed with tuning users.
- The way past it is a **fold file** (`make_fold_file`, CLI `make-fold --test1-reported`). Creating one needs the
  `test1_reported` acknowledgement; it records `test1_reported: true`, the training and held-out users, the base split
  hash and a body hash. The builder verifies all of these, refuses users that are not the fold's training users, and
  uses the fold's held-out users as the leakage set.
- This is a **procedural** guard: someone can hand-write a JSON file. Its job is to make using test users a deliberate act
  that follows the human's decision, not to defend against an attacker. The CLI never creates folds without the flag.
- `leakage_check(examples, held_out_users)` (also run inside the writer, example by example) asserts: no held-out
  user's example; no step twice; the history only holds rows before the target row; and the prompt's last numbered
  history line equals the recorded history length (an extra line such as the target step itself is caught). Tested with
  planted violations.

## 3. The builder

Input messages are produced by `opera_replay.prepare_step` (the replay's own function: persona from the survey, true
history from `history_items`, the page at the 8,000-token cap, no previous state). A test captures what `replay_step`
sends and requires byte equality. The target is the shopper's output format: `{"state": <minimal state>, "action":
<true action>}`, checked with `parse_step`, `validate` and the step's own `step_schema` (`schema_valid`). The minimal
valid state is the constant `MentalState.initial()` (variant `actions_only`; real states are 6.2's job). Output goes to
`data/opera/train/<name>/` only: `messages.jsonl` (chat messages, the format fine-tuning tools take), `meta.jsonl`
(line-aligned audit fields), `manifest.json` (counts, class mix, split or fold, prompt commit and prompt hash, licence
label, file hashes). Deterministic: re-running gives identical bytes.

### Unresolved targets

A click's true target resolves to a listed, legal element for roughly half of clicks; a scroll never has a section (OPeRA
records pixels). Measured on the 10 tuning users (3,184 mapped steps), reasons a step cannot be written exactly:

| Reason | Steps |
|---|---:|
| scroll (no section recorded) | 2,330 |
| click: element not listed by the reader (`not_a_control`) | 211 |
| click: cut by the 8,000-token cap (the shopper could not pick it) | 60 |
| target is not a legal action (e.g. a select) | 54 |
| search with no typed text recorded | 32 |
| ambiguous / duplicate / absent | 17 |

Options: **drop** unresolved steps (biases toward clicks that resolve); or keep them with a type-only target. For a click
or search no type-only target exists that is true: any element id would teach the model a wrong click. For scroll the
section is unknown for every scroll, so a placeholder would be fake for all of them.

**Decision (conservative, the default): `unresolved="drop"`.** Only steps whose true action can be written exactly are
kept. Cost: the model never sees a scroll. Alternative `unresolved="type_only"`: also keep scrolls with a placeholder target
(first legal section), flagged `meta.target_placeholder` so 6.3 can mask the target tokens in the loss; unresolved clicks
and searches are still dropped. **6.3 should not use `type_only` without masking** and the human should choose.

Class mix, 10 tuning users (no reweighting, nothing duplicated):

| Type | before (all mapped) | `drop` after | `type_only` after |
|---|---:|---:|---:|
| scroll_to | 2,330 (73.2%) | 0 | 2,330 (82.9%) |
| click_other | 547 (17.2%) | 237 (49.4%) | 237 (8.4%) |
| search | 154 (4.8%) | 99 (20.6%) | 99 (3.5%) |
| click_purchase | 76 (2.4%) | 67 (14.0%) | 67 (2.4%) |
| leave | 57 (1.8%) | 57 (11.9%) | 57 (2.0%) |
| back | 20 (0.6%) | 20 (4.2%) | 20 (0.7%) |
| **all** | **3,184** | **480** | **2,810** |

Reading it: `drop` removes scrolls entirely, so shares among the remaining classes jump; among non-scroll steps the
true shares are click_other 64%, search 18%, purchase 9%, leave 7%, back 2% and `drop` gives 49 / 21 / 14 / 12 / 4. It
under-represents ordinary clicks (57% of them have no resolvable target) and over-represents purchase, leave and back
(resolved at 88%, 100%, 100%). A model trained on `drop` will leave and buy more often than people do. This is stated
rather than corrected: reweighting would distort the crowd's rates (plan 6.1). `type_only` keeps the scroll-to-other mix
close to the data (scroll 83% vs 73%) but its click targets are still only the resolvable half.

### Token statistics (estimate: characters / 4, the page reader's own estimate; no tokenizer is loaded)

| 10 tuning users | `drop` | `type_only` |
|---|---:|---:|
| examples | 480 | 2,810 |
| input tokens: median / p95 / max | 7,422 / 8,663 / 8,756 | 7,007 / 8,654 / 8,756 |
| input tokens: mean, total per epoch | 6,600; 3.2M | 6,223; 17.5M |
| target tokens: median / max | 30 / 42 | 31 / 42 |
| examples whose page was cut by the cap | 329 (69%) | 2,147 (76%) |
| examples per user: min / median / max | 2 / 40 / 172 | 14 / 312 / 828 |

Targets are about 30 tokens against 7,000 input tokens: the loss must be on the target only (plan 6.3), and training
cost is nearly all prompt processing. The 8,000-token cap fits a 16k context.

## 4. What the human must decide, and what the pre-registration must record before any training run

Needs the human's OK and a **new amendment (A6 or later) that I do not write**. It should fix, before any training run:
1. That Test 1 is finished and reported (this is what `--test1-reported` asserts), and that Phase 6 is going ahead.
2. The Phase 6 split: option, K, the seed, the fold files' hashes (the folds are created once, after the decision).
3. The target scheme (`drop` or `type_only`, and whether placeholder targets are masked) and the class mix it gives,
   stated as a known bias; the state used in targets (6.1: constant minimal state; 6.2 changes it).
4. The prompt variant and commit/hash, the page cap (8,000), the vocabulary (`test1`).
5. Training settings fixed in advance: base model, LoRA rank, epochs, learning rate, no tuning on held-out folds, no
   early stopping on held-out users (use training-user loss only), seeds; the GPU budget (gate G4).
6. The evaluation: the Test 1 metrics and statistics on each fold's held-out users, paired with the prompted baseline on
   the same steps; the decision rule for "the trained shopper beats prompting"; the 10 tuning users' prompted baseline
   to be run; what is reported if the result is null.
7. The label: "OPeRA, 54 Amazon shoppers, research data; trained on other OPeRA users"; the model is research-only.

## 5. Known limits

- Teacher forcing (inherited from Test 1); the prompt carries no previous state.
- Pages: 69-76% of training pages hit the 8,000-token cap, so many true targets are cut off the page (they were dropped as
  `cut`; the rest are listed).
- The tuning users' keep rates are extrapolated to 54 users in the table above.
- The guard is procedural (section 2).
