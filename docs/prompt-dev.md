# Prompt development before Test 1: the protocol

Label for every number here: **OPeRA tuning users (10 of 54), research data; prompt development, not a Test 1 result.**

Status: **written before any model call on OPeRA data.** Authority: `docs/PREREGISTRATION.md` §0 (the $1.00
`test1-dev` allocation), §3 (prompts are developed only on tuning users, then frozen by commit hash) and A5 (thinking
off on the 8B is verified during this step). Code: `ecosim/cognition/prompts.py` (the candidates),
`ecosim/evaluation/prompt_dev.py` (dry run, noise estimate, selection rule). Tests: `tests/cognition/test_prompts.py`,
`tests/evaluation/test_prompt_dev.py`.

This step has one dollar, 339 sampled steps from 10 users, and one output: the prompt that Test 1 freezes. Everything
below (candidates, rule, order, cuts) is fixed now so that nothing is decided after seeing model output.

**The runner changes this protocol needed are built** (§6, lane `fix/test1-path`): `--prompt-variant` with several
names, prompts built once and kept on disk (`ecosim_replay.py prepare`), the budget clock starting at the first
request, `--warm`, `--gate-keep-usd`, `--smoke`, `--verify-thinking-off`, and the `PROMPT_VARIANT` constant.

## 1. What is wrong with the replay prompt (checked on the 339 tuning steps)

I built the real replay prompt for every tuning step and counted. Counts only; no page content is reproduced.

| Claim from the review | What the prompts show |
|---|---|
| The system text explains `[below]` / `[above]` markers, which static pages don't have | True. 0 of 3,097 section lines carry a marker. |
| ... and section ids, which static pages don't have | **False.** All 3,097 section lines carry an id (`--- [s-…] Title`), and `scroll_to` with any of them is legal. |
| "Update the state every turn" while replay shows "Previous state: (none)" | True, on every step. The first line also says the model is shown "what they were thinking last". |
| About 84% of history lines are scrolls | 78% of the 1,806 history lines shown (17% clicks, 3% searches, 1% back). |
| A third of full six-line histories are all scrolls | 42% (113 of 266). |
| Half the click lines are unnamed | 52% (163 of 314). Another lane is rewording these lines. |
| No viewport, so the model can't know where the shopper is | True. Every page is static mode. 75.5% are cut by the 8,000-token cap. |

Two more facts shaped the candidates:
- **The model is never told what the action types are.** The JSON schema constrains the reply, but it goes to the
  server as `response_format` and is not in the prompt. The system text names only `scroll_to` and `leave`. `click`,
  `search` and `back`, three of the six scored types, are never mentioned.
- **How long a shopper has been scrolling differs by what they do next.** The run of scrolls just before the step
  has a median length of 4 when the true action is another scroll, 2 before a purchase click, 1 before another
  click, 0.5 before `back`. Six history lines often can't show where the run started.

## 2. The candidates

Five prompts: the control and four candidates, chosen with `build_messages(..., prompt_variant=<name>)`. The default
is `control`, so the live session prompt and its snapshot don't move. No candidate changes the page message, so the
cap and the share of truncated pages are the same for all.

| Name | What changes | Why | What it should move |
|---|---|---|---|
| `control` | Nothing. Today's live shopper prompt, byte for byte (tested, and its system text is pinned by hash). | The comparison point. Wins every tie. | |
| `scroll_runs` | "So far" only. Two or more scrolls in a row become one line: `5-9. scrolled 5 times in a row: 2,140px down`. Six lines then reach further back. | 78% of history lines are scrolls, and the length of the current run differs by what comes next (§1). | Recall on the non-scroll classes, without losing `scroll_to`. Changes the tail on 286 of 339 steps. |
| `action_guide` | System text only. One added line that says what each of the eight action types does and which fields it takes. | The model picks among types it was never told about. | `back`, `search` and click recall; fewer `read` replies (always wrong in Test 1). |
| `static_page` | System text only. Four lines that describe a live viewport or a carried state are rewritten to be true in replay: no `[below]`/`[above]`/`[in view]`, no "thinking last", no "what is on screen has already been read", no "already looked at", no "don't repeat an action that changed nothing", no "update the state". | The model is told to act on markers that aren't there and to update a state it isn't given. | Fewer aimless `scroll_to` replies; a cleaner state. Probably the smallest effect. |
| `replay` | All three together. | 339 steps can only detect a large difference (§3). The three changes together are the largest difference we can make, so this is the comparison most likely to be decidable. | Macro recall. |

**The control moved once before any model call on OPeRA (2026-12-22).** The live shopper prompt gained wording from
the shopper's own development runs on the mock store: the rule about what has been seen now starts "What is on screen
(sections marked [in view]) has already been read: record what was found as beliefs and plan what comes after" and adds
"don't repeat an action that changed nothing", and the state rule's "write a new intention" now continues "what they do
next, having read what is on screen". The control is that prompt. **No candidate's own text changed:** `static_page`
replaces those two rules whole (with the intro and the layout rule), so its system text is the same as before, and it
now removes more than it did, which the table above lists. `action_guide` and `scroll_runs` carry the control's new
wording, as they carry the rest of it. `replay` is still exactly the three together.

`replay` is not a single change. It is here because a protocol that tests three small changes one at a time, at
this sample size, would most likely end with "no detectable difference" three times.

**Considered and left out: telling the model the scroll position.** OPeRA records `scroll_current_top` on scroll
rows, and it could be read honestly from past rows only. I left it out for three reasons. The static page has no
pixel heights, so "1,100px down" can't be tied to a section. In 36% of consecutive scroll pairs the recorded position
and the recorded distance disagree. And the cap is four candidates. `scroll_runs` carries the usable part of the same
information (distance scrolled since the last non-scroll action) from the same past rows.

**No candidate can see the answer.** Every candidate is a function of the same three inputs as the control: the
step's page, the persona, and `history_items(session, index)`, which returns rows before the step. The scroll
distances come from those history rows. `test_no_candidate_depends_on_the_true_action_or_on_later_rows` builds five
versions of a session that share the past and the page and differ in the true action (scroll, purchase, click, back,
search) and in every later row, and asserts that all ten (persona variant × candidate) prompts are identical across
the five. A second test changes one past row and checks the prompts do change, so the first test isn't vacuous.

## 3. The selection rule

**Metric.** Macro recall on the tuning sample, **over the five classes with at least 20 true tuning steps**:
`scroll_to` 161, `click_purchase` 76, `leave` 57, `click_other` 23, `back` 20. `search` has **2** true steps in the
tuning sample. In six-class macro recall, one of those two steps moves the metric by 8.3 points, more than any
effect we could detect. The six-class figure is reported next to it and decides nothing. This is a choice for
development only; Test 1's primary metric is unchanged.

**Comparison.** Paired, by step: the candidate and the control on the same model and the same 339 steps. Only complete
passes are compared (339 of 339, one reply per step, invalid replies counted wrong).

**Noise.** From the baselines' per-step results on the tuning sample
(`python -m ecosim.evaluation.prompt_dev noise`; no model):

| Pair | Difference | Paired SE | Steps that differ |
|---|---|---|---|
| B2 − B1 | +4.1 | 2.2 | 9% |
| B0 − B1 | +0.3 | 3.0 | 47% |
| B0 − B2 | −3.8 | 3.6 | 42% |

The paired SE grows with the share of steps on which two predictors differ, mostly through the small classes (one
`back` step is a full point). With no net gain it is 2.3 points when 10% of steps change, 3.2 at 20%, 4.0 at 30%.
Two prompts on one model will differ on at least some steps for no reason at all: the 2.5 smoke test found that the
same prompt at temperature 0 gives different actions when the batch changes. I plan on **an SE of about 4 points**.

**What counts as better.** A candidate is eligible only if all of these hold:
1. On at least one model, it beats the control by **at least 8 points, and by at least 2 × the paired SE** computed
   from the two runs (`prompt_dev.paired`: per class, the variance of the per-step difference over the class size).
2. On no other model with a complete pair does it lose more than 4 points.
3. Its invalid-output rate is at most the control's plus 3 points, on every model with a complete pair.
4. On a model with smoke runs only, it has at most 2 more invalid replies than the control in 16 steps.

**Said plainly: 339 steps can only separate large differences.** The bar is 8 points. A candidate whose true gain is
8 points clears it half the time. To be adopted four times out of five its true gain has to be about 11 points. A real
gain of 3 to 5 points will almost always be missed, and the control will be frozen. With up to four candidates, each
tested at about the one-sided 2.5% level, the chance that at least one clears the bar by luck alone is under 10%.

**Choice.** The eligible candidate with the largest gain, averaged over the models with a complete pair. Eligible
candidates within 4 points of it are tied, and the simplest wins, in this order: `scroll_runs`, `action_guide`,
`static_page`, `replay`. **If none is eligible, the control is frozen.** A prompt that never completed a pass is
never frozen, and neither is a combination that wasn't one of the five.

**Test users are never touched.** Every run in this step uses `--sample tuning --dev`. `prompt_dev decide` refuses
any file with a step outside the tuning sample. Nothing about the test users' predictions exists until after the
freeze.

The rule is code: `python -m ecosim.evaluation.prompt_dev decide` (§5). Its constants are pinned by a test.

## 4. Budget inside $1.00

Rates: H100 $0.001192/s (30B), L40S $0.000553/s (8B). The budget is GPU seconds while a server is up.

**Dry run** (`python -m ecosim.evaluation.prompt_dev dry-run`, no model, all 339 steps; tokens are characters / 4):

| Candidate | System | Prompt mean | Median | p95 | Max | Shared with the previous step | Shared with the control, same step |
|---|---|---|---|---|---|---|---|
| `control` | 498 | 6,609 | 7,473 | 8,676 | 8,759 | 2,222 (33.7%) | 100% |
| `scroll_runs` | 498 | 6,605 | 7,470 | 8,664 | 8,759 | 2,227 (33.7%) | 99.1% |
| `action_guide` | 628 | 6,739 | 7,603 | 8,806 | 8,889 | 2,352 (34.9%) | 4.2% |
| `static_page` | 519 | 6,630 | 7,494 | 8,697 | 8,780 | 2,243 (33.9%) | 0.4% |
| `replay` | 648 | 6,755 | 7,620 | 8,814 | 8,909 | 2,377 (35.2%) | 0.3% |

**The table was measured before the control's two rules were reworded (§2), and has not been rebuilt** (the local
sample file has to be rebuilt first). What the rewording changes, from the text alone: the system message of `control`
and `scroll_runs` is now 555 tokens and of `action_guide` 685 (57 more each), so every prompt figure in those three
rows is about 57 higher than shown; `static_page` (519) and `replay` (648) are unchanged, and `static_page` is now
shorter than the control. Run `prompt_dev dry-run` again before the passes and replace the table.

- Truncated at the 8,000-token cap: **75.5%** of steps, for every candidate.
- The candidates cost the same to run: the longest adds 2% to the prompt (still true after the rewording).
- A third of the prompt is shared with the previous step in sample order (21% of steps are on the same page as the
  one before). With 32 calls in flight the previous step is usually still being computed, so **the plan assumes
  nothing is cached.**
- The largest prompt plus 700 output tokens fits the 16,384 context.

**Cost of one pass of 339 steps.** Nothing like it has been measured. 2.1 measured the 30B at 4.5 to 6.0 calls/s
with 16 to 48 in flight, on prompts with about 1,650 uncached tokens and 270 output tokens. A replay step has about
4 times the uncached prompt and 1.7 times the output (2.5 measured 456 tokens with the real state).

| | Low | Planning | High |
|---|---|---|---|
| 30B on H100 | $0.12 (97 s: time follows output only) | **$0.19** (155 s) | $0.29 (243 s: time follows prompt length) |
| 8B on L40S, **unmeasured** | $0.12 | **$0.25** (450 s) | $0.45 |

**Fixed costs, which buy no comparison:**

| Item | Seconds | Cost |
|---|---|---|
| 30B cold start (measured 114 to 131 s) | 131 | $0.156 |
| 8B cold start on L40S (unmeasured, 90 to 150 s) | 150 | $0.083 |
| Thinking-off check on the 8B | 10 | $0.006 |
| 8B smoke: 16 steps × 2 prompts | 30 | $0.017 |
| Stopping each app (15 s each) | 30 | $0.026 |
| **Total** | | **$0.29** |

**How many passes fit.** With a 30% margin the plan may add up to $1.00 / 1.3 = **$0.77**, so $0.48 is left for
passes.

| If a pass costs | Passes that fit | What that buys |
|---|---|---|
| Low ($0.12 on both) | 4 | `control` and `replay` on both models |
| **Planning ($0.19 / $0.25)** | **2** | **`control` and `replay` on the 30B; the 8B is verified and smoke-tested only** |
| High (over $0.29) | 1 | The 30B control only: no comparison, the control is frozen |

So the honest expectation is **one comparison on one model.** If the first two passes cost exactly the planning
figure, the gate below would just allow a third (the 8B control: cost and validity, no comparison). The three single-change candidates are implemented and
tested, and will run only if the measured cost is at the low end.

**Order.** Each line is gated (below), and the step can stop after any line.
1. 30B: `control`. Needed whatever happens: it gives the invalid rate, the per-class table and the first measured
   cost per replay step, which the $5 test-run budget rests on.
2. 30B: `replay`. The comparison most likely to be decidable.
3. Stop the 30B. Bring up the 8B, verify thinking off, smoke `control` and `replay` (16 steps each).
4. 8B: `control`, then `replay`.
5. 8B: `scroll_runs`, `action_guide`, `static_page`, in that order.

The 30B goes first because its cost is the only one with a measurement behind it. There is no second 30B bring-up.

**Gate before every pass.** Run it only if

    spent so far + 1.3 × (expected cost of this pass + what must still be paid after it) ≤ $1.00

The expected cost is the measured inference cost of the last complete pass on that model (for the 30B control, the
planning $0.19; for the first 8B pass, the smoke run's seconds per step × 339 × the rate). "What must still be
paid" is $0.132 while the 30B is up (its stop, plus the 8B bring-up, check, smoke and stop) and $0.008 while the 8B is
up. Worked through: `replay` on the 30B runs if the control pass cost $0.29 or less.

**If costs run over, cut in this order:**
1. The single-change candidates (step 5).
2. The 8B `replay` pass, then the 8B `control` pass.
3. The 8B smoke of `replay` (keep the control smoke: it shows the 8B produces valid output at all).
4. The 30B `replay` pass. Then there is no comparison and the control is frozen.

Never cut: the thinking-off check (A5 requires it before the freeze) and stopping both apps. A pass that the meter
stops part-way is incomplete: it is reported and not scored, and it is not re-run.

**The H100 bake-off for the 8B does not fit.** It needs another H100 cold start ($0.16) plus about 100 steps. It
decides which GPU the 8B's test run uses, not which prompt is frozen, so it doesn't belong in this dollar. If it is
wanted it needs the human's agreement to charge it to the reserve.

**Check at start-up: the L40S may not hold 32 calls of this size.** vLLM prints its maximum concurrency for the
context length when it starts. If that is under 32 for the 8B, calls queue on the server. That is fine for this step,
but note the number: A5 needs a mean of at least 16 in flight for the test run's cost to count.

## 5. Run sheet

For the lead. Line by line, top to bottom. `$PY` is the venv's python; run from the repo root on `main` after the
lanes are merged and the full suite has passed. Needs the changes in §6.

**Before any GPU second (all free):**

```
$PY -m pytest -q -p no:asyncio                                  # the full suite, on main
$PY ecosim_replay.py sample                                     # check: tuning total 339
$PY ecosim_replay.py score --sample tuning --n-boot 2000 --n-perm 1000      # baselines, no model
$PY -m ecosim.evaluation.prompt_dev noise                       # check: matches the table in §3
$PY -m ecosim.evaluation.prompt_dev dry-run                     # check: 339 steps; record the table in §9
$PY ecosim_replay.py prepare --sample tuning --dev --variant full \
    --prompt-variant control replay scroll_runs action_guide static_page    # every prompt, on disk, no GPU
$PY -c "from ecosim.infrastructure.spend import Meter; print(Meter().totals()['test1-dev'])"   # check: spent 0.0
modal app list                                                  # check: no ecosim app is running
```

The control prompt is whatever `main` holds then. If another lane changed the history lines, the dry-run numbers
move a little; record the new table.

`prepare` writes the prompts under `data/opera/prepared/` (local, never committed), one file per prompt variant,
named by the sample hash, the commit (HEAD for `--dev`), the steps and the variant. `run` reads them and starts its
first request within seconds. **Do not commit or edit any prompt file between `prepare` and the runs:** the commit in
the name would change (the run then builds the prompts itself, before its first request: slower, still unbilled),
and a file whose prompt code changed under the same commit is refused as stale (`prepare --rebuild`).

Deploy both apps. A deploy starts no GPU; the first request does.

```
python -m modal deploy scripts/modal_vllm.py                    # 30B, app ecosim-vllm, H100
export ECOSIM_VLLM_APP_NAME=ecosim-vllm-8b ECOSIM_VLLM_MODEL=Qwen/Qwen3-8B-FP8 ECOSIM_VLLM_GPU=L40S
export ECOSIM_VLLM_DEFAULT_CHAT_KWARGS='{"enable_thinking": false}'
modal run scripts/modal_vllm.py::download_weights               # CPU only
modal run scripts/modal_vllm.py                                 # CPU only flag check: every line OK, or stop here
python -m modal deploy scripts/modal_vllm.py                    # 8B, app ecosim-vllm-8b
unset ECOSIM_VLLM_APP_NAME ECOSIM_VLLM_MODEL ECOSIM_VLLM_GPU ECOSIM_VLLM_DEFAULT_CHAT_KWARGS
export SSL_CERT_FILE=/etc/ssl/cert.pem ECOSIM_LLM_API_KEY=<key> # never printed, never committed
```

**The 30B (steps 1 to 3 of the order).** One invocation reads every prompt from the prepared files (or builds them
all first, with no request sent), then sends one warm-up request (the cold start), then runs the passes in order,
checking the gate before each pass after the first. The budget clock starts at the warm-up request, so the server
must be scaled to zero until then (deploy, don't wake it).

```
export ECOSIM_LLM_BASE_URL=https://<ws>--ecosim-vllm-serve.modal.run/v1
export ECOSIM_LLM_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 ECOSIM_GPU_USD_PER_SECOND=0.001192
$PY ecosim_replay.py run --dev --sample tuning --model qwen3-30b-a3b --allocation test1-dev \
    --prompt-variant control replay --warm --gate-keep-usd 0.132 \
    --gpu-type H100 --gpu-usd-per-hour 4.29 ; modal app stop -y ecosim-vllm
modal app list                                                  # check: ecosim-vllm reads "stopped"
```

Checks before going on:
- The run printed 339 written, 0 failed, for each pass it ran; and which passes the gate skipped, if any.
- `control` invalid-output rate. **If it is over 20%, stop the whole step and report**: something is broken that a
  prompt wording won't fix.
- The served model id in the sidecar is the 30B.
- `test1-dev` spent so far. Write it down.

**The 8B (steps 3 to 5).**

```
export ECOSIM_LLM_BASE_URL=https://<ws>--ecosim-vllm-8b-serve.modal.run/v1
export ECOSIM_LLM_MODEL=Qwen/Qwen3-8B-FP8 ECOSIM_GPU_USD_PER_SECOND=0.000553
export ECOSIM_LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
$PY ecosim_replay.py run --dev --sample tuning --model qwen3-8b --allocation test1-dev \
    --prompt-variant control replay scroll_runs action_guide static_page --warm --gate-keep-usd 0.008 \
    --verify-thinking-off --smoke 16 \
    --gpu-type L40S --gpu-usd-per-hour 1.99 ; modal app stop -y ecosim-vllm-8b
modal app list                                                  # check: both apps read "stopped"
```

`--verify-thinking-off` runs `scripts/verify_thinking_off.py` right after the warm-up and stops the run on a FAIL
(then: stop the app, report; the 8B cannot enter Test 1 until it passes). `--smoke 16` runs the first two listed
prompts on 16 steps each into `results/test1-dev/smoke/` before any full pass, and uses the smoke's seconds per step
for the first gate. The run prints one line per smoke and per pass, `NOT RUN: <names>` for what the gate skipped,
and exits 3 with `STOPPED:` if the meter or the thinking check stopped it.

Check: the sidecar's served model id is the 8B; vLLM's maximum concurrency line; completion tokens per step are close
to the 30B's (a much larger number means thinking is on).

**Score and decide (free).** List every complete pass; smoke files go under `--smoke`.

```
D=results/test1-dev
$PY -m ecosim.evaluation.prompt_dev decide --json $D/decision.json \
    --run 30b:control=$D/qwen3-30b-a3b-full.jsonl --run 30b:replay=$D/qwen3-30b-a3b-full-replay.jsonl \
    --smoke 8b:control=$D/smoke/qwen3-8b-full.jsonl --smoke 8b:replay=$D/smoke/qwen3-8b-full-replay.jsonl
$PY -c "from ecosim.infrastructure.spend import Meter; print(Meter().totals()['test1-dev'])"
modal app list                                                  # last check: nothing running
```

`decide` prints the table and the choice. The choice is not open to discussion after this point: if it looks wrong,
that is a finding to report, not a reason to pick another prompt.

**Freeze.** Set `PROMPT_VARIANT` in `opera_replay.py` to the choice (§6), commit, merge, run the full suite, add
`"PROMPT_VARIANT"` to `CONSTANTS["ecosim/evaluation/opera_replay.py"]` in `tools/freeze_prompt.py` if it is not there
yet (until then the runner itself compares the constant with the frozen commit's), then
`python3 tools/freeze_prompt.py freeze --model-setting 'qwen3-8b={"chat_template_kwargs":{"enable_thinking":false}}'`.
Record §7 in the pre-registration **before** any test-user run.

## 6. Changes needed in files this lane could not edit

**Status: built** in `ecosim/evaluation/opera_replay.py` and `ecosim_replay.py` (lane `claude-fix-test1`), tested in
`tests/evaluation/test_opera_replay.py`. How each item came out, where it differs from the text below:
- Item 1: as written. `score --prompt-variant NAME` picks the files; a score that mixes variants is refused, and so
  is any variant other than `PROMPT_VARIANT` when scoring test users.
- Item 2: as written, plus the prepared-prompt files (`prepare`, §5) so the build can be done before the server
  exists. Measured: 339 steps x 5 variants build in well under a minute on an idle machine with 4 processes.
- Item 3: the warm-up uses a client with a 300 s timeout and a 600 s deadline. It is billed (the clock starts with
  it) and recorded as `warm_seconds` in the first sidecar of the invocation, outside the inference window.
- Item 4: the gate's expected cost is the last complete pass's inference dollars; before the first full pass there
  is a gate only after a smoke (its seconds per step x 339 x the rate).
- Item 5: done; `prompt_dev.fill_scroll_px` is now redundant (it sets the same values) and can be removed.
- Item 6: `PROMPT_VARIANT = "control"` is in `opera_replay.py`, which is in `FROZEN_FILES`. `tools/freeze_prompt.py`
  does not hash it yet: add `"PROMPT_VARIANT"` to its `CONSTANTS["ecosim/evaluation/opera_replay.py"]` list.

The original list, in `ecosim/evaluation/opera_replay.py` and `ecosim_replay.py`, except the last:

1. **`--prompt-variant NAME [NAME ...]`** on `run`, choices `prompts.PROMPT_VARIANTS`, default `control`; more than
   one name, or any name other than the frozen one, only with `--dev`. `prepare_step` takes `prompt_variant` and
   builds the messages with `prompt_dev.variant_messages(obs, persona, history, variant=..., prompt_variant=...)`
   (or passes `prompt_variant` to `build_messages` after item 5). Each pass writes its own rows and sidecar:
   `<label>-<variant>.jsonl` for `control` (today's name), `<label>-<variant>-<prompt_variant>.jsonl` otherwise. The
   sidecar and every row record `prompt_variant`; a resume under another one is refused; `score` refuses to mix them.
2. **Build once, before the clock.** With several names, each step's page is converted once and its messages built
   for every name (the page conversion is the 190 s; the messages are milliseconds). The GPU clock on the allocation
   must start at the first request, not before the prompts are built: with the server scaled to zero nothing is
   billed during the build, and charging $0.23 per invocation to a $1.00 allocation would leave room for one pass.
3. **`--warm`**: after the build, one small request that is waited for (it pays the cold start; it needs a client
   timeout of at least 300 s), recorded as `warm_seconds` in the sidecar, outside the inference window.
4. **`--gate-keep-usd X`**: before each pass after the first, skip the remaining passes unless
   `spent(allocation) + 1.3 × (inference dollars of the last finished pass + X) ≤ cap`. Print what was skipped.
   Also `--smoke N` and `--verify-thinking-off` as described in §5 (or the lead does those two by hand).
5. **`_prompt_history` sets `scroll_px`** on the prompt item of each scroll (signed pixels, positive is down, from
   the history item's `detail`). `prompt_dev.fill_scroll_px` does this from outside today and can then go.
6. **The frozen choice**: a constant `PROMPT_VARIANT = "<choice>"` in `opera_replay.py`, the default for non-dev
   runs, added to `FROZEN_FILES` checks and to `tools/freeze_prompt.py`'s settings (lane `prep/serve-8b` wrote that
   tool).

## 7. What goes in the pre-registration's §9 afterwards

One amendment, written before any test-user run:
- **The chosen prompt** (`control` or a candidate's name) and the commit that sets it.
- **Every candidate's numbers on the tuning users, losers included**: per model and candidate, five-class and
  six-class macro recall, the difference from the control, its paired SE, the share of steps that changed, per-class
  recall, the invalid-output rate. Also which candidates never ran, and why (the gate, or a cut from §4).
- **The rule as applied**: `decide`'s output, with the constants (8 points, 2 SE, 4 points, 3 points).
- **The cost**: `test1-dev` spent of $1.00; per model, the cold-start seconds, the inference seconds and steps of
  each pass, the mean calls in flight; the measured GPU dollars per replay step for each model, and what that
  projects for the three test runs against the $5.00 allocation (with any A1 fallback it triggers).
- **Thinking off on the 8B**: the output of `scripts/verify_thinking_off.py`, and the GPU the 8B ran on.
- **Every invocation**, including any that failed or was stopped, from the run logs.
- **The freeze hash** from `tools/freeze_prompt.py freeze`, the dry-run table for the frozen prompt, and the sample
  hash.
- The sentence: "The prompt was chosen on 10 tuning users (339 steps), where only a gain of about 8 points or more
  could be detected. No test-user prediction existed when it was chosen."
