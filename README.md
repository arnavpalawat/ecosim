# ecosim

An LLM-driven, agent-based simulation of shoppers on store pages.

## What it is

Each simulated shopper has a persona, a mental state (beliefs, doubts, an intention) and a language model. At every
step the model makes one call that returns the updated mental state and the next action. The shopper acts on a real
rendered page in a headless browser. A crowd of shoppers runs on page version A and on page version B, with the same
personas on both. The scorer says which version does better and where people drop off.

The purpose is a stand-in for human traffic when evaluating edits to a store page. It is prompting only so far. No
model has been trained, and the shoppers are off-the-shelf Qwen models. **Nothing here has been checked against real
customers. The first pre-registered test (Test 1, on OPeRA) has been reported, and neither model passed it.**

## What has been built, exactly (2026-12-22, evening)

**Is there a trained model? No.** Nothing has been trained or fine-tuned. Every model in use is an off-the-shelf,
open-weight Qwen model, served unchanged. The only training work is a data builder (`ecosim/train/data.py`) that
turns OPeRA sessions into training examples. It has never been fed to a GPU.

**What it is: a pipeline of prompts around a real browser.** One shopper step is one model call:

1. A headless browser renders the store page. The reader turns it into text with layout notes.
2. A prompt is assembled in a fixed order: system text, the page, the persona, the last 6 actions, what the shopper
   has already looked at, and its previous mental state.
3. The model replies once, under a JSON schema, with an updated mental state (beliefs, doubts, intention) and one
   action out of eight types.
4. The executor performs the action in the browser. The loop repeats until the shopper buys, leaves or hits the
   step cap (20).

There is no planner, no look-ahead and no second call per step. A crowd is many such sessions run in parallel, with
the same personas on page A and page B, and a scorer that compares the endings.

**The models.**

| Role | Model | How it is served | State |
|---|---|---|---|
| Shopper | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` (non-thinking) | vLLM on Modal, one H100 | Used in every live run so far |
| Second Test 1 model, and the planned training target | `Qwen/Qwen3-8B-FP8`, thinking switched off | vLLM on Modal, one H100 | Used for two smoke tests and its Test 1 run |
| Checker (re-does a sample of the crowd's steps) | `Qwen/Qwen4-35B-A3B-FP8`, thinking switched off | vLLM on Modal, one H100 | Deployed once for a 75-step smoke test |

All three are Apache-2.0 Qwen weights with FP8 quantisation, self-hosted. No hosted API model is used.

**Does it work yet? Not as a shopper.** The machinery runs end to end and produces valid output, but on the mock
store half or more of the simulated shoppers scroll around the same page until the step cap instead of buying or
leaving (see "What has been measured"). On recorded human sessions, neither Qwen model predicts the next action
better than always guessing "scroll" (Test 1, below). No A-against-B comparison has been run on a model.

**Asked for next (owner, 2026-12-22), not started:** train the shopper on OPeRA, then test it on the mock store.
This is Phase 6 of the plan, pulled forward. A model trained on OPeRA is research-only and cannot ship. What the
data builder already found (`docs/training.md`, measured on the 10 tuning users):

- **OPeRA cannot teach scrolling.** 73% of recorded steps are scrolls, and OPeRA records them as pixels with no
  section, so none can be written as a training target. The scroll loop that breaks mock-store sessions is the one
  thing this training cannot directly fix. It can at best improve the click, search, purchase and leave choices.
- **Little usable data.** 57% of ordinary clicks have no resolvable target. The 10 tuning users give 480 exact
  examples, which over-represent buying and leaving. Test 1 is now reported, so leave-users-out folds over all 54
  users are possible; they need a new split, fixed in an amendment before any training run.
- **Decisions still needed from the owner:** a GPU budget for training (gate G4; the $20 does not cover it), which
  users to train on, the target scheme, and a pre-registration amendment before any training run.

## Status (2026-12-22)

| Area | State |
|---|---|
| Browser harness, page reader, action executor, session fork | Built and tested |
| Shopper step (mental state, prompt, schema, memory of what was looked at), session loop, session logger | Built and tested; run on a model four times (a 10-shopper smoke and three 20-shopper development runs, below). **The shoppers still loop on scrolling** |
| Crowd runner (paired seeds), baseline reuse by forking, scorer, stopping rules | Built and tested; not run on a model |
| Mock store "Tamsin Hollow", 7-edit suite (defects and neutral rewrites, `docs/edits.md`), edit guard | Built and tested; edits not yet run on a model |
| One-command compare (`ecosim_compare.py`, `docs/compare.md`): a store and page edits in, a verdict per edit out | Built and tested with a scripted model; **never run on a real model** |
| Test 2 runner (`ecosim_test2.py`, `docs/test2.md`) | Built and tested; **not run** |
| OPeRA loader, action mapping, page conversion, replay harness, baselines (Test 1, `docs/test1.md`) | Built and tested. **Test 1 has run and is reported: no model is usable** (`results/test1/report-models.md`, below) |
| Prompt development and freeze (`docs/prompt-dev.md`, `tools/freeze_prompt.py`, `docs/frozen_prompt.json`) | Done: the prompt and settings are frozen for Test 1 (amendment A7) |
| Checker tier (a stronger model re-does a sample, `ecosim/evaluation/checker.py`, `docs/checker.md`) | Built and tested; deployed once for a 75-step smoke test, then stopped |
| Rung-0 go/no-go report generator (`ecosim_report.py`, `docs/report.md`) | Built and tested; nothing to report on yet |
| Self-hosted inference (Modal, vLLM, `docs/serving.md`) | Deployed for smoke tests and development runs, then stopped; cost measured |
| Training data builder (`ecosim/train/data.py`, `docs/training.md`) | Built; **no model has been trained** |
| Validation against real people (Phase 7) | Design draft only (`docs/phase7.md`); nothing built, run or bought |

**Test 1 is reported: no model is usable, and the pre-registered rule says stop and report** (below). No model was
picked, so Test 2 on the mock store has no model to run with and has not started. What happens next is the owner's
decision. Model spend by the ledger is about $5.58 of the $20 budget: $1.87 of the $2.50 reserve (smoke tests and
shopper development runs), $0.92 of the $1.00 for prompt development and $2.79 of the $5.00 for the Test 1 runs.
The laptop slept during one Test 1 run, so the true GPU bill may be somewhat higher than the ledger. The only evidence on whether the simulated crowd behaves sensibly is the development
runs below, and they say it does not yet.

What has been measured:

- **Cost per step** (`results/2.1-smoke.md`). Synthetic prompts, so speed and cost only, not behaviour.
- **OPeRA, CPU only, counts only.** 87.2% of 28,904 recorded rows map onto our actions
  (`results/5.2-opera-mapping.md`). 91.7% of steps hit a 4,000-token page cap (`results/5.3-opera-pages.md`), which
  is why Test 1 uses an 8,000-token cap (the live simulator keeps 4,000).
- **One behavioural smoke test** (`results/2.5-smoke.md`): 10 shoppers on the unedited mock store. There were 0
  invalid outputs, but all 10 looped on scrolling until the 20-step cap. Nobody left, added to cart or reached
  checkout. A rerun with the same seeds at temperature 0 gave different paths. Two causes of the loop were found and
  fixed: the page text did not show section ids, so the model could not name a scroll target, and scrolling was not
  a legal action in static mode. The shopper was also given a memory of what it has already looked at.
- **Three development runs after those fixes** (`results/dev/shopper-memory.md`): 20 shoppers each, same personas,
  pass criteria fixed in advance. **No run passed.** Sessions ending at the step cap: 95%, 50%, 80% (target under
  20%). Scrolling was 68% to 74% of all actions (target under 60%). A prompt change before run 2 halved the
  step-cap share and produced the first shoppers who left (8 of 20); 2 of 20 reached checkout. A guard against
  repeat scrolls in run 3 did not help and was reverted. The loop is not fixed, and nothing is working on it now.
- **Checker smoke test** (`results/3.5-checker-smoke.md`): the checker model re-did 75 steps from 5 development
  sessions, with 0 invalid replies and 0 replay mismatches. It agreed with the shopper on action type in 41 of 75
  steps. Those sessions were mostly looping, so the agreement figure shows the pipeline runs and nothing more.
- **Prompt development on OPeRA** (amendment A7; *OPeRA tuning users, 10 of 54, research data; not a Test 1
  result*). On 339 tuning steps, the shopper model with the frozen prompt scored 21.6% macro recall over five action
  classes, among the simple baselines' 20.0% to 24.1%. That is chance level. By class: scrolls 75.2%, other clicks
  26.1%, purchase clicks 6.6%, leaving 0%, going back 0%. One alternative prompt was tried and was 2.8 points
  worse; three others were never run because the $1.00 allocation ran out.
- **Test 1, the pre-registered run** (`results/test1/report-models.md`; *OPeRA, 54 Amazon shoppers, research
  data; step-level prediction under true history*). 44 test users, 1,497 steps, prompt frozen at `ad8245cdb0a0`.
  **Result: stop and report; no model is usable.**

  | Predictor | Macro recall over six classes | 95% interval |
  |---|---|---|
  | Qwen3-30B | 17.2% | 15.7% to 18.8% |
  | Qwen3-8B | 17.3% | 16.6% to 20.1% |
  | Baseline: random by frequency | 18.1% | 15.2% to 21.0% |
  | Baseline: always scroll | 16.7% | |
  | Baseline: repeat the previous action | 24.9% | 22.5% to 27.8% |

  Neither model beats always-scroll after correction for multiple tests (p = 0.28 and 0.26). The 8B is in effect
  always-scroll: 99.7% recall on scrolls and almost nothing on any other class. The 30B gets scrolls 75.0% and
  other clicks 25.2%, purchase clicks 2.9%, and search, leaving and going back 0%. Exact match on the steps where
  it can be scored is 2.3% and 0.0%. Invalid output was 0.0% and 0.3%, so the models answer in the right format;
  they pick the wrong action. 73.4% of steps had their page cut by the 8,000-token cap.

## What this can and can't show yet

Independent reviews of both test paths (2026-12-22) found several faults that would have produced confident wrong
numbers without crashing: a sanity check that could not pass, a noise check that would have passed on 5 sessions,
shopper goals that led the shopper toward a planted defect, and a partial run that would have been scored as
complete. They are fixed, and the rule changes are recorded in amendment A6 of `docs/PREREGISTRATION.md`. More faults
of this kind may remain. Even if both tests pass, they do not show that the tool predicts what real customers
prefer. That needs real visitors and real A/B tests: Phase 7 (`docs/phase7.md`), a design draft with its own
pre-registration still to write.

- Mock-store results, when they exist, will show the simulator is sensible (stable when nothing changes, reacts to
  planted defects, ignores neutral rewrites). They will not show it is realistic.
- OPeRA results will be about 54 Amazon shoppers (the dataset card says 51; `docs/PREREGISTRATION.md` A1 explains),
  44 of them test users. They test next-action prediction under teacher forcing: the model sees the true history.
  That hides compounding errors, so it says little about free-running sessions.
- The reader sees text and layout, not pixels. A purely visual edit is invisible to it.
- OPeRA is Amazon. The mock store is one small fictional store.

The full list is in `docs/plan.md` ("What not to claim") and `docs/PREREGISTRATION.md` sections 7 and 8.

## How it works

```
store page (HTML)
   |  headless Chromium, local only
   v
reader ---------> text + layout notes (only on-screen sections in detail)
   v
shopper step ---> one model call: persona + page + history + previous state
   |              returns {state, action}, constrained by a JSON schema
   v
executor -------> performs the action on the page (or changes nothing)
   v
session log ----> one JSON line per session
   v
crowd runner ---> the same personas on A and B; baseline sessions reused
   v
scorer ---------> pre-registered tests, funnel, drop-off points
```

- **Reader** (`docs/reader.md`). Turns the rendered page into text with notes on section, size, position, contrast.
  In layout mode only sections in view are shown in full. Others show a heading line, so the shopper must scroll.
  Hidden text never reaches the shopper: `display:none`, zero-size boxes, invisible ink and the like are dropped.
- **Shopper step** (`docs/shopper.md`). The prompt is ordered for prefix caching: fixed system text, page, persona,
  last 6 actions, what has been looked at, previous mental state. The reply holds `state` first, then `action`, under a JSON schema.
- **Executor** (`docs/actions.md`). Eight action types: `click`, `select_option`, `set_quantity`, `search`,
  `scroll_to`, `back`, `read`, `leave`. An illegal action is refused and the page does not change.
- **Logs** (`docs/logs.md`). One writer, one record per session, with every step's observation hash, state and action.
- **Crowd runner** (`docs/session.md`). Shoppers run in parallel, with the same persona and seed on A and B.
- **Baseline reuse** (`docs/session.md` section 3). One baseline crowd is recorded. For each edit, each shopper is
  forked at the first step where the edit is on screen, so earlier steps are not re-run.
- **Scorer** (`docs/stats.md`). Paired comparisons and the sequential stopping rules fixed in the pre-registration.
- **Replay** (`docs/test1.md`). Feeds recorded OPeRA steps to the same shopper step and scores the predicted action.

## Safety and ethics rules the code enforces

- **No real network from the browser.** Every non-local request is blocked (route, WebSocket, a dead proxy and an
  init script, in layers). Leak tests in `tests/world/test_browser.py` check it.
- **No writes to live stores.** Only the mock store and local copies are used.
- **Edits must be visible to humans.** The edit guard (`ecosim/world/variants.py`) refuses an edit that adds hidden
  text, text aimed at agents, numbers not in the store's facts, or urgency and scarcity wording. It is a tripwire,
  not a fact-checker.
- **OPeRA is research-only.** Benchmark use only. It lives in an ignored `data/` folder and is never committed. Every
  OPeRA number is labelled. No model trained on it ships.
- **No secrets in the repo.** Keys come from environment variables and are never logged.
- **A hard budget meter** (`ecosim/infrastructure/spend.py`). Every call is charged to a named allocation. A run that
  would pass its cap stops and is reported as incomplete. The pre-registered total is $20.

## Repository layout

| Path | What |
|---|---|
| `ecosim/world/` | Browser, store loader, page reader, action executor, session fork, page variants and edit guard |
| `ecosim/config/` | The action vocabulary |
| `ecosim/cognition/` | Mental state and the shopper prompt |
| `ecosim/policy/` | The session loop (`run_session`) |
| `ecosim/profile/` | Persona sampler; OPeRA loader, action mapping and page adapter |
| `ecosim/infrastructure/` | OpenAI-compatible client, spend meter |
| `ecosim/simulation/` | Session logger, crowd runner, baseline reuse |
| `ecosim/evaluation/` | Scorer, statistics, stopping rules, OPeRA replay and baselines, prompt development (`prompt_dev.py`), the Test 2 runner (`test2.py`), the checker (`checker.py`), the one-command compare (`compare.py`), the rung-0 report (`report.py`) |
| `ecosim/train/` | Training-data builder for Phase 6 (research only; nothing trained) |
| `ecosim/visualization/` | Read-only viewer for session logs |
| `ecosim/planning/` | Placeholder, nothing assigned |
| `ecosim_simulate.py`, `ecosim_replay.py`, `ecosim_test2.py`, `ecosim_compare.py`, `ecosim_report.py` | Command-line entry points (mock-store sessions; OPeRA Test 1; Test 2 on the mock store; compare a page with edits of it; the rung-0 report) |
| `stores/tamsin-hollow/` | The fictional mock store, its facts file and its edits |
| `scripts/modal_vllm.py` | Self-hosted Qwen behind vLLM on Modal (either Test 1 model, by configuration; `docs/serving.md`) |
| `scripts/modal_vllm_checker.py` | The checker model's server (deployed once, for the smoke test) |
| `scripts/verify_thinking_off.py` | Checks that a live server runs a hybrid Qwen model with thinking off (A5) |
| `tools/` | `ctx.py` (shared agent context), `freeze_prompt.py` (freeze and verify the prompt and decoding settings), OPeRA report tool |
| `tests/` | pytest suite, mirroring `ecosim/` |
| `docs/` | Plan, specs, pre-registration; `serving.md` (model servers), `training.md` (Phase 6 data), `phase7.md` (design for validation against real people) |
| `results/` | Committed measurement reports |

The package layout mirrors the organisation of the ShopMind paper's repository (folder and module names only). No
ShopMind code or prompt text is used. Everything was written fresh.

## Running the tests

Python 3.11 or newer. From the repo root:

```
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,browser,deploy,opera]"
python -m playwright install chromium
```

The groups in `pyproject.toml`: `dev` (pytest), `browser` (Playwright), `deploy` (the Modal client), `opera`
(pyarrow, to read OPeRA). The package itself has no runtime dependencies.

```
python -m pytest -q -p no:asyncio -m "not slow"    # quick suite
python -m pytest -q -p no:asyncio                  # full suite, includes the slow browser tests
```

Agents follow the merge queue in `AGENTS.md`: a lane runs only the test files for the code it touched (add the file
paths to the first command, without `-m`), the lead runs the quick suite once per merged batch, and the full suite
at every stopping point and before any model run.

Tests that read the real OPeRA files skip unless the data is present locally (set `ECOSIM_OPERA_DIR`). No test calls
a model.

## Running the simulator

You need an OpenAI-compatible endpoint that supports JSON-schema output. `scripts/modal_vllm.py` deploys
Qwen3-30B-A3B-Instruct-2507 (FP8) on one H100 with vLLM; its header lists the steps. The client reads:

```
export ECOSIM_LLM_BASE_URL=https://<host>/v1
export ECOSIM_LLM_MODEL=<model id>
export ECOSIM_LLM_API_KEY=<key>
python ecosim_simulate.py --store tamsin-hollow --n 10 --seed 0 --out out.jsonl --allocation reserve
```

Add `--edit FILE` to run on an edited page. Each call is charged to the budget meter, and the run prints outcomes and
cost. Cost measured so far (`results/2.1-smoke.md`, warm server, one H100): $0.00020 to $0.00027 per step with 16 to
48 calls in flight, and $0.00186 with one. Keep at least 16 in flight. A cold start costs about $0.16.

The two pre-registered tests have their own entry points and runbooks: `python ecosim_replay.py {sample,run,score}`
(`docs/test1.md`) and `python ecosim_test2.py {plan,run}` (`docs/test2.md`). Test 1's pre-registered run is done
and reported; Test 2 has not been run on a model, and Test 1 picked no model for it. Nothing that spends from the
$20 budget should be started without the owner's go-ahead.

To compare a page with an edited version of it in one command, outside the pre-registered tests, use
`python ecosim_compare.py --store stores/tamsin-hollow --edit <file> --out <dir> --max-usd <cap>`
(`docs/compare.md`). It has never been run on a real model.

## Pre-registration and results

`docs/PREREGISTRATION.md` fixes, before any model run, the questions, metrics, baselines, splits, sample sizes,
tests and decision rules for Test 1 (OPeRA) and Test 2 (mock store), plus the budget. It was fixed first so that no
metric or threshold can be chosen after seeing a result. Later changes are dated amendments (A1 to A7), each committed
before the run it affects. Reports go in `results/`, each with the commit it ran under.

A7 (2026-12-22) records prompt development on the tuning users, the serving settings for both Test 1 models, and
the prompt freeze. It states before the test that the frozen prompt is at chance on the tuning users, and that the
free-running shoppers still loop.

A6 (approved 2026-12-22) fixes rules that the reviews found ambiguous or unworkable. Test 2's mechanical check is
scored on the add-to-cart rate, the noise checks need a minimum number of pairs (270 of 300, and 45 of 50), and a
run or stage with failed or missing sessions is re-run, not scored. Test 1 types a model's search clicks the same
way as a real shopper's.

## Acknowledgements and licences

- The design idea comes from the ShopMind paper (arXiv 2611.11897).
- OPeRA (`NEU-HAI/OPeRA`, CC BY 4.0, "intended for research purposes only") is used for benchmarking only.
- Qwen models (Apache-2.0) play the shoppers.
- The mock store "Tamsin Hollow" is fictional.
- **This repository has no licence file yet.** Until the owner adds one, no licence is granted.
