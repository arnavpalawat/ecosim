# ecosim

An LLM-driven, agent-based simulation of shoppers on store pages.

## What it is

Each simulated shopper has a persona, a mental state (beliefs, doubts, an intention) and a language model. At every
step the model makes one call that returns the updated mental state and the next action. The shopper acts on a real
rendered page in a headless browser. A crowd of shoppers runs on page version A and on page version B, with the same
personas on both. The scorer says which version does better and where people drop off.

The purpose is a stand-in for human traffic when evaluating edits to a store page. It is prompting only so far. No
model has been trained, and the shoppers are off-the-shelf Qwen models. **Nothing here has been checked against real
customers, and no pre-registered test has run yet.**

## Status (2026-12-22)

| Area | State |
|---|---|
| Browser harness, page reader, action executor, session fork | Built and tested |
| Shopper step (mental state, prompt, schema, memory of what was looked at), session loop, session logger | Built and tested; one 10-shopper smoke run on a model (below) |
| Crowd runner (paired seeds), baseline reuse by forking, scorer, stopping rules | Built and tested; not run on a model |
| Mock store "Tamsin Hollow", 7-edit suite (defects and neutral rewrites, `docs/edits.md`), edit guard | Built and tested; edits not yet run on a model |
| Test 2 runner (`ecosim_test2.py`, `docs/test2.md`) | Built and tested; **not run** |
| OPeRA loader, action mapping, page conversion, replay harness, baselines (Test 1, `docs/test1.md`) | Built and tested; measured on the data (counts only); **not run on a model** |
| Checker tier (a stronger model re-does a sample, `ecosim/evaluation/checker.py`, `docs/checker.md`) | Built and tested; its server has never been deployed, so it has never run |
| Self-hosted inference (Modal, vLLM, `docs/serving.md`) | Deployed for the two smoke tests, then stopped; cost measured |
| Training data builder (`ecosim/train/data.py`, `docs/training.md`) | Built, in case Phase 6 is needed; no model has been trained |
| Validation against real people (Phase 7) | Design draft only (`docs/phase7.md`); nothing built, run or bought |

**No pre-registered test has run** (Test 1 on OPeRA, Test 2 on the mock store). Model spend so far is $0.73 of the
$20 budget, all on smoke tests. There are no results on whether the simulated crowd behaves sensibly.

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
  **The re-check with a real model has not run yet**, so there is no evidence that the loop is gone.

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
| `ecosim/evaluation/` | Scorer, statistics, stopping rules, OPeRA replay and baselines, the Test 2 runner (`test2.py`), the checker (`checker.py`) |
| `ecosim/train/` | Training-data builder for Phase 6 (research only; nothing trained) |
| `ecosim/visualization/` | Read-only viewer for session logs |
| `ecosim/planning/` | Placeholder, nothing assigned |
| `ecosim_simulate.py`, `ecosim_replay.py`, `ecosim_test2.py` | Command-line entry points (mock-store sessions; OPeRA Test 1; Test 2 on the mock store) |
| `stores/tamsin-hollow/` | The fictional mock store, its facts file and its edits |
| `scripts/modal_vllm.py` | Self-hosted Qwen behind vLLM on Modal (either Test 1 model, by configuration; `docs/serving.md`) |
| `scripts/modal_vllm_checker.py` | The checker model's server (never deployed) |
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
(`docs/test1.md`) and `python ecosim_test2.py {plan,run}` (`docs/test2.md`). Neither has been run on a model, and
neither should be without the owner's go-ahead: both spend from the $20 budget.

## Pre-registration and results

`docs/PREREGISTRATION.md` fixes, before any model run, the questions, metrics, baselines, splits, sample sizes,
tests and decision rules for Test 1 (OPeRA) and Test 2 (mock store), plus the budget. It was fixed first so that no
metric or threshold can be chosen after seeing a result. Later changes are dated amendments (A1 to A6), each committed
before the run it affects. Reports go in `results/`, each with the commit it ran under.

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
