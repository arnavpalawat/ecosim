# Test 2 runbook (micro-phases 4.2-4.4)

One command runs the whole pre-registered mock-store test (`docs/PREREGISTRATION.md` section 4, amendments A2-A4 and A6) in
the right order and writes `results/test2/report.md` and `report.json`. Code: `ecosim/evaluation/test2.py`;
CLI: `ecosim_test2.py`. Scoring definitions: `docs/scoring.md`. The lead triggers the real run.

## What it runs, in order

| Stage | What | Pairs |
|---|---|---|
| baseline | 500 sampled personas on the unedited store (the A side of everything) | 500 sessions |
| 4a determinism | the first 50 personas again, same page and same seeds | 50 |
| 4a null symmetry | the first 300 personas again on the unedited page with **fresh** seeds, paired with their baseline sessions. **If it fails (or is unusable), nothing else runs.** | 300 |
| 4b mechanical | `remove-add-to-cart`, fixed, **scored on the add-to-cart rate** (A6: the edit removes only that button; first step also counts option selects and checkout controls, which remain). One-sided, expected down, alpha 0.05, outside the Holm family | 100 |
| 4b defects | `hide-price`, `vague-cta`, `pricing-below-fold`: 100-pair pilot, direction-blind sample size, cap 250 | 100 to 250 each |
| 4c neutral | `paraphrase-copy`, `reorder-footer`, `rename-classes`: same flow, cap 300 | 100 to 300 each |
| report | 4d (endings and coherence from the baseline), scorer verdicts, `go_no_go`, markdown and JSON | |

Every edit uses `compare_edit` on the **same personas in the same order**: the **sampled** order, i.e. the `persona_ids`
list in the baseline's identity file (`baseline.jsonl.meta.json`), never the file's completion order. The first 100 of
one edit's pairs are the first 100 of every other's. Each stage's `.done.json` records the exact `persona_ids` it
attempted (pilot and final); the scorer scores **exactly** those, and a session on disk for any other persona is an
error (`ExtraRecords`), never silently included. The 4a re-runs are built from the **baseline's own persona records**,
not a fresh sample. The edit names and roles are read from
`stores/tamsin-hollow/edits/manifest.json`.

## Frozen before the run (part of what is fixed)

- **Persona sample:** `sample(500, seed 20261222, goals)`; session seed 0 (baseline and determinism re-run), seed 1
  (null-symmetry re-run).
- **Goals:** `stores/tamsin-hollow/goals.json` (10 first-person goals with optional budget hints and weights, loaded
  with `ecosim.world.store.load_goals`). It is frozen by its commit: **commit nothing to it after the prompt freeze**, and
  the report records the commit hash the run used. The baseline's identity file stores the goals file's SHA-256 and the
  persona seed; the runner **refuses to continue** if the current goals file hashes differently (or if the identity
  file has no such stamp). `provenance` records the hash used.
- **Edits:** the seven edits and their page hashes in `edits/manifest.json` (4.1).
- **Prompt and model:** the prompt by its commit hash (`--prompt-commit`), the model by Test 1's pick (or the documented
  fallback, Qwen3-30B-A3B-Instruct-2507, if Test 1 could not run).
- **Prompt freeze:** `docs/frozen_prompt.json`, written by `python3 tools/freeze_prompt.py freeze` (the lead, on the
  integrated `main`). It holds a hash of everything that decides what the model sees: the prompt, state and action
  files, the page reader, the persona sampler and its tables, the shopper loop, the goals file, and the decoding
  settings. `run` checks it at start (below).

## Preconditions (check all before `run`)

1. The model is the one **Test 1 picked** (pre-registration section 0: Test 2 runs once, on the picked model), or the
   documented fallback. `ECOSIM_LLM_MODEL` equals `--model` (the command refuses otherwise).
2. The shopper prompt is frozen (`docs/frozen_prompt.json` is committed), its commit hash is entered in section 9,
   and `python3 tools/freeze_prompt.py verify` prints `OK`. `run` does this check itself and refuses to start
   otherwise (see "Prompt freeze check").
3. The step-cap/scroll-loop problem from the 2.5 smoke run is fixed (it makes every session hit 20 steps: the plan's
   15-step assumption and the 4d warning both depend on it).
4. A **full suite is green** (`python3 -m pytest`), and `git status` is clean (the report records a dirty tree).
5. The vLLM server is up and warm, and can hold at least 16 calls in flight (A2: below that, cost per step rises
   several-fold). Run with `--concurrency 32` (the default; the command warns below 16).
6. `python3 ecosim_test2.py plan --steps <measured steps per session>` says **FITS** for the `test2` allocation
   ($11.50). The spend ledger is the main checkout's (`data/spend/ledger.jsonl`); `plan` reads what is left in it.
7. Env vars set (`ECOSIM_LLM_BASE_URL`, `ECOSIM_LLM_MODEL`, `ECOSIM_LLM_API_KEY`). The runner never prints the key.

## Commands

```
python3 ecosim_test2.py plan --steps 20                      # projection, no model calls
python3 ecosim_test2.py run --model <model> --prompt-commit <hash> --stages baseline
python3 ecosim_test2.py run --model <model> --prompt-commit <hash> --stages 4a      # stops here if 4a fails
python3 ecosim_test2.py run --model <model> --prompt-commit <hash> --stages 4b
python3 ecosim_test2.py run --model <model> --prompt-commit <hash> --stages 4c
python3 ecosim_test2.py run --model <model> --prompt-commit <hash>                  # or all of it at once
python3 ecosim_test2.py run --model <model> --prompt-commit <hash> --dev --out-dir results/test2-dev   # before the freeze only
```
Running stage by stage lets you look at the baseline (endings, steps, cost per session) before spending on the rest.
`--stages` is a subset of `baseline,4a,4b,4c,report`, never a reordering: a stage whose predecessor has not finished is
refused. A report (possibly partial) is written at the end of every run. Output files in `results/test2/`:
`<stage>.jsonl` (the session records), `<stage>.done.json` (written **only** when a stage finished with zero failed
sessions and its full requested count: its numbers, the exact `persona_ids`, the commit, its GPU dollars and, for edits,
the pilot's sample size), `<stage>.incomplete.json` (otherwise: why, and the counts; such a stage is never scored and a
re-run retries it), `<stage>.spend.json` (the ledger's GPU dollars spent on the stage, summed over invocations),
`run_log.jsonl` (append-only: one `start` and one `end` line per invocation, with time, arguments, commit, a
code-only dirty flag, the ledger balance before and after, and a snapshot of every stage's file counts), `report.md`,
`report.json`.

**Prompt freeze check.** Before any model stage (not for `--stages report`), `run` calls the verification in
`tools/freeze_prompt.py`:

| `docs/frozen_prompt.json` | Verification | Without `--dev` | With `--dev` |
|---|---|---|---|
| exists | passes | runs | runs (a frozen run; `--dev` changes nothing) |
| exists | fails | **refused** (exit 2), naming each drifted file, function or setting | **refused** the same way |
| missing | | **refused** (exit 2) | runs as a **dev run** |

A refusal happens before anything is written to `run_log.jsonl` and before any model call. To fix a drift, either
restore the named file to its frozen content or, if the change is intended, freeze again and record it in section 9
(a new freeze after a stage has run is a new run: the baseline's identity refuses a changed prompt commit).

A **dev run** is for trying the pipeline before the freeze, never for the registered test:

- its `start` line in `run_log.jsonl` has `"dev": true` and `"prompt_freeze": {"state": "dev"}` (a frozen run records
  the freeze's commit and content hash there), and the report's invocation table shows `DEV (not frozen)`;
- every stage any part of which ran in a dev invocation has `"dev": true` in its `.done.json` or `.incomplete.json`.
  The mark is written before the stage's first session and is kept when the stage is resumed later, also by a
  frozen run;
- a report that includes such a stage says **DEV RUN: NOT A PRE-REGISTERED RESULT** in its run status, lists the
  stages, has `"dev": true` in `report.json`, and its go-criteria line can never say that all criteria pass
  (`all_pass` is false).

For the registered run, use a fresh `results/test2/` (move a dev run's directory away first).

**Minimum n for 4a (A6).** Null symmetry needs at least 270 of its 300 pairs scored (90%) and determinism at least 45 of
50 after error pairs are dropped; fewer is "incomplete", not a pass, and go criterion 1 fails on it (so `n > 0` is not
enough). **Start-up refusal:** the runner compares every served page's `page_hash` (baseline pages and each edit's
pages) with `edits/manifest.json` and refuses to run if any differs.

## Projected cost (worst case: every pair count at its cap; `plan`)

15 steps per session, 1 call per step. Columns: the A2 planning figure $0.0003 per step; the meter's token prices
(4,000 prompt / 2,400 cached / 300 completion); GPU time at $0.00027 per step (2.1, at 16 or more calls in flight), the
real bill the meter charges. Edited re-runs are costed at a **reuse factor**, the share of a from-scratch session they
still cost. `plan` prints both cases:

| Reuse factor | Worst case (max of the three bases) | At GPU time | Fits $11.50? | Left for the checker |
|---|---|---|---|---|
| **0.5** (measured on a test edit, 3.2) | **$7.87** ($7.76 plan, $7.87 tokens, $6.99 GPU) | $6.99 | yes | **$3.63** ($4.51 on GPU time) |
| **1.0** (an early-exposure defect re-runs almost the whole session) | **$11.86** ($11.70 plan, $11.86 tokens, $10.53 GPU) | $10.53 | **no**, $0.36 over on the worst basis; yes on GPU time | **none** on the worst basis; $0.97 on GPU time |

The checker's cost comes out of the same `test2` allocation (`docs/checker.md`), so "left for the checker" is the
allocation minus this worst case. Per stage at reuse 0.5: baseline 500 sessions $2.25 / $2.28 / $2.03 (plan / tokens /
GPU); determinism 50, $0.23; null symmetry 300, $1.35; mechanical 100 pairs, $0.23; each defect (cap 250) $0.56; each
neutral edit (cap 300) $0.68, 25,875 calls in all. Sensitivities printed by `plan`: 20 steps per session (the smoke
measurement) $10.49; GPU time at only 10 calls in flight ($0.00064 per step) $16.56, which is why the 16-in-flight floor
is a precondition. Typical costs are lower: `rename-classes` is free (nobody is exposed), and pilots stop below the caps.
Assumptions to replace with measurements: steps per session (use the baseline's measured mean, `--steps`) and the reuse
factor. After the baseline finishes the runner projects every later stage from the **ledger's GPU dollars** spent during
the baseline stage divided by its sessions (cold starts and idle time included), not from the per-record token-priced
`usd`, which understates the bill.

## Budget behaviour

- Before each stage the runner computes the **cumulative** worst case: that stage plus every unfinished stage after it
  (pairs at the cap, measured GPU dollars per session, 0.5 for edits), and compares it with what is left in `test2`
  (the ledger already subtracts what was spent). The first stage's own cost fitting is not enough. If it does not fit, the run stops with status **needs_amendment** and
  prints the cheapest pre-registered section 0 fallback that would fit (invariance cap 300 to 200, then defect cap 250
  to 200, then baseline 500 to 400, then stop and ask). **Nothing is cut silently**: the fallback is applied only after
  you record it in section 9 and change the configuration.
- `BudgetExceeded` mid-stage stops the run: that stage is **incomplete** (its records stay), a partial report is written
  saying so, and the stage is not scored. Re-running resumes it.
- **Failed sessions** (a session that raised twice, so nothing was written for it) also make the stage **incomplete**:
  `<stage>.done.json` is never written for a stage with a failed session or short of its requested count, the counts go
  in `<stage>.incomplete.json`, the run stops there, and re-running retries exactly those personas. A failed edit session
  is not skipped in favour of the next persona.

## What each result means

| Status / line in the report | Meaning | What to do |
|---|---|---|
| `refusing to run: ... differ from the freeze` | A frozen file, function or setting changed since `docs/frozen_prompt.json` was written. Nothing ran. | Restore what the message names, or freeze again and record it in section 9. `--dev` does not get past this. |
| `refusing to run: docs/frozen_prompt.json not found` | The prompt is not frozen. Nothing ran. | Freeze first. Use `--dev` only for a trial run. |
| `DEV RUN: NOT A PRE-REGISTERED RESULT` | At least one stage in the report ran without a frozen prompt. | Do not read it as a result. Run the registered test in a fresh output directory after the freeze. |
| `stopped_4a` | Null symmetry failed or was unusable. The unedited crowd disagrees with itself in one direction, or more than 5% of sessions errored. No edit was run; no A/B result is interpreted. | Read the 4a block and the error counts. Fix the cause (a bug, an unreproducible server); a new run needs a recorded reason. |
| `needs_amendment` | A stage's worst case does not fit the budget left. | Decide on the fallback; record it in section 9; commit; re-run (finished stages are kept). |
| `incomplete` | Budget ran out inside a stage. | Decide whether to add budget (only the human can) or report as underpowered. |
| a verdict `unusable` | More than 5% of sessions on a side ended in `error` (A4). For an edit, side A counts the **baseline errors among the personas the edit attempted** (they are never forked, so they have no B session). Never interpreted. | Find the cause (server, timeouts) and **fix and record it first**. Only then delete that stage's files and re-run; `run_log.jsonl` shows the re-draw and the report flags it (`RE-DRAWN STAGES`). An unrecorded re-draw is a re-roll. |
| `incomplete (n of N required pairs run)` | An edit ran fewer pairs than its pilot asked for (budget or source ran dry). | Not a pass and not a fail. Re-run to completion or report. |
| `underpowered` | The pair cap bound the sample size. A "fail" or "inconclusive" there may be a missed effect. | Report as underpowered (section 4). |
| `pipeline check` | Zero discordant pairs on the first-step outcome. Counts as a pass for criterion 4 (A4) but says nothing about shopper sensitivity. Expected for `rename-classes`. | Nothing. |
| `Not run` list | A pre-registered piece has no data, so its Holm family is not scored and its go criterion fails as "not run". | Run the missing stage. |
| mechanical check fails | Plumbing problem: removing Add to cart did not lower the **add-to-cart rate** (A6; first step is not the scored outcome and is expected to stay put). | Stop. Do not read the defects. |
| `incomplete (n of 300 ...)` on 4a | Fewer than 270 null-symmetry pairs (45 of 50 for determinism) were scored. Not a pass. | Find why pairs were dropped; the run stops at 4a. |
| `low exposure: mostly unchanged sessions` | A neutral edit's exposed share is below 10%, so most B sessions are baseline copies and agreement is largely by construction. | Read the verdict with that in mind; it is next to the verdict on purpose. |
| 4d step-cap warning | More than 20% of baseline sessions hit the cap. | Explain to the human before going on (criterion 5). |
| pairing line: `unpaired`, `dropped` | Personas only on one side, and pairs dropped for errors. Always shown. | Check they are small. |

The go/no-go call is the human's; the report only reports it.

## Resuming, and how to stop safely

- **Stopping:** press Ctrl-C (or kill the process). Finished sessions are on disk, written one line at a time under a
  lock; a torn last line is the only damage possible, and `read_jsonl` would name it (delete that line). The spend
  meter reserves before every call, so a hard kill cannot overshoot the cap, though an in-flight reservation may
  stay open until the ledger is cleaned.
- **Resuming:** run the same command again. Finished stages (`.done.json` present) are never re-run; an unfinished stage
  continues from its `.jsonl` (the crowd runner skips session ids already there, so personas whose session failed are
  retried and nothing else is re-run; the baseline's identity file `baseline.jsonl.meta.json` refuses a changed model,
  prompt, store, seed, persona list or goals file).
- **Do not** change the model, the prompt commit, the goal file or any edit between a stage and its resume: the baseline
  identity refuses it, and every comparison in the report must share one model and one prompt commit (the scorer
  refuses a mixed comparison).
- **Starting over:** move `results/test2/` away (it is committed output; keep it) and run again. A new run spends
  new budget; the ledger counts it. Deleting a single stage's files and re-running it is a re-draw: see `unusable`
  above; the log and the report make it visible.
- GPU idle time and cold starts are not charged per session; keep the server warm, and stop it when the run ends.
