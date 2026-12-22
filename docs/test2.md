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
python3 ecosim_test2.py run ... --dev --out-dir results/test2-dev --n-baseline 60 --determinism-pairs 10 \
        --null-pairs 40 --mechanical-pairs 10 --pilot-pairs 10                                          # a small dev run
```
Running stage by stage lets you look at the baseline (endings, steps, cost per session) before spending on the rest.
`--stages` is a subset of `baseline,4a,4b,4c,report`, never a reordering: a stage whose predecessor has not finished is
refused. **Every invocation writes the report**, whatever `--stages` names (also `--stages 4b` alone). Its headline is
the most severe state present in the output directory: a stage left **incomplete** (by this or an earlier invocation)
beats a failed 4a, which beats `partial` (stages not yet run), which beats `complete`. So a report-only run over a
directory with an unfinished stage says `incomplete` and names the stage, never `partial`.

**Sizes.** `--n-baseline`, `--determinism-pairs`, `--null-pairs`, `--mechanical-pairs` and `--pilot-pairs` default to
the pre-registered sizes (500, 50, 300, 100, 100). `run` checks them before anything is written and **refuses any
size below its pre-registered minimum** (the message names each minimum) unless `--dev`. In a dev run the minimums
scale with the sizes given: 4a needs 90% of the pairs it asked for, the mechanical check needs its configured count,
and each edit's pilot minimum and cap scale with `--pilot-pairs` (pilot 10: defects 10 to 25 pairs, neutral edits 10
to 30). The report then says **REDUCED SIZES** with every reduced size and the scaled minimums, next to the dev
label. (Before this, a stage run short finished and was then scored "incomplete (10 of 100)".) The section 0
fallback "baseline 500 to 400" needs its amendment and a change to `REGISTERED_SIZES` in `test2.py`.

Output files in `results/test2/`:
`<stage>.jsonl` (the session records), `<stage>.done.json` (written **only** when a stage finished with zero failed
sessions and its full requested count: its numbers, the exact `persona_ids`, the commit, its GPU dollars and, for edits,
the pilot's sample size), `<stage>.incomplete.json` (otherwise: why, and the counts; such a stage is never scored and a
re-run retries it), `<stage>.spend.json` (the ledger's GPU dollars spent on the stage over all invocations: a copy, derived from the run
log), `run_log.jsonl` (append-only: one `start` and one `end` line per invocation, with time, arguments, sizes,
commit, a code-only dirty flag, the ledger balance before and after, and a snapshot of every stage's file counts;
and one `stage_start` and one `stage_end` line per stage worked on, each with the ledger balance), `report.md`,
`report.json`.

**Stage spend.** A stage's GPU dollars are read from the ledger for the intervals the run log records: each
`stage_start` (a first start or a resume) opens one at its balance, written to disk **before the stage's first
session**; the stage's `stage_end` closes it. An invocation killed inside a stage writes no end line, so its interval
closes at the next balance the log holds (the next invocation's `start`): what the killed process charged is in the
ledger and is counted. Nothing is held in the running process. (The rehearsal lost a killed invocation's GPU time
this way: $0.104 in the spend file against $0.161 in the ledger, which made the measured cost per session, and so
every later budget check, 34% low.) Ctrl-C still writes a `stage_end` with status `interrupted`.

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
still cost. **The dress rehearsal (2026-12-22) measured a reuse of 0.64 to 0.84, not the planned 0.5:** the three
defects and `paraphrase-copy` change the buy box, so 91 to 94% of shoppers are re-run from step 1 or 2. `plan` now
prints three columns (dollars on the worst of the three bases, which is token prices):

| Stage | Worst pairs | Reuse 0.5 | Reuse 0.8 | Reuse 1.0 |
|---|---|---|---|---|
| baseline | 500 | $2.280 | $2.280 | $2.280 |
| determinism | 50 | $0.228 | $0.228 | $0.228 |
| null-symmetry | 300 | $1.368 | $1.368 | $1.368 |
| remove-add-to-cart | 100 | $0.228 | $0.365 | $0.456 |
| each defect (3) | 250 | $0.570 | $0.912 | $1.140 |
| each neutral edit (3) | 300 | $0.684 | $1.094 | $1.368 |
| **Total** | | **$7.87** | **$10.26** | **$11.86** |
| Fits $11.50? | | yes | yes | **no**, $0.36 over |
| Left for the checker | | $3.63 | $1.24 | none |
| Total at GPU time (the real bill) | | $6.99 | $9.11 | $10.53 |

**Which cases fit the $11.50 allocation, plainly** (15 steps per session, every pair count at its cap):

- **Reuse 0.5 fits** ($7.87) with $3.63 left for the checker. The rehearsal says this case is too optimistic.
- **Reuse 0.8 fits** ($10.26), with **$1.24 left for the checker**. This is the case to plan on.
- **Reuse 1.0 does not fit** on the worst basis ($11.86, $0.36 over); it fits on GPU time alone ($10.53, $0.97 left).
- **At 20 steps per session** (the smoke measurement) reuse 0.5 fits ($10.49), **reuse 0.8 does not ($13.68)** and
  reuse 1.0 does not ($15.81). At 12 steps all three fit ($6.29, $8.21, $9.48). Steps per session matter as much as
  the reuse factor: run `plan --steps <the baseline's measured mean>` after the baseline.
- GPU time at only 10 calls in flight ($0.00064 per step) costs $16.56 even at reuse 0.5, which is why the
  16-in-flight floor is a precondition.

The rehearsal's own per-stage dollars are not in this table: they were measured with the per-stage spend files that
lost a killed invocation's GPU time (see "Stage spend"), so only its reuse range is carried over.

The checker's cost comes out of the same `test2` allocation (`docs/checker.md`), so "left for the checker" is the
allocation minus the worst case; 25,875 calls in all at reuse 0.5, 33,750 at 0.8. Typical costs are lower:
`rename-classes` is free (nobody is exposed, so no model call), and pilots stop below the caps.
Assumptions to replace with measurements: steps per session (use the baseline's measured mean, `--steps`) and the reuse
factor (the run measures it, below). After the baseline finishes the runner projects every later stage from the **ledger's GPU dollars** spent during
the baseline stage divided by its sessions (cold starts and idle time included), not from the per-record token-priced
`usd`, which understates the bill.

## Budget behaviour

- Before each stage the runner computes the **cumulative** worst case: that stage plus every unfinished stage after it
  (pairs at the cap, measured GPU dollars per session, and for edits the **measured reuse**), and compares it with what
  is left in `test2` (the ledger already subtracts what was spent). The measured reuse of a finished edit stage is its
  GPU dollars per session over the baseline's; the check uses the **highest** any finished edit stage in this output
  directory showed (edits differ, and the check is a worst case), and **0.8 before any edit stage has run**. The
  message says which it used; the report's exposure table lists each edit's measured reuse. The first stage's own cost fitting is not enough. If it does not fit, the run stops with status **needs_amendment** and
  prints the cheapest pre-registered section 0 fallback that would fit (invariance cap 300 to 200, then defect cap 250
  to 200, then baseline 500 to 400, then stop and ask). **Nothing is cut silently**: the fallback is applied only after
  you record it in section 9 and change the configuration.
- `BudgetExceeded` mid-stage stops the run: that stage is **incomplete** (its records stay), a partial report is written
  saying so, and the stage is not scored. Re-running resumes it.
- **Failed sessions** (a session that raised twice, so nothing was written for it) also make the stage **incomplete**:
  `<stage>.done.json` is never written for a stage with a failed session or short of its requested count, the counts go
  in `<stage>.incomplete.json`, the run stops there, and re-running retries exactly those personas. A failed edit session
  is not skipped in favour of the next persona. The message and the marker count three things separately: sessions
  that **failed**, sessions that **never started** (the crowd runner's failure breaker stopped the run first) and
  sessions that **completed**, e.g. `6 sessions failed (not written), 9 never started (the run stopped after repeated
  failures), 85 completed`. `failed_ids` names the failures the runner reported (its first five), `missing_ids`
  every persona with no session on disk.

## Baseline errors: one rule (A4, A6)

Two different things, handled in one way each, everywhere:

| Baseline session | In an edit's pairs? | What the edit stage does | Where it shows |
|---|---|---|---|
| **ended in an error** (`outcome.end == "error"`) | **Excluded.** No B session, never re-run. | Counts toward A4's 5% cutoff of every comparison that would have used it (A6), so enough of them make the edit `unusable`. | Exposure table, "Baseline ended in an error (excluded)"; the verdict's pairing line. |
| logged an **error on a step** and went on (the page refused an action, e.g. a blocked click) | **Kept.** It is an ordinary session. | The error step is **replayed** on the edited page like any other step. If the page refuses the action again and the shopper then sees the same page, nothing is re-run. Only if the error does not repeat is the shopper re-run from that step. | Exposure table, "Re-run from a baseline error step" (expected 0). |

Why: A4 drops a pair only when a session **ended** in an error, and A6 counts those toward the cutoff. A session
that merely hit a refused action is valid data on both sides, and a from-scratch B session with the same seed would
hit the same refusal. Re-running it with the model (what the runner did before) cost calls for shoppers who never saw
the change and let server noise into a "never exposed" pair. **An edit nobody sees (`rename-classes`) therefore makes
zero model calls**; the exposure table's "Model calls" column shows it. "Never exposed" now counts baseline copies
exactly (records with no step of their own), so a re-run session is never listed as never exposed.

The executor also no longer produces the error the rehearsal saw: controls under the open cart drawer are not offered
(`docs/reader.md` section 8), and a blocked click fails at once instead of after 5 s (`docs/actions.md` section 5).

## What each result means

| Status / line in the report | Meaning | What to do |
|---|---|---|
| `refusing to run: ... differ from the freeze` | A frozen file, function or setting changed since `docs/frozen_prompt.json` was written. Nothing ran. | Restore what the message names, or freeze again and record it in section 9. `--dev` does not get past this. |
| `refusing to run: docs/frozen_prompt.json not found` | The prompt is not frozen. Nothing ran. | Freeze first. Use `--dev` only for a trial run. |
| `DEV RUN: NOT A PRE-REGISTERED RESULT` | At least one stage in the report ran without a frozen prompt. | Do not read it as a result. Run the registered test in a fresh output directory after the freeze. |
| `stopped_4a` | Null symmetry failed or was unusable. The unedited crowd disagrees with itself in one direction, or more than 5% of sessions errored. No edit was run; no A/B result is interpreted. | Read the 4a block and the error counts. Fix the cause (a bug, an unreproducible server); a new run needs a recorded reason. |
| `needs_amendment` | A stage's worst case does not fit the budget left. | Decide on the fallback; record it in section 9; commit; re-run (finished stages are kept). |
| `incomplete` | A stage is unfinished: the budget ran out inside it, sessions failed, or the run was killed (the message says which, and names the stage). Also the headline of any later run, a report-only one included, until the stage finishes. | Budget: decide whether to add budget (only the human can) or report as underpowered. Otherwise fix the cause and run the stage again. |
| `refusing to run: sizes below the pre-registered minimums` | A size is below its registered value and `--dev` was not given. Nothing ran. | Use the registered sizes, or `--dev` for a trial. |
| `REDUCED SIZES` | A dev run with sizes below the registered ones; its minimums were scaled. | Do not read it as a result. |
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
