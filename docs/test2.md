# Test 2 runbook (micro-phases 4.2-4.4)

One command runs the whole pre-registered mock-store test (`docs/PREREGISTRATION.md` section 4, amendments A2-A4) in
the right order and writes `results/test2/report.md` and `report.json`. Code: `ecosim/evaluation/test2.py`;
CLI: `ecosim_test2.py`. Scoring definitions: `docs/scoring.md`. The lead triggers the real run.

## What it runs, in order

| Stage | What | Pairs |
|---|---|---|
| baseline | 500 sampled personas on the unedited store (the A side of everything) | 500 sessions |
| 4a determinism | the first 50 personas again, same page and same seeds | 50 |
| 4a null symmetry | the first 300 personas again on the unedited page with **fresh** seeds, paired with their baseline sessions. **If it fails (or is unusable), nothing else runs.** | 300 |
| 4b mechanical | `remove-add-to-cart`, fixed | 100 |
| 4b defects | `hide-price`, `vague-cta`, `pricing-below-fold`: 100-pair pilot, direction-blind sample size, cap 250 | 100 to 250 each |
| 4c neutral | `paraphrase-copy`, `reorder-footer`, `rename-classes`: same flow, cap 300 | 100 to 300 each |
| report | 4d (endings and coherence from the baseline), scorer verdicts, `go_no_go`, markdown and JSON | |

Every edit uses `compare_edit` on the **same personas in the same order** (the baseline file's order, from the front):
the first 100 of one edit's pairs are the first 100 of every other's. The edit names and roles are read from
`stores/tamsin-hollow/edits/manifest.json`.

## Frozen before the run (part of what is fixed)

- **Persona sample:** `sample(500, seed 20261222, goals)`; session seed 0 (baseline and determinism re-run), seed 1
  (null-symmetry re-run).
- **Goals:** `stores/tamsin-hollow/goals.json` (10 first-person goals with optional budget hints and weights, loaded
  with `ecosim.world.store.load_goals`). It is frozen by its commit: **commit nothing to it after the prompt freeze**, and
  the report records the commit hash the run used.
- **Edits:** the seven edits and their page hashes in `edits/manifest.json` (4.1).
- **Prompt and model:** the prompt by its commit hash (`--prompt-commit`), the model by Test 1's pick (or the documented
  fallback, Qwen3-30B-A3B-Instruct-2507, if Test 1 could not run).

## Preconditions (check all before `run`)

1. The model is the one **Test 1 picked** (pre-registration section 0: Test 2 runs once, on the picked model), or the
   documented fallback. `ECOSIM_LLM_MODEL` equals `--model` (the command refuses otherwise).
2. The shopper prompt is frozen and its commit hash is entered in section 9.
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
```
Running stage by stage lets you look at the baseline (endings, steps, cost per session) before spending on the rest.
`--stages` is a subset of `baseline,4a,4b,4c,report`, never a reordering: a stage whose predecessor has not finished is
refused. A report (possibly partial) is written at the end of every run. Output files in `results/test2/`:
`<stage>.jsonl` (the session records), `<stage>.done.json` (written when a stage finishes: its numbers and, for edits, the
pilot's sample size), `report.md`, `report.json`.

## Projected cost (worst case: every pair count at its cap; `plan`)

15 steps per session, 1 call per step, an edited re-run at 0.5 of a from-scratch session (3.2). Columns: the A2 planning
figure $0.0003 per step; the meter's token prices (4,000 prompt / 2,400 cached / 300 completion); GPU time at
$0.00027 per step (2.1, at 16 or more calls in flight).

| Stage | Worst pairs | Calls | $ @0.0003 | $ @tokens | $ @GPU |
|---|---|---|---|---|---|
| baseline | 500 | 7,500 | 2.250 | 2.280 | 2.025 |
| determinism | 50 | 750 | 0.225 | 0.228 | 0.203 |
| null symmetry | 300 | 4,500 | 1.350 | 1.368 | 1.215 |
| remove-add-to-cart | 100 | 750 | 0.225 | 0.228 | 0.203 |
| hide-price, vague-cta, pricing-below-fold | 250 each | 1,875 each | 0.562 each | 0.570 each | 0.506 each |
| paraphrase-copy, reorder-footer, rename-classes | 300 each | 2,250 each | 0.675 each | 0.684 each | 0.608 each |
| **Total** | | **25,875** | **7.76** | **7.87** | **6.99** |

**It fits the $11.50 allocation** (worst case $7.87). Sensitivities (printed by `plan`): 20 steps per session (the smoke
measurement) $10.49, still fits; **no reuse at all** (every edit from scratch) $11.86, does not fit; GPU time at only 10
calls in flight ($0.00064 per step) $16.56, does not fit, which is why the 16-in-flight floor is a precondition.
Typical costs are lower: `rename-classes` is free (nobody is exposed), and pilots stop below the caps.
Assumptions to replace with measurements: steps per session (use the baseline's measured mean, `--steps`), and the
reuse factor 0.5 (from 3.2). After the baseline finishes the runner projects every later stage from the **measured
dollars per session** in the baseline records, not from these figures.

## Budget behaviour

- Before each stage the runner computes its worst case (pairs at the cap, measured dollars per session, 0.5 for edits)
  and compares it with what is left in `test2`. If it does not fit, the run stops with status **needs_amendment** and
  prints the cheapest pre-registered section 0 fallback that would fit (invariance cap 300 to 200, then defect cap 250
  to 200, then baseline 500 to 400, then stop and ask). **Nothing is cut silently**: the fallback is applied only after
  you record it in section 9 and change the configuration.
- `BudgetExceeded` mid-stage stops the run: that stage is **incomplete** (its records stay), a partial report is written
  saying so, and the stage is not scored. Re-running resumes it.

## What each result means

| Status / line in the report | Meaning | What to do |
|---|---|---|
| `stopped_4a` | Null symmetry failed or was unusable. The unedited crowd disagrees with itself in one direction, or more than 5% of sessions errored. No edit was run; no A/B result is interpreted. | Read the 4a block and the error counts. Fix the cause (a bug, an unreproducible server); a new run needs a recorded reason. |
| `needs_amendment` | A stage's worst case does not fit the budget left. | Decide on the fallback; record it in section 9; commit; re-run (finished stages are kept). |
| `incomplete` | Budget ran out inside a stage. | Decide whether to add budget (only the human can) or report as underpowered. |
| a verdict `unusable` | More than 5% of sessions on a side ended in `error` (A4). Never interpreted. | Find the cause (server, timeouts), delete that stage's `.jsonl` and `.done.json`, re-run. |
| `incomplete (n of N required pairs run)` | An edit ran fewer pairs than its pilot asked for (budget or source ran dry). | Not a pass and not a fail. Re-run to completion or report. |
| `underpowered` | The pair cap bound the sample size. A "fail" or "inconclusive" there may be a missed effect. | Report as underpowered (section 4). |
| `pipeline check` | Zero discordant pairs on the first-step outcome. Counts as a pass for criterion 4 (A4) but says nothing about shopper sensitivity. Expected for `rename-classes`. | Nothing. |
| `Not run` list | A pre-registered piece has no data, so its Holm family is not scored and its go criterion fails as "not run". | Run the missing stage. |
| mechanical check fails | Plumbing problem: removing Add to cart did not change outcomes. | Stop. Do not read the defects. |
| 4d step-cap warning | More than 20% of baseline sessions hit the cap. | Explain to the human before going on (criterion 5). |
| pairing line: `unpaired`, `dropped` | Personas only on one side, and pairs dropped for errors. Always shown. | Check they are small. |

The go/no-go call is the human's; the report only reports it.

## Resuming, and how to stop safely

- **Stopping:** press Ctrl-C (or kill the process). Finished sessions are on disk, written one line at a time under a
  lock; a torn last line is the only damage possible, and `read_jsonl` would name it (delete that line). The spend
  meter reserves before every call, so a hard kill cannot overshoot the cap, though an in-flight reservation may
  stay open until the ledger is cleaned.
- **Resuming:** run the same command again. Finished stages (`.done.json` present) are never re-run; an unfinished stage
  continues from its `.jsonl` (the crowd runner skips session ids already there; the baseline's identity file
  `baseline.jsonl.meta.json` refuses a changed model, prompt, store or seed).
- **Do not** change the model, the prompt commit, the goal file or any edit between a stage and its resume: the baseline
  identity refuses it, and every comparison in the report must share one model and one prompt commit (the scorer
  refuses a mixed comparison).
- **Starting over:** move `results/test2/` away (it is committed output; keep it) and run again. A new run spends
  new budget; the ledger counts it.
- GPU idle time and cold starts are not charged per session; keep the server warm, and stop it when the run ends.
