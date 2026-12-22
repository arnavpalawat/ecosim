# One command: compare a page with an edited version of it

`ecosim_compare.py` takes a local store and one or more page edits, runs the simulated crowd on the original and on
each edited page, and writes a report with a verdict per edit. Code: `ecosim/evaluation/compare.py`. Tests:
`tests/evaluation/test_compare.py` (quick, fake backend) and `tests/evaluation/test_compare_e2e.py` (slow, real
browser, scripted model).

**Every result is about simulated shoppers on a local store copy** ("mock store, simulated shoppers, no human
data"). It is an ad-hoc comparison, not one of the pre-registered tests, and it has never been run on a model.

## The command

```
export ECOSIM_LLM_BASE_URL=... ECOSIM_LLM_MODEL=... ECOSIM_LLM_API_KEY=...
python3 ecosim_compare.py --store stores/tamsin-hollow --edit my.edit.js [--edit other.edit.js ...] \
    --out results/compare/<name>/ --max-usd 4.00 [--noise-check] [--pairs 300] [--seed 0] \
    [--entry /products/x.html] [--allocation adhoc] [--concurrency 32] [--dev]
python3 ecosim_compare.py --print-serve-commands      # deploy, warm-up and stop commands; runs nothing
```

One run does the following, in this order. Running the same command again continues where it stopped.

| Stage | What | Sessions |
|---|---|---|
| checks | Nothing is spent until all pass (below). The plan is printed. | none |
| `baseline` | `--pairs` personas, sampled from the store's `goals.json` with `--seed`, on the unedited page | `--pairs` (300) |
| `edit:<name>` | One stage per `--edit`, in order, on the same personas. Each shopper is re-run only from the step where the edit first comes into view (`compare_edit`); one who never sees it keeps the baseline session. The first 100 pairs are a pilot; the pair count is then set from the pilot's direction-blind discordance (`stopping.run_pilot_then_fixed`, 100 to 250 pairs) and the rest are run. No early stopping. | 100 to 250 pairs each |
| `noise-check` | Only with `--noise-check`: the first 100 personas again on the unedited page with seed + 1 | 100 |
| report | `report.md` and `report.json` in `--out` | none |

### Checks before spending

1. `--store` is a local directory. A URL is refused: the command never touches a live store.
2. The store loads and validates (`store.validate`).
3. The prompt matches `docs/frozen_prompt.json` (`tools/freeze_prompt.py`'s verification). If the prompt drifted the
   run is refused, with or without `--dev`. If there is no freeze record the run needs `--dev` and every stage it
   touches is labelled a dev stage in the report.
4. The output directory was started under the same store, goals, seed, `--pairs`, entry page, model, prompt commit
   and edit files (`run.json`). Otherwise the run is refused. Adding a new `--edit` is allowed.
5. Each edit passes the edit guard (`variants.check_edit`: visible to humans, no hidden text, no invented facts) and
   changes at least one element or section of what the page reader sees. An edit the reader cannot see (a purely
   visual change such as `rename-classes`) is refused, because no shopper could be exposed to it.
6. The worst case of everything still to run fits `--max-usd` and what the allocation has left. The refusal says what
   limit or `--pairs` would fit.
7. The endpoint answers `GET /models` and serves `ECOSIM_LLM_MODEL`. This is the first request, so it pays the cold
   start; that time is charged to the run.

A refusal exits with code 2 and is still logged in `run_log.jsonl`.

### Budget

- GPU time is charged through the spend meter (`ecosim/infrastructure/spend.py`) to `--allocation`. The default,
  `adhoc`, is added through the meter's `allocations` argument. It is outside the pre-registered $20 and
  `spend.ALLOCATIONS` is not edited. Naming a pre-registered allocation (for example `--allocation reserve`) charges
  that one and can never raise its cap.
- `--max-usd` is the total for the output directory across all invocations. The meter's cap is set to it, so a
  model call that would cross it raises `BudgetExceeded` and the stage is left incomplete.
- Before each stage its worst case is compared with what is left. If it does not fit, the run stops there with status
  `budget_stop` and nothing of that stage runs. After the baseline, the worst case uses the ledger's measured GPU
  dollars per baseline session.
- The crowd runner's failure breaker applies (10 failed sessions, or more than 5% once 40 started).
- To continue after a stop, run the same command with a higher `--max-usd`.

### Resuming

A finished stage has `<stage>.done.json` and is never run again. An unfinished stage continues from its `.jsonl`
(session ids already there are skipped). `run_log.jsonl` gets a `start` and an `end` line per invocation. Deleting a
stage's files and running again is a re-draw, and the report flags it (`RE-DRAWN STAGES`). In a dev run the prompt
commit is the current commit, so committing between a run and its resume makes the resume refuse; a frozen run
records the freeze's commit and is not affected.

### The model server

The command does not deploy or stop anything. `--print-serve-commands` prints the deploy, warm-up and stop commands
of `docs/serving.md` for the configured model. The stop command is printed at the end of every run and on every
failure. Deploying stays a deliberate human or lead action.

## Worked example

```
python3 ecosim_compare.py --store stores/tamsin-hollow --edit stores/tamsin-hollow/edits/hide-price.edit.js \
    --out results/compare/hide-price/ --max-usd 4.50 --noise-check
```
prints the plan, then runs 300 baseline sessions, 100 pilot pairs of `hide-price`, the rest of its pairs (up to 250),
100 noise-check sessions, and writes `results/compare/hide-price/report.md`. If it is interrupted, the same command
continues it.

## Reading the report

- **Verdict (per edit).** One of five fixed sentences: simulated shoppers took a first purchase step MORE often,
  LESS often, no detectable difference, not interpreted (more than 5% errors on a side), or not scored (the stage
  did not finish). It is decided on the first-step rate by a two-sided exact McNemar test at 0.05, with Holm's
  correction across the edits in the report. "No detectable difference" is not evidence that the pages are equal.
- **First-step rate and add-to-cart rate.** Paired difference (edited minus original), a 95% paired-bootstrap interval
  (nominal; coverage not checked) and the exact p-value. Add to cart is a secondary outcome, not adjusted.
- **Exposure and the exposed-only effect.** How many edited sessions had the change in view, and the difference among
  those pairs. The exposed-only number is descriptive: it never decides the verdict.
- **Noise check.** The difference between two runs of the identical page, and the share of shoppers whose outcome
  changed. Read each edit's difference against it. If it was skipped the report says so. Run it: the 2.5 smoke test
  found that a repeat with the same seeds gave different paths.
- **Funnel.** Rates per page version over all sessions, then per section how many sessions were in it and how many
  left from it.
- **Cost, provenance.** GPU dollars and seconds per stage from the ledger; commits, model, prompt hash, seeds, edit
  hashes and the invocation log.

## What it does not show

The report carries this block verbatim:

- The simulator has not been validated against real visitors.
- A simulated difference is a hypothesis to test with real traffic, not a prediction.
- This is an ad-hoc comparison of simulated sessions, not one of the pre-registered tests.
- The page reader sees text and layout, not pixels: a purely visual edit is invisible to it.

It also states the overall verdict of `results/rung0-report.json` if that file exists, and otherwise that the
simulator's own tests have not been run. The report writer refuses to write prose that says what customers, visitors
or sales "will" do (`assert_conservative`).

## Cost of a typical run (projected, not measured)

No compare run has been made on a model. These figures come from the two smoke tests: $0.00027 of GPU time per step
at 16 calls in flight and 268 calls per minute (`results/2.1-smoke.md`); 20 steps per session, 131 s cold start
(`results/2.1-smoke.md`, `results/2.5-smoke.md`). The worst case assumes every session reaches the 20-step cap, an
edited re-run costs as much as a fresh session, the edit runs to its 250-pair cap, and $0.000304 per step (the
largest of the planning figure, token prices and GPU time). The expected case uses $0.00027 per step and half the
cost for edited re-runs (measured on a test edit in 3.2). Both add $0.30 for one cold start and the 120 s idle tail.

| Run (defaults, `--pairs 300`) | Sessions | Calls, worst | Dollars, worst | Dollars, expected | Minutes, worst |
|---|---|---|---|---|---|
| One edit | 300 + 250 | 11,000 | $3.64 | $2.59 | 45 |
| One edit with `--noise-check` | 300 + 250 + 100 | 13,000 | $4.25 | $3.13 | 53 |
| Each further edit | + 250 | + 5,000 | + $1.52 | + $0.68 | + 19 |

So `--max-usd 3.00` with the defaults is refused; a one-edit run needs `--max-usd 3.64` or `--pairs` about 245.
The 2.5 smoke run, at 10 calls in flight, cost $0.00064 per step: below 16 in flight the same run costs more than
twice the expected figure, and the meter stops it at `--max-usd`.
