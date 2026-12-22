# Test 1 runbook: OPeRA step prediction (micro-phases 5.4 and 5.5)

Label for every number: **OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history.**
OPeRA is research-only. Nothing here commits OPeRA data. Result rows hold ids, types and numbers, no page content.
Authority: `docs/PREREGISTRATION.md` section 3 and amendments A1 to A4. Code: `ecosim/evaluation/opera_replay.py`,
`ecosim/evaluation/baselines.py`, CLI `ecosim_replay.py`. Tests: `tests/evaluation/test_opera_replay.py`, `test_baselines.py`.

## What the harness does

- **Sample** (`ecosim_replay.py sample`, about 70 s of CPU): for each user, up to 20 uniformly random mapped steps
  (`random.Random("20261222|<user>")`), plus every `leave` and `click_purchase` step, de-duplicated and tagged
  `uniform` and/or `rare`. Written to `data/opera/test1_sample.json` (local, licence label, hash). It also stores the
  baselines' fit (transition counts over the **tuning users'** whole step pool).
  Real counts: **test users 44: pool 21,565 steps, uniform 845, rare 561, overlap 35, total 1,371.** Tuning users
  10: pool 3,184, uniform 196, rare 133, total 319. (A4's "about 1,441" assumed 880 uniform steps; some users have fewer
  than 20 steps.) The A4 counts are asserted when the sample is built.
- **One step**: persona from the user's survey (`from_survey`; none when the survey is empty), the true history
  (`history_items`), the true page through the reader at the **8,000-token cap**, `build_messages` with no previous
  state, `step_schema` (static mode, `can_go_back` = "there is earlier history"), greedy, `max_tokens` 700, then
  `predicted_type`. Invalid output (bad JSON, bad action, a click on an element not on the page) is a row with
  `pred: null`: **counted wrong, never excluded.**
- **History line for a scroll** reads `scroll_to section "down 300px"` (the recorded direction and pixels). This is
  the one choice the prompt contract did not fix; it is frozen with the prompt commit.
- **Run**: asyncio plus a thread pool of `--concurrency` (default 32; refuses below 16, A2). Appends one JSON line per
  step under a file lock, **resumes** by skipping keys already in the file, stops cleanly on `BudgetExceeded` (exit 3,
  prints steps remaining) and after 20 consecutive transport failures. Every start, resume and end is logged in
  `<out>.log.jsonl`. It **refuses to start without `--prompt-commit`** (git hash, 7 to 40 hex digits). For
  `--sample tuning` the CLI fills in the current short hash if you omit it.
- **Baselines** B0 to B3 are computed from the sample file, no model. B4 is a replay of the picked model with
  `--variant no_persona`.
- **Score**: macro recall over six classes (primary), uniform accuracy, per-class recall, leave and purchase
  precision (uniform only), recall and F1, exact match on the matchable subset with its share, invalid rate, $/step,
  s/step; BCa cluster-bootstrap intervals over users labelled "95% nominal; about 91% coverage in simulation";
  paired-swap permutation tests; the decision rule with its inputs shown.

## Commands, in order

Environment for model calls (the key is never printed; on macOS python.org builds also
`export SSL_CERT_FILE=/etc/ssl/cert.pem`):

```
export ECOSIM_LLM_BASE_URL=https://<workspace>--ecosim-vllm-serve.modal.run/v1
export ECOSIM_LLM_MODEL=<the served model name>
export ECOSIM_LLM_API_KEY=<key>
PY=/path/to/.venv/bin/python
```

1. **Build the sample** (CPU only): `$PY ecosim_replay.py sample`. Check counts match the numbers above.
2. **Baselines on tuning users** (free, no model): `$PY ecosim_replay.py score --sample tuning --n-boot 2000 --n-perm 1000`.
3. **Prompt development, tuning users only**, allocation `test1-dev` ($1). Tiny runs first:
   `$PY ecosim_replay.py run --model qwen3-8b --sample tuning --limit 50 --allocation test1-dev`
   then `score --sample tuning --models qwen3-8b`. Inspect invalid-output rate and the per-class table; change the
   prompt (`ecosim/cognition/prompts.py` is outside this lane: the lead edits it); repeat. To rerun after a prompt
   change, move the old file aside (`results/test1-dev/<label>-full.jsonl`), since a resume skips finished keys.
   A full tuning pass is 319 steps, about $0.29 (arithmetic below), so about three full passes fit in $1.
4. **Freeze.** Commit the prompt and settings. Record the commit hash in `docs/PREREGISTRATION.md` section 9 (and the
   measured cost per step, any scope cut). Only then run the test users.
5. **Test runs**, allocation `test1-runs` ($5), one model at a time (serve the model first, below). The sample is
   the same 1,371 steps for each:
   ```
   $PY ecosim_replay.py run --model qwen3-30b-a3b --variant full --sample test --allocation test1-runs --prompt-commit <hash>
   $PY ecosim_replay.py run --model qwen3-8b      --variant full --sample test --allocation test1-runs --prompt-commit <hash>
   ```
   Outputs: `results/test1/<label>-full.jsonl`. The label is only a file name: `ECOSIM_LLM_MODEL` selects the
   model served. Do not change prompts or settings between the runs.
6. **Score, pick**: `$PY ecosim_replay.py score --sample test --models qwen3-30b-a3b qwen3-8b --out results/test1/report-pre-b4.md`.
   The report gives the pick (step 4 of the rule) and "persona check: pending". Then run **B4**, the picked model with
   `--variant no_persona` (same allocation, same commit), and score again with `--b4-model <picked label>`:
   `$PY ecosim_replay.py run --model <picked> --variant no_persona --sample test --allocation test1-runs --prompt-commit <hash>`
   `$PY ecosim_replay.py score --sample test --models qwen3-30b-a3b qwen3-8b --b4-model <picked> --out results/test1/report.md`.
   If B4's cost does not fit the remaining allocation, see "On a budget stop".
7. Stop the Modal app when done: `modal app stop ecosim-vllm`.

## Expected calls and projected cost

Meter prices (`spend.Prices`, per million tokens): uncached prompt $0.10, cached prompt $0.01, completion $0.40.
Assume a step sends about 8,000 prompt tokens (the page cap; the system text, persona and history add roughly 700
more) and generates about 300 completion tokens (A2's measurement; `max_tokens` is 700).

- Per step, nothing cached (pages differ from step to step, so only the short system prefix is shared; this is the
  conservative figure): 8,000 x $0.10/M = $0.00080, plus 300 x $0.40/M = $0.00012, total **$0.00092**. With the
  roughly 700 extra tokens: $0.00098.
- **Test run: 1,371 steps.** One model: 1,371 x $0.00092 = $1.26 (to $1.34).
- **Three runs** (two models plus B4): 4,113 calls, 4,113 x $0.00092 = **$3.78** (to $4.03 at 8,700 tokens). This is inside the $5
  `test1-runs` allocation, with about $1 of headroom. A3 estimated about $4 for 1,436 x 3 runs; the sample is smaller
  than that.
- **Dev:** 319 tuning steps x $0.00092 = $0.29 per full pass; a 50-step smoke is $0.05.
- **Does it project over $5? No.** If a measured cost does come in over, the A1 fallback order applies, each step
  recorded in section 9 before running: uniform sample 20 to 15 steps per user (about 211 fewer steps, about 15%
  off, estimated from the per-user pool sizes), then 10; then cap the rare set at 300 steps at random with the split
  seed; then stop and ask the human.
- **Not in these figures:** GPU cold starts and idle time (about $0.16 per cold start, charged to the `reserve`
  allocation by the runner, not by `run`). Two models mean at least two bring-ups.
- **Flag for the lead: the meter charges the same per-token prices for every model.** Rule 4 picks "the cheapest
  eligible by measured $/step". With identical prices the $/step difference between Qwen3-8B and the 30B comes only
  from token counts, which are nearly equal, so the pick would be driven by noise. Before the test runs, set
  per-model prices through `ECOSIM_PRICE_PROMPT`, `ECOSIM_PRICE_CACHED`, `ECOSIM_PRICE_COMPLETION` (calibrated from
  each model's GPU $/hour and measured tokens per hour) and record them in section 9. This is a pre-registration decision, not mine.

## Serving Qwen3-8B with `scripts/modal_vllm.py`

- **Repo id: `Qwen/Qwen3-8B`** (bf16; the card sits under the Qwen organization on Hugging Face). An FP8 build also
  exists under the same organization, `Qwen/Qwen3-8B-FP8`; the 8B in bf16 is about 16 GB and fits one H100 with room
  for 8,000-token prompts. I confirmed both pages exist and are under `Qwen`; the pages do not say "official" in words,
  so verify the organization badge yourself. The existing script serves FP8 for the 30B, so `-FP8` is the closest match
  for like-for-like prefill speed; either is acceptable if recorded in section 9.
- **Non-thinking mode.** Qwen3-8B is a hybrid model. The card says `enable_thinking=False` is a hard switch: no
  `<think>` block. `scripts/modal_vllm.py` does **not** pass it, and `llm_client.complete` sends no
  `chat_template_kwargs`. Options (the script is outside this lane; I did not edit it):
  1. Add `"--default-chat-template-kwargs", '{"enable_thinking": false}'` to the `vllm serve` command in `serve()`
     (documented in vLLM's reasoning-outputs docs for Qwen3, per search results; check that vLLM 0.35.0 accepts it
     with `--help` before the run). This is the clean way.
  2. Without it, the JSON-schema constraint (`response_format`) forces the first token to start the JSON object, so no
     `<think>` text can be emitted; but the template would still be in thinking mode, which is not the pre-registered
     "non-thinking mode". Prefer option 1.
- Deploy: `ECOSIM_VLLM_MODEL=Qwen/Qwen3-8B-FP8 ECOSIM_VLLM_MAX_LEN=16384 python -m modal deploy scripts/modal_vllm.py`
  (after `modal run scripts/modal_vllm.py::download_weights`, which reads the same env var), then
  `export ECOSIM_LLM_MODEL=Qwen/Qwen3-8B-FP8`. The app name `ecosim-vllm` is shared, so deploying the 8B replaces the
  30B: run one model's whole test sample before swapping. 16,384 context holds the 8,000-token page plus 700 output.
- Smoke before spending: `ecosim_replay.py run ... --sample tuning --limit 16 --allocation test1-dev`.

## On a budget stop

`run` exits 3 and prints `STOPPED: budget ...; N steps remain`. The finished rows are kept.
1. Do not raise the cap and do not edit the ledger. A run that would exceed its allocation is reported as incomplete
   or underpowered (section 0).
2. Report the stop, the rows written and the remaining count to the human.
3. Apply the A1 fallback only if the human agrees, recording it in section 9 first: the sample file is regenerated
   with fewer uniform steps per user (`UNIFORM_PER_USER` in `opera_replay.py`), the same output file is reused (finished
   keys that are still in the new sample are kept; `score` ignores rows outside the sample), and the run is resumed.
   If a model's run is incomplete, `score` uses only steps every predictor has and prints how many were dropped;
   do not interpret it as complete.
4. A restart (`run` again) after an infrastructure failure is allowed and logged; changing the prompt or settings is not.

## Decisions and tensions to know about

- **`back` has only 5 true steps in the test sample** (pool: 131; the sample takes up to 20 uniform steps per user, and
  scrolling is 78% of the pool). The merge into `other` is decided on the pool counts (as A4 reports: no class under
  20), so `back` stays a class, but its recall rests on 5 steps and carries a sixth of the primary metric. `search` has
  25. The report lists classes with under 20 scored steps. If the lead wants the merge decided on the sample instead,
  `back` merges into `other`; that needs a section 9 entry before the run. `score` takes the pool basis by default
  from the CLI (`merge_counts`).
- Baselines B1 and B3 predict `scroll_to` for every step on tuning users (B3's table never overtakes the 78% scroll
  prior), so B3 equals B1 in practice. The usable rule still tests both.
- B2 on a session's first step predicts B1's type.
- Results files carry session and user ids (opaque UUIDs). Treat `results/test1*/` as derived OPeRA data: do not commit
  until the lead says so.
