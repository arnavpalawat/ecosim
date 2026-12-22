# Test 1 runbook: OPeRA step prediction (micro-phases 5.4 and 5.5)

Label for every number: **OPeRA, 54 Amazon shoppers, research data; step-level prediction under true history.**
This is section 6's sentence with the user count as amended by A1 (section 6 says 51; the files hold 54). The report prints
it under the title and under every table, with the note "as amended by A1".
OPeRA is research-only. Nothing here commits OPeRA data. Result rows hold ids, types and numbers, no page content.
Authority: `docs/PREREGISTRATION.md` section 3 and amendments A1 to A4. Code: `ecosim/evaluation/opera_replay.py`,
`ecosim/evaluation/baselines.py`, CLI `ecosim_replay.py`. Tests: `tests/evaluation/test_opera_replay.py`, `test_baselines.py`.

## What the harness does

- **Sample** (`ecosim_replay.py sample`, about 70 s of CPU): for each user, up to 20 uniformly random mapped steps
  (`random.Random("20261222|<user>")`), plus every `leave`, `click_purchase` and `back` step (the rare set; `back` was added because its 5 sampled steps would have carried a sixth of macro recall), de-duplicated and tagged
  `uniform` and/or `rare`. Written to `data/opera/test1_sample.json` (local, licence label, hash). It also stores the
  baselines' fit (transition counts over the **tuning users'** whole step pool).
  Real counts: **test users 44: pool 21,565 steps, uniform 845, rare 692 (249 leave + 312 purchase + 131 back), overlap
  40, total 1,497.** Tuning users 10: pool 3,184, uniform 196, rare 153, overlap 10, total 339. (Some users have fewer
  than 20 steps, so uniform is below 880.) The pool and rare counts are asserted when the sample is built. Sample hash
  (in `data/opera/test1_sample.json`): it covers the test and tuning entries, the baselines' fit (counts, and the
  10 users and 133 sessions it was fit on), the sample seed and the split's hash (A6). The entries and the fit did not
  change when the hash was widened (checked entry by entry against the old file: same keys, order, types, tags): the
  old value was `ad5521987c80...`, the new one is `37572b6278fe...`. A sample file from before the change is refused
  with "rebuild it" (`ecosim_replay.py sample`, under a second when the loader's cache is warm).
- **One step**: persona from the user's survey (`from_survey`; none when the survey is empty), the true history
  (`history_items`), the true page through the reader at the **8,000-token cap**, `build_messages` with no previous
  state, `step_schema` (static mode, `can_go_back` = "the step is not the session's first recorded row"), greedy,
  `max_tokens` 700, then `predicted_type`. **One prediction per step:** the client is called with `content_retry=False`, so
  an invalid reply (bad JSON, bad action, a click on an element not on the page) is a row with `pred: null`: **counted
  wrong, never excluded, never re-asked.** The client still resends the *same* request after a timeout or a 5xx. A call that
  fails in transport after those retries is a row with `transport_failed: true` and an `error`: also counted wrong. Every row
  has `attempts` (replies, 1) and `transport_retried`, and the report shows the invalid share, the failed share and the
  resent share per model.
- **A click is typed by one rule on both sides** (`opera_actions.click_type`): purchase button, else search control
  (the search box, the `Go` button), else `click_other`. Truth types OPeRA's search clicks `search`; a model that clicks the
  same box is `search` too. Numbers and the one residual asymmetry are in `docs/opera-mapping.md` section 3.
- **History line for a scroll** reads `scroll_to page "down 300px"` (the recorded direction and pixels). An unnamed click
  says what it was (`click unnamed product option`) and a search with no recorded term shows no `= ""`. With the
  new section ids (decision 0018) the model's own scroll names a section id, but OPeRA records only a pixel distance
  and the static reader has no section geometry, so a recorded scroll cannot be mapped to a section. This form is the
  most the data supports; it is frozen with the prompt commit.
- **`back` legality.** `can_go_back` is true whenever the step is not the session's first recorded row
  (`index > 0`). A page load or an earlier click may have given the browser a history, and those rows are not in the
  prompt history, so "history non-empty" would under-report it. `back` is therefore predictable from the second row on.
- **Prediction side checked end to end**: a test builds each of the six metric types from the real static-mode
  `step_schema` through the scripted fake model and checks the result row's type.
- **Run**, prompts first. (1) **Prepare**: every prompt is built with no model call and **before any GPU time is
  billed**, in up to `--prep-workers` (default 4, at most 4) processes. `ecosim_replay.py prepare` does it ahead of
  time and writes the prompts under `data/opera/prepared/` (local, never committed; one file per prompt variant, keyed
  by the sample hash, the prompt commit, the steps and the variant); `run` reads them, builds what is missing, and
  **refuses a stale file** (one written under other prompt code: `prepare --rebuild`). Measured on the 339 tuning
  steps: 11 steps/s in one process (peak 2.1 GB), 22 steps/s with 4 workers (each worker peaks at about 1.6 GB, because
  it loads the data; the parent holds the prompts, about 0.04 MB a step and variant). The 1,497 test steps should take
  one to two minutes. Use `--prep-workers 2` on a machine short of memory. (2) **The budget's GPU clock starts**
  (`Meter.gpu_clock`): with the server scaled to zero nothing is billed before the first request, so deploy the app
  but do not wake it before `run`. `--warm` sends one small request and waits for it (the cold start), billed and
  recorded as `warm_seconds`, outside the inference window. (3) **Inference window**: asyncio plus a thread pool of
  `--concurrency` (default 32; refuses below 16, A2), model calls only. Appends one JSON line per step under a file
  lock; **resumes** by skipping steps that have a row, except rows marked `transport_failed`, which the resume drops
  and tries again (it prints how many steps were never attempted and how many were retried; a torn last line is
  dropped too); stops cleanly on `BudgetExceeded` (exit 3, prints steps remaining) and after 20 consecutive transport
  failures. Every start, resume and end is logged in `<out>.log.jsonl`.
- **Run it under `caffeinate -i`.** The clocks here are monotonic and stand still while the machine sleeps; the GPU
  keeps billing. A sleep during the inference window is detected (wall clock against monotonic), recorded as
  `uncounted_sleep_seconds`, printed as a warning, and makes rule 4 refuse that run's cost.
- **Prompt variants** (`docs/prompt-dev.md`): `PROMPT_VARIANT` in `opera_replay.py` is the frozen replay prompt
  (`control` until prompt development picks another). `run --prompt-variant A B ...` runs one pass per name from one
  build of the prompts, with `--gate-keep-usd`, `--smoke N` and `--verify-thinking-off`; files are
  `<label>-<variant>.jsonl` for `control` and `<label>-<variant>-<name>.jsonl` otherwise; rows and sidecars record the
  name. **Only with `--dev`**: outside it the frozen name is the only one accepted, a resume under another name is
  refused, and `score` refuses to mix names or to score test users under any name but the frozen one.
- **Refuses to start** without `--prompt-commit` (git hash, 7 to 40 hex digits) that is **HEAD with clean prompt files**
  (`opera_replay.FROZEN_FILES`: prompts, parsing, action config, mapping, adapter, persona, reader, replay, client).
  **Once `docs/frozen_prompt.json` exists** (`tools/freeze_prompt.py freeze`), the run also calls
  `tools/freeze_prompt.py verify` and refuses on a non-zero exit, and `--prompt-commit` must be **the commit the record
  names** (the one entered in the pre-registration section 9), which must be HEAD or an ancestor of it. HEAD cannot be
  the rule then: committing the record moves HEAD past the commit it names.
  `--dev` skips that check, is only for tuning users, is labelled `dev` in the sidecar, fills in HEAD if no commit is
  given, and **cannot be scored as Test 1** (only as tuning, where scoring allows dev). `--limit N` (a random N-step
  subset) is a dev run.
- **Baselines** B0 to B3 are computed from the sample file, no model. B4 is a replay of the picked model with
  `--variant no_persona`, same prompt commit and sample hash; the persona check is **refused** (with the reason in the
  report) unless B4's label, variant, commit, sample hash, served model id, `extra_body` and decoding settings match the
  pick's full run.
- **Scoring refuses an incomplete run** (`check_runs`; the CLI always applies it): per predictor exactly one row per
  sample step and no other, no duplicate key (never last-one-wins), the sidecar's last run not stopped, one prompt commit,
  the sample's hash, one served model id, and not a dev run (except on tuning users). The message names the predictor and
  the counts. Rows with `transport_failed` that remain after the resumes are scored wrong and their share is reported.
- **Score**: macro recall over six classes (primary), uniform accuracy, per-class recall, leave and purchase
  precision (uniform only), recall and F1, exact match on the matchable subset with its share, invalid rate, $/step,
  s/step; BCa cluster-bootstrap intervals over users labelled "95% nominal; about 91% coverage in simulation";
  paired-swap permutation tests; the decision rule with its inputs shown; and A1's **secondary** breakdown on the users who
  have a survey (macro recall and uniform accuracy per predictor, and the persona check on those users only). A class a
  predictor never predicted on the uniform sample shows precision (and F1) as n/a.
- **`report.json` is self-describing** (for the go/no-go report, which has no sidecars): top level `alpha`, `margin`,
  `decision_level`, `interval_level`, `n_boot`, `n_perm`, `sample_hash`, `sample_name`, `code_commit` (the scorer's);
  per predictor `provenance`: prompt commit, the code commits the run was started under, sample hash and name, the
  served model ids, GPU type and rate, `starts` and `resumes`, `dev`, `extra_body`, decoding. No ids, no key.

## Commands, in order

Environment for model calls (the key is never printed; on macOS python.org builds also
`export SSL_CERT_FILE=/etc/ssl/cert.pem`):

```
export ECOSIM_LLM_BASE_URL=https://<workspace>--ecosim-vllm-serve.modal.run/v1
export ECOSIM_LLM_MODEL=<the served model name>
export ECOSIM_LLM_API_KEY=<key>
PY=/path/to/.venv/bin/python
```

1. **Build the sample** (CPU only): `$PY ecosim_replay.py sample`. Check counts match the numbers above. A sample file
   built before A6 widened the hash must be rebuilt this way (the steps come out the same).
2. **Baselines on tuning users** (free, no model): `$PY ecosim_replay.py score --sample tuning --n-boot 2000 --n-perm 1000`.
3. **Prompt development, tuning users only**, allocation `test1-dev` ($1). Tiny runs first:
   `$PY ecosim_replay.py run --model qwen3-8b --sample tuning --limit 50 --allocation test1-dev --dev`
   (a tuning run without `--dev` must be at HEAD with clean prompt files), then
   `score --sample tuning --models qwen3-8b`. Inspect invalid-output rate and the per-class table; change the
   prompt (`ecosim/cognition/prompts.py` is outside this lane: the lead edits it); repeat. To rerun after a prompt
   change, move the old file aside (`results/test1-dev/<label>-full.jsonl`), since a resume skips finished keys.
   A full tuning pass is 339 steps, about $0.29 (arithmetic below), so about three full passes fit in $1.
4. **Freeze.** Commit the prompt and settings, then `python3 tools/freeze_prompt.py freeze` on the integrated `main`
   and commit `docs/frozen_prompt.json`. Record the commit hash it prints in `docs/PREREGISTRATION.md` section 9 (and
   the measured cost per step, any scope cut). Only then run the test users, with that hash as `--prompt-commit`.
   A rehearsal with fake models passes `--results-dir <a temp dir>` to `run` and `score` and sets
   `ECOSIM_SPEND_LEDGER`, so nothing lands in `results/` or the real ledger.
5. **Test runs**, allocation `test1-runs` ($5), one model at a time (serve the model first, below). The sample is
   the same 1,497 steps for each. Pass the GPU type and price so the run sidecar can cost the run (rule 4):
   ```
   $PY ecosim_replay.py run --model qwen3-30b-a3b --variant full --sample test --allocation test1-runs --prompt-commit <hash> --gpu-type H100 --gpu-usd-per-hour 4.29
   $PY ecosim_replay.py run --model qwen3-8b      --variant full --sample test --allocation test1-runs --prompt-commit <hash> --gpu-type <type> --gpu-usd-per-hour <price>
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
more). Measured on 60 random tuning steps: the observation averages 5,812 tokens (median 6,710; 46 of 60 hit the cap),
and the section ids added 7 tokens on average, so 8,000 is a conservative upper bound and generates about 300 completion tokens (A2's measurement; `max_tokens` is 700).

- Per step, nothing cached (pages differ from step to step, so only the short system prefix is shared; this is the
  conservative figure): 8,000 x $0.10/M = $0.00080, plus 300 x $0.40/M = $0.00012, total **$0.00092**. With the
  roughly 700 extra tokens: $0.00098.
- **Test run: 1,497 steps.** One model: 1,497 x $0.00092 = $1.38 (to $1.47 at $0.00098).
- **Three runs** (two models plus B4): 4,491 calls, 4,491 x $0.00092 = **$4.13** (to $4.40 at 8,700 tokens). This is inside the $5
  `test1-runs` allocation, with $0.60 to $0.87 of headroom (A3 estimated about $4 for 1,436 x 3 runs).
- **Dev:** 339 tuning steps x $0.00092 = $0.31 per full pass; a 50-step smoke is $0.05.
- **Does it project over $5? No.** If a measured cost does come in over, the A1 fallback order applies, each step
  recorded in section 9 before running: uniform sample 20 to 15 steps per user (about 200 fewer steps, about 14%
  off), then 10; then cap the rare set at 300 steps at random with the split
  seed; then stop and ask the human.
- **Not in these figures:** GPU cold starts and idle time (about $0.16 per cold start, charged to the `reserve`
  allocation by the runner, not by `run`). Two models mean at least two bring-ups.
- **Rule 4's cost is the measured GPU cost, not the token price.** `run_replay` writes a sidecar
  `results/test1/<label>-<variant>.meta.json` (model, variant, prompt commit, sample hash, GPU type, $/GPU-second you
  pass with `--gpu-type` and `--gpu-usd-per-hour`, wall seconds, steps, mean calls in flight; it accumulates over
  resumes and refuses a resume under another commit, sample, GPU rate or setting). `score` computes each model's
  **$/step = GPU $/s x inference-window seconds / steps** and picks the cheapest eligible model by it. It **refuses to apply rule 4**
  (and says why in the report) if a model's sidecar is missing, lacks the GPU rate, or shows a mean in-flight below 16.
  Token-price $/step stays as a secondary column. **The $/step of rule 4 uses the inference window only** (prompt
  preparation is done before it starts and would otherwise decide the ranking and keep mean calls in flight below 16);
  the report also shows the all-in figure (GPU $/s x the billed seconds, warm-up included / steps) and the prep and
  inference seconds. Without `--warm` the inference window includes whatever cold start the first calls meet, so
  **use `--warm` for the test runs**: a cold start inside one model's window would decide rule 4. Pass the real GPU price of
  each model's deployment (an 8B on a smaller GPU costs less per second).

## Serving Qwen3-8B with `scripts/modal_vllm.py`

- **Repo id: `Qwen/Qwen3-8B`** (bf16; the card sits under the Qwen organization on Hugging Face). An FP8 build also
  exists under the same organization, `Qwen/Qwen3-8B-FP8`; the 8B in bf16 is about 16 GB and fits one H100 with room
  for 8,000-token prompts. I confirmed both pages exist and are under `Qwen`; the pages do not say "official" in words,
  so verify the organization badge yourself. The existing script serves FP8 for the 30B, so `-FP8` is the closest match
  for like-for-like prefill speed; either is acceptable if recorded in section 9.
- **Non-thinking mode (required).** Qwen3-8B is a hybrid model. The card says `enable_thinking=False` is a hard switch: no
  `<think>` block. **Qwen3-8B must run with thinking off**, either by the client env var
  `export ECOSIM_LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'` (a JSON object merged into every
  request; never logged; the client's own fields win) or by the server flag below. `scripts/modal_vllm.py` does not pass
  it (not edited). **The lead verifies this on the live server during the tuning-user dev run:** a visible check, no
  `<think>` text in the output and completion tokens about the same as the 30B's (`completion_tokens` in the rows). Options:
  1. Add `"--default-chat-template-kwargs", '{"enable_thinking": false}'` to the `vllm serve` command in `serve()`
     (documented in vLLM's reasoning-outputs docs for Qwen3, per search results; check that vLLM 0.35.0 accepts it
     with `--help` before the run). This is the clean way.
  2. Without either, the JSON-schema constraint (`response_format`) forces the first token to start the JSON object, so no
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
   with fewer uniform steps per user (`UNIFORM_PER_USER` in `opera_replay.py`), which changes the sample hash, so the
   runs start new output files (the sidecar refuses another sample). `score` **refuses** an incomplete run; it never
   scores a partial one.
4. A restart (`run` again) after an infrastructure failure is allowed and logged; changing the prompt or settings is not.

## Decisions and tensions to know about

- **`back` joined the rare set (lead's decision, A5).** All 131 test-pool `back` steps are in the sample (the
  sample has 5 from uniform draws otherwise), so its recall rests on 131 steps. `search` has 25 scored steps; the
  report lists any class under 20. The merge into `other` is decided on the **scored sample's** counts, as A5 says
  (the pool counts that A4 reported are not used).
- Baselines B1 and B3 predict `scroll_to` for every step on tuning users (B3's table never overtakes the 78% scroll
  prior), so B3 equals B1 in practice. The usable rule still tests both.
- B2 on a session's first step predicts B1's type.
- **Derived rows stay local.** Result files carry opaque session and user ids, so `.gitignore` excludes
  `results/test1/*.jsonl`, `results/test1/*.meta.json` and `results/test1-dev/`. Only the aggregate report
  (`results/test1/report.md` and `report.json`: counts and rates, no user or session ids; a test checks this) is meant to
  be committed.
