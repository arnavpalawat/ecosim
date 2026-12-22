# The checker tier (micro-phase 3.5)

Code: `ecosim/evaluation/checker.py`. Server: `scripts/modal_vllm_checker.py` (deployed once, for the smoke test of 2026-12-22, then stopped: `results/3.5-checker-smoke.md`). Tests:
`tests/evaluation/test_checker.py`. Decision: 0017 (gate G5): the checker is **Qwen4-35B-A3B**.

## What it is for, and what it is not

A stronger model re-does about 10% of the logged Test 2 sessions, so we can see whether the cheap crowd model
(Qwen3-30B-A3B-Instruct-2507) is drifting: choosing actions a stronger model would not. It is **descriptive only**
(pre-registration section 5): it reports agreement, it cannot override the go/no-go, and a low number is a reason to
look, not a verdict. It does not say the crowd is realistic (that needs human data), and "the checker agrees" is not
"the crowd is right": two models can share a bias. Its cost comes out of the `test2` allocation.

## The two modes

| | Step agreement (teacher-forced) | Outcome agreement (free-running) |
|---|---|---|
| Question | Given the same page, persona, history, state and memory of what was looked at, would the checker pick the crowd's action? | Does a whole session with the checker end the same way? |
| How | Replay the logged actions in the browser. At each step `read` the page, require `obs_hash` to equal the logged one, rebuild the prompt with the real `build_messages`/`step_schema` (history, previous state and the shopper-memory tracker all rebuilt from the replay), ask the checker, compare, then execute the **crowd's** action | `run_session` with the checker, same persona, seed, page version, edit, variant |
| Compared | metric type (9 types), exact action, Cohen's kappa on type | `end`, `first_step`, `add_to_cart`, and all three |
| Intervals | session-cluster bootstrap (steps in a session are correlated) | Wilson |
| Noise | low: one paired comparison per step | high: one outcome per session, and both sides sampled at temperature 0.7 |

**Getting the observation back.** Logs hold `obs_hash`, never page text, so the checker re-drives the browser from the
entry page on the right version (the session's edit, or the unedited store). A hash mismatch is **reported**
(`SessionStepCheck.mismatch`, and in the report's `replay_mismatches`) and ends that session's check; steps before it
still count. Crowd-failed steps (no action) are excluded and counted. Steps copied from a baseline into a forked B
session are replayed but not sent to the checker (they are the A session's own steps), which also saves money.
Invalid checker output counts as a disagreement (type `invalid`), never an exclusion.

A checker click is `click_purchase` iff its target matches a facts `purchase_intent` entry on that page, the same test
the executor applies to the crowd's click. This reaches into `transitions._purchase_kind` (private) and
`page_reader.locate`; if 1.4 changes them, `_click_metric` is the one place to update.

`choose_sample(records, frac=0.10, seed)`: strata `(page_version, end, first_step)`, at least one session per
non-empty stratum (so rare endings appear; total can exceed the target by at most the number of strata), the rest
proportional by largest remainder, ranked inside a stratum by `sha256(seed|session_id)`. Deterministic and independent
of file order.

**Relabelled never-exposed copies are left out.** A B record whose steps are all copied from its baseline session
(`forked_from.step >= len(steps)`; nobody was exposed, no model call of its own) is the A session under another label.
Sampling it would take a slot at zero information, so `check` removes these before `choose_sample` and the report says
how many (`excluded_relabelled`). `choose_sample` itself is unchanged and stays deterministic.

**One session's failure does not lose the rest.** A browser or page exception inside a session is collected per session
(`failed`: session id and error, listed in the report) and the other sessions finish and count. Only `BudgetExceeded`
stops the run (clean, `stopped="budget"`).

**Command line.** `python -m ecosim.evaluation.checker --checker-model <model> --allocation <name>
[--gpu-usd-per-second R] [--dir results/test2] [--pool baseline,edits] [--fraction 0.10] [--sample-seed 0]
[--mode steps|outcomes|both] [--prompt-commit <hash>] [--cold-start-seconds N] [--out <stem>] [--dry-run]`.
`--allocation` is required and has no default (`test2` for the pre-registered check, `reserve` for a smoke test).
A real run needs the served GPU's price, from `--gpu-usd-per-second` or `ECOSIM_GPU_USD_PER_SECOND` (H100:
0.001192), and is refused without it: the run holds the meter's GPU clock on the allocation, as `run_crowd` does,
so the ledger is charged wall seconds x that rate, token rows are $0, and the report's cost is the GPU figure with
the token-priced figure beside it. `--cold-start-seconds` (GPU time already spent before the command) is charged
once, also in `--mode both`. The pool is a comma list of `baseline`, `determinism`,
`null-symmetry`, `edits` (every `edit-*.jsonl`), `all`, or `.jsonl` paths; a stage with no `.done.json` is refused
(an incomplete stage is never sampled). `--dry-run` prints the sample size and the exclusions with no model call.
The report (`<dir>/checker-<mode>.md` and `.json`) records the sample seed, fraction, mode, pool, population,
exclusions and per-version counts, so a sample can be reproduced. Model access is from the environment, as for the
runner (`ECOSIM_LLM_BASE_URL`, `ECOSIM_LLM_MODEL`, `ECOSIM_LLM_API_KEY`).

**The prompt is the crowd's prompt, shopper memory included.** The session loop puts a "what you've already looked
at" block in the shopper's prompt (a `SeenTracker`: sections that have been in view on this page, sections not yet
looked at, pages visited). The step-mode replay keeps its own tracker and feeds it in the loop's order: every page it
reads is observed before that step's prompt is built and before the logged action is executed, and the tracker goes to
`build_messages(..., seen=...)`. Copied steps of a forked B session are not asked but are still observed, as
`baseline.find_fork` does for the crowd, so the first step the checker is asked about remembers the prefix. In static
mode the tracker records nothing and the prompt has no such block, as in the loop. `find_fork` and the checker each
carry the one `observe` call; it is mirrored, not shared.
`test_rebuilt_prompt_is_byte_identical_to_the_session_loops` records A sessions and forked B sessions with the real
loop and requires the checker's messages and schema at every asked step to equal the ones the loop sent.
One limit: if a crowd step was retried and the retry's fresh read differed from the first attempt's, the loop's tracker
also saw the first read, which the log does not keep; the replay cannot reproduce that (not observed in tests; a
failed attempt does not normally change the page).

Thinking: the checker is run **non-thinking** for a like-for-like comparison (same prompt, same JSON schema, same
700-token budget). `checker_client_from_env()` sends `chat_template_kwargs.enable_thinking=false`.

## Research findings (re-checked 2026-12-22, before the first deploy)

Sources, and how each was read:
- **Read directly** (public APIs and raw files, no summariser): the Hugging Face API and raw files of
  https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 (`README.md`, `encoding_qwen4.py`, file list with sizes), the Docker
  Hub tag API for https://hub.docker.com/r/vllm/vllm-openai/tags , and https://pypi.org/pypi/vllm/json .
- **Read through a summarising fetch tool** (quotes are the tool's, so treat wording as approximate): vLLM recipe
  https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B , vLLM blog https://vllm.ai/blog/qwen4-35b-a3b , vLLM developer-preview
  docs https://docs.vllm.ai/features/reasoning_outputs.html (dated 2026-12-17), vLLM issue
  https://github.com/vllm-project/vllm/issues/39130 .
- **Run on the pinned image, CPU only:** `modal run scripts/modal_vllm_checker.py::check_flags` (output below).

| Question | Answer | Status |
|---|---|---|
| FP8 repo | `Qwen/Qwen4-35B-A3B-FP8` exists under that exact id, author `Qwen`, public, not gated, revision `96ea0a85`, last modified 2026-12-08. 55 files, **60.2 GB** (33 safetensors shards; the BF16 repo `Qwen/Qwen4-35B-A3B` is 113.7 GB) | confirmed (HF API) |
| Licence | Apache-2.0 (card metadata, `LICENSE` file in the repo) | confirmed |
| Architecture | 35B total / 3B active, plus a 20B n-gram embedding (10M bigrams/trigrams at layer 2) and a 2B MTP module (model card) | confirmed |
| Size in memory | recipe: 39.7 GB FP8 weights on the GPU + a 20.5 GB n-gram table "offloaded to host RAM by default"; blog: vLLM keeps it "in pinned host memory". 39.7 + 20.5 = 60.2 GB, the repo size | documented; **not yet seen under Modal** (pinned memory in a container without `--privileged --ipc=host`, which the recipe's `docker run` uses, is the open risk) |
| vLLM version | recipe: "Requires vLLM >= 0.36.0 (not released yet)". PyPI latest is **0.35.0** (2026-12-08); Docker Hub has no `v0.36.x` tag. Nothing released supersedes the day-0 image | confirmed |
| Image | `vllm/vllm-openai:qwen4` exists (pushed 2026-12-04, 11.0 GB, amd64 + arm64). The script pins its index digest `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` instead of the mutable tag | confirmed (Docker Hub API) |
| `--trust-remote-code` | needed: the repo ships its own tokenizer (`tokenization_qwen4.py`, `encoding_qwen4.py`, `tiktoken.model`) and the card says `trust_remote_code=True` is required. There is no Jinja chat template at the repo root (one in `tokenizer-compat/` "for backward compatibility only") | confirmed |
| Flags (recipe) | `--trust-remote-code --enable-prefix-caching --max-model-len auto --disable-flashinfer-autotune --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4` + MTP `--speculative-config`, with `VLLM_USE_RUST_FRONTEND=1`. We drop tool calling and MTP, pin `--max-model-len 16384`, and add `--disable-flashinfer-autotune` (recipe: "speeds up startup") | flag names: see the flag check below |
| NVFP4 KV on H100 | blog: served "in NVFP4 on SM89, SM90, SM10x and SM12x" (H100 is SM90); recipe: "H100 ... fit the FP8 checkpoint" | documented; **not yet run** (fallback: `ECOSIM_CHECKER_KV_DTYPE=auto`) |
| Thinking off, per request | The three sources no longer disagree; they name three spellings of the same switch. The repo's own `encoding_qwen4.py` maps `(enable_thinking=False, reasoning_effort unset) -> "off"` and `reasoning_effort="off" -> "off"`, and with "off" pre-fills an empty think block. So inside `chat_template_kwargs`: `{"enable_thinking": false}` (what `checker_client_from_env()` sends; also the blog's spelling) or `{"reasoning_effort": "off"}`. As a top-level OpenAI field: `reasoning_effort: "none"` (recipe: "none (not off)"; vLLM docs: it injects `enable_thinking=false`). Do **not** mix: `"none"` inside `chat_template_kwargs` and `enable_thinking=false` together with a non-off effort are rejected by the tokenizer code | spelling confirmed in the repo's code; **that the server (Rust frontend) passes it through is unconfirmed until a live call** |
| JSON schema with thinking off | vLLM's developer docs list `Qwen4-35B-A3B`, parser `qwen4`, structured output `json`, `regex`. Known failure class: issue 39130 (`gemma4` parser + thinking off silently skipped the grammar because the prompt held no end-of-reasoning marker; closed June 2026). Qwen4 pre-fills the empty think block when off, which is the case that issue's commenters found unaffected. Neither the recipe nor the blog mentions `response_format` | documented as supported; **unconfirmed live**. The client validates every reply locally, so a skipped grammar would show as invalid replies, not silently |
| Reasoning field | `message.reasoning` (formerly `reasoning_content`); the live check must look at both | documented |
| Sampling | non-thinking: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5 (card). We use the crowd's own settings for outcome mode and temperature 0 for step mode | confirmed |
| Cold start | recipe "known issue": the first start JIT-compiles FlashInfer kernels; on a GB200 with a pip install it outlasted the 600 s ready timeout and took 460 s with `VLLM_ENGINE_READY_TIMEOUT_S=3600`; `flashinfer download-kernels` preloads them. The Docker image already has the prebuilt kernel wheels for SM90 (flag check below), so this should not apply; the cold-start time is still **unmeasured** (60 GB to read from the Volume, against 31 GB and 131 s for the shopper model) | the largest cost unknown of the first start |

### Flag check on the pinned image (CPU only, 2026-12-22)

`modal run scripts/modal_vllm_checker.py::check_flags`. `vllm serve --help` itself fails without a GPU ("Failed to
infer device type"), so the check runs the same CLI with the device type forced to `cuda`; argparse prints the real
help and exits, nothing touches a GPU. Result, identical for `VLLM_USE_RUST_FRONTEND=1` (as served) and `=0`:

```
image vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
vllm version: 0.1.dev26393+gf247de72b      python 3.14.10      torch 2.14.0+cu132   transformers 5.24.1
xgrammar 0.2.9   llguidance 1.7.6   flashinfer-python 0.7.6   flashinfer-cubin 0.7.6   flashinfer-jit-cache-sm90a 0.7.6+cu130
   --host: OK                          --port: OK
   --served-model-name: OK             --trust-remote-code: OK
   --max-model-len: OK                 --max-num-seqs: OK
   --gpu-memory-utilization: OK        --enable-prefix-caching: OK
   --enable-prompt-tokens-details: OK  --disable-flashinfer-autotune: OK
   --reasoning-parser: OK
   --reasoning-parser qwen4: OK (no choice list in the help; the name is in the sources)
   --kv-cache-dtype: OK
   --kv-cache-dtype nvfp4: OK          (in the help's own choice list)
   --attention-config.indexer_kv_dtype: OK (help lists the group flag; the key is in the sources)
   --speculative-config: OK            (MTP; checked although it is off)
sources: reasoning/__init__.py:172: "qwen4": (        config/attention.py:16: IndexerKVDType = Literal["auto", "bf16", "fp8", "mxfp4", "nvfp4"]
         renderers/registry.py:35: "qwen4": ("qwen4", "Qwen4Renderer")      config/model.py:825: self.tokenizer_mode = "qwen4"
```

What this settles: the image pulls and builds under Modal; every flag and value the serve command passes is known to
this build; a `qwen4` reasoning parser, renderer and tokenizer mode exist; FlashInfer's prebuilt kernels for SM90 (H100)
are installed, so the recipe's "first start JIT-compiles kernels" issue (a pip-install issue) should not apply.
What it does not settle (needs a GPU): that the model loads on an H100 with the NVFP4 KV cache, the n-gram table in
Modal host memory, the cold-start time, that `enable_thinking=false` reaches the renderer through the Rust frontend,
and that the JSON schema is enforced.

Two things the first run found and the script now handles: the image has `python3` but no `python`, which Modal needs
(a symlink is added at build; the image's Python is 3.14); and deploy-time `ECOSIM_CHECKER_*` overrides did not reach
the container (they now travel in the image env, as in `modal_vllm.py`).

Weights (CPU only, 2026-12-22): `modal run scripts/modal_vllm_checker.py::download_weights` finished in about 3
minutes (fetch 2 min 23 s) and reported `{'model': 'Qwen/Qwen4-35B-A3B-FP8', 'revision': '96ea0a85...', 'files': 55,
'bytes': 60201793218, 'incomplete': 0}` on Volume `ecosim-hf-cache`: 55 files and 60.2 GB, the same as the Hugging
Face API lists for that revision, with no partial files.

## What the smoke test settled (2026-12-22, `results/3.5-checker-smoke.md`)

Every "unconfirmed" above that needed a GPU was answered: the model loads on one H100 with the NVFP4 KV cache (34 GiB
left for KV), the n-gram table sits in Modal host memory without privileges, `enable_thinking=false` is honoured
through the Rust frontend (reasoning null, 0 reasoning tokens; a control without the switch reasoned), and the JSON
schema is enforced (0 invalid in 75 steps). Cold start 155 s ($0.19). Still open, and to fix before Test 2's check:
the API key may not be enforced (`/v1/models` answered without it), prefix caching gave nothing (block size 2,112
tokens against 1,600-token prompts), the model's remote code is not pinned to a revision, and throughput at 24 in
flight is unmeasured, so the 10% check is projected at $0.8 to $2.5. The run sheet below is what was run, except
that the seeded sample returned 5 sessions (one per stratum), not 3.

## Run sheet: the 3-session smoke test (one deploy, GPU billed from the first request to the stop)

Budget: at most $0.60 of GPU time, hard stop at $0.50 = 419 s of GPU at $0.001192/s. All commands from the repo
root with the venv Python (`PY=.venv/bin/python`), `SSL_CERT_FILE=/etc/ssl/cert.pem`, and the key loaded only inside
the command that needs it (`set -a; . ~/.config/ecosim/llm.env; set +a`), never printed.

1. **Before any GPU second:** `$PY -m modal app list` (no `ecosim` app deployed). Make the 3-session pool:
   the first 3 records of the session file the lead names, copied to a scratch `.jsonl`. Dry run (no model call):
   `$PY -m ecosim.evaluation.checker --checker-model Qwen/Qwen4-35B-A3B-FP8 --dir <scratch> --pool <scratch>/smoke3.jsonl --fraction 1.0 --mode steps --allocation reserve --dry-run`
   must print `3 sampled`.
2. **Deploy** (no GPU yet; `min_containers=0`): `$PY -m modal deploy scripts/modal_vllm_checker.py`; note the URL.
3. **Start the clock and a watchdog, then warm up.** Record `T0`. Start a background guard that runs
   `modal app stop -y ecosim-vllm-checker` at `T0 + 400 s` whatever else happens. Then
   `$PY -m modal run scripts/modal_vllm_checker.py::warm_up` (prints the cold-start seconds; this is cold start 1).
   If it fails or the container restarts (a second cold start), stop the app and report; there is no third.
4. **One raw probe request** (same body as the client: JSON schema, `chat_template_kwargs.enable_thinking=false`,
   `max_tokens` 700): record `message.reasoning` / `reasoning_content` (must be empty), `<think>` text in `content`
   (must be none), valid JSON, prompt and completion tokens. If reasoning is not empty or the JSON is invalid: stop
   the app and report; do not run the sessions.
5. **Real run, at once.** `PRE` = seconds from `T0` to now (cold start, warm-up, probe), measured in the same
   shell command that starts the CLI:
   `ECOSIM_LLM_BASE_URL=<url>/v1 ECOSIM_LLM_MODEL=Qwen/Qwen4-35B-A3B-FP8 $PY -m ecosim.evaluation.checker --checker-model Qwen/Qwen4-35B-A3B-FP8 --crowd-model <from the records> --prompt-commit <the sessions' commit> --dir <scratch> --pool <scratch>/smoke3.jsonl --fraction 1.0 --mode steps --concurrency 3 --allocation reserve --gpu-usd-per-second 0.001192 --cold-start-seconds $PRE --out <scratch>/checker-smoke`
   The CLI charges `PRE` once, holds the meter's GPU clock on `reserve` while it runs (token rows are $0), and
   prints and reports the clock's seconds (`cost.gpu.seconds`). This is the real ledger; nothing goes to `test2`.
6. **Stop, the moment the CLI returns or on any failure:** `$PY -m modal app stop -y ecosim-vllm-checker`; record
   `T1` when it returns; `$PY -m modal app list` must show the app `stopped` with 0 tasks. Cancel the watchdog.
7. **Ledger = GPU seconds x rate, with no second counted twice.** GPU seconds are `T1 - T0` (first request sent to
   stop confirmed: an upper bound on the container's life). The CLI has charged `PRE + cost.gpu.seconds`. The rest,
   `REST = (T1 - T0) - PRE - cost.gpu.seconds` (the CLI's start-up and exit, and the stop), is one explicit row:
   `ECOSIM_GPU_USD_PER_HOUR=4.2912 $PY -c "from ecosim.infrastructure.spend import Meter; print(Meter().charge_gpu_seconds('reserve', <REST>, '3.5 checker smoke: after the CLI, until stopped'))"`
   (4.2912/3600 = 0.001192). If the CLI died before charging anything, `REST` is all of `T1 - T0`. Check:
   `spent('reserve')` rose by `(T1 - T0) x 0.001192`. Not in that rate: Modal bills the 48 GiB of host RAM and the
   CPU separately (about 9% more by the estimate below, unverified); say so next to the number.

**For the pre-registered check** the same three windows apply with `--allocation test2`: `--cold-start-seconds` for
the time before the CLI, the CLI's own clock, and one explicit `charge_gpu_seconds('test2', ...)` for the seconds
between the CLI's end and the confirmed stop.

## Cost estimate

**The smoke test (3 sessions), estimated before it ran:** cold start 200 to 300 s (assumed: the shopper model's 131 s
scaled by weight bytes, 60 against 31 GB; unmeasured) + one probe call + about 45 steps at 3 in flight (60 to 90 s)
+ stop: 270 to 400 s of H100 = **$0.32 to $0.48, central $0.40**, against the $0.50 stop (419 s). If the cold start
alone passes about 330 s the watchdog stops the app before the sessions finish. With 3 sessions in flight the cost
per step will be several times the Test 2 figure (A2 needs 16 or more in flight); the smoke measures latency and
tokens, and the projection for the real check must rescale to 16+ in flight, not reuse the smoke's dollars per step.

**The pre-registered 10% check, estimated before any live run:**

Scaling from the measured H100 figures (`results/2.1-smoke.md`): Qwen3-30B-A3B-FP8, $0.00027/step at 16 in flight,
$0.00020 at 48, cold start 131 s ($0.16).

Assumptions (all unverified until a live run):
1. Same prompts (about 4,000 tokens, 60% cached) and about 300 output tokens, non-thinking, c >= 16.
2. Qwen4 is 3B active like the 30B, so same compute per token, but 39.7 vs about 31 GB of weights and a bigger vision
   and n-gram stack: multiplier 1.0 (best), 1.33 (central), 2.0 (worst) on the throughput-bound cost.
3. Extra host RAM (48 GiB) adds an assumed 9% to the H100 hourly price (Modal memory rate quoted from memory, not
   checked).
4. Thinking on would multiply output tokens several-fold; not costed, not recommended.

| | Low | Central | High |
|---|---|---|---|
| $/step = 0.00027 x multiplier x 1.09 | $0.00029 | $0.00039 | $0.00059 |
| Step mode, 2,850 steps | $0.84 | $1.12 | $1.68 |
| One cold start (180/240/300 s at about $4.67/h) + 60 s idle tail | $0.23 + 0.07 | $0.31 + 0.07 | $0.39 + 0.07 |
| **Step mode total** | **$1.14** | **$1.50** | **$2.14** |
| Outcome mode on the same sessions (checker may run longer: 1.0/1.2/1.2 x steps) + cold start | $1.14 | $1.71 | $2.48 |

2,850 steps = 1,900 session-equivalents x 15 steps x 10% (the worst case from the pre-registration). Teacher-forced
steps are exactly the logged steps (fewer with `skip_copied`); free-running steps are the checker's own. Both modes
cost about the same per session, so "costlier" for outcome mode comes only from longer sessions and the second pass.
Both modes at 10% together: about $2.6 central, $4.6 high.

**Does it fit?** The pre-registration's worst case for the main runs was about $11.40 of the $11.50 `test2` cap at
the old $0.0004 figure; at the measured planning figure ($0.0003) that is about $8.55, leaving about **$2.95**.
- Step mode, 10%: fits in all three cases ($1.14 to $2.14). Margin is thin only in the high case.
- Outcome mode, 10%: fits in all three ($1.14 to $2.48), but only if the main runs actually hit their worst case at
  the measured price; against the old figure's $0.10 left it would not fit.
- Both together: fits central ($2.6) only barely and not the high case ($4.6). Do not plan on it.
Typical main runs cost less than their worst case (neutral edits are free, pilots stop early), so real headroom is
likely larger. The meter enforces this regardless: the check stops cleanly on `BudgetExceeded` and the report says
incomplete.

## Recommendation for Test 2

1. Run **step agreement on a 10% stratified sample** (about 190 sessions, up to 2,850 steps): about **$1.50 central,
   $2.14 worst**. It is the cheaper per unit of information and the less noisy of the two.
2. Run **outcome agreement only if** after the main runs the remaining `test2` budget is at least 2x its high
   estimate on a **5% subsample** (about 95 sessions, about $0.9 to $1.3), since 95 sessions give a Wilson interval of
   roughly +/-10 points.
3. Order: main runs first, then the checker on the finished log (it needs no live crowd), with one cold start, run at
   once after the warm-up, `modal app stop` straight after. Before any of it, a 3-session live smoke test (charged to
   `reserve`; run sheet above) to settle what the flag check could not.
4. Report with `agreement_report` and `render_markdown`, committed under `results/`, labelled descriptive.
