# The checker tier (micro-phase 3.5)

Code: `ecosim/evaluation/checker.py`. Server: `scripts/modal_vllm_checker.py` (not deployed). Tests:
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

**Command line.** `python -m ecosim.evaluation.checker --checker-model <model> [--dir results/test2]
[--pool baseline,edits] [--fraction 0.10] [--sample-seed 0] [--mode steps|outcomes|both] [--prompt-commit <hash>]
[--cold-start-seconds N] [--out <stem>] [--dry-run]`. The pool is a comma list of `baseline`, `determinism`,
`null-symmetry`, `edits` (every `edit-*.jsonl`), `all`, or `.jsonl` paths; a stage with no `.done.json` is refused
(an incomplete stage is never sampled). `--dry-run` prints the sample size and the exclusions with no model call.
The report (`<dir>/checker-<mode>.md` and `.json`) records the sample seed, fraction, mode, pool, population,
exclusions and per-version counts, so a sample can be reproduced. Model access is from the environment, as for the
runner (`ECOSIM_LLM_BASE_URL`, `ECOSIM_LLM_MODEL`, `ECOSIM_LLM_API_KEY`); costs go to the `test2` allocation.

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

## Research findings (as of 2026-12-22)

Sources: vLLM recipe https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B , vLLM blog https://vllm.ai/blog/qwen4-35b-a3b ,
model card https://huggingface.co/Qwen/Qwen4-35B-A3B . Read through a summarising fetch tool, not directly.

| Question | Answer |
|---|---|
| Repo ids | `Qwen/Qwen4-35B-A3B` (BF16), **`Qwen/Qwen4-35B-A3B-FP8`** (named by the vLLM recipe and blog; the HF model card lists no official quantised variants, so confirm the FP8 repo exists and is Qwen's before the 60 GB download). Community: `RedHatAI/Qwen4-35B-A3B-NVFP4` (and ModelScope W8A8/W4A8) |
| Licence | Apache-2.0 (model card) |
| Context | 1,048,576 tokens native; we serve 16,384 |
| Architecture | multimodal MoE, 35B total / 3B active, plus a ~20B n-gram embedding table and a 2B MTP module |
| Size | FP8: 39.7 GB weights on GPU + 20.5 GB n-gram table in **host** RAM. BF16: 72.7 + 41 GB |
| Thinking | on by default (`reasoning_effort` high). Off: **sources disagree.** vLLM blog: `chat_template_kwargs {"enable_thinking": false}`. Model card: `chat_template_kwargs {"reasoning_effort": "off"}` and says `enable_thinking=False` is equivalent. vLLM recipe: `reasoning_effort="none"`. **Unconfirmed which is honoured**; the first live call must check the response has no reasoning content and that completion tokens are about 300, not thousands |
| Sampling | non-thinking: temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5. We use the crowd's own settings for outcome mode and temperature 0 for step mode |
| vLLM | needs **0.36.0 or later, not released** per the recipe; use image `vllm/vllm-openai:qwen4` (re-checked today: still the route; our 2.1 pin 0.35.0 cannot serve it). Mutable tag: pin a digest after the first good start |
| GPU | recipe: one H200/B200-class card; "H100 also fits the FP8 checkpoint". 39.7 GB weights leave about 30 GB for KV on an H100 80 GB at 0.92 utilisation. Plus about 48 GiB container RAM for the n-gram table |
| Flags (recipe) | `--trust-remote-code --enable-prefix-caching --reasoning-parser qwen4 --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8` (+ MTP speculation, off in our script) |
| Structured output | **Not mentioned** in the recipe, blog or card; only tool calling is documented. vLLM's `response_format: json_schema` should work with thinking off, but this is **unconfirmed with the `qwen4` reasoning parser**. First live call must test it. The client already validates output locally and retries once |

Risks to settle on the first live call (all cheap): FP8 repo id; the thinking switch; JSON-schema output; NVFP4 KV on
H100; `--enable-prompt-tokens-details` accepted; that `vllm/vllm-openai:qwen4` works under Modal with `entrypoint([])`.

## Cost estimate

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
   `reserve`, under $0.40) to settle the risks above.
4. Report with `agreement_report` and `render_markdown`, committed under `results/`, labelled descriptive.
