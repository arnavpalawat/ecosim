# Running shoppers: the session loop and the crowd runner (micro-phases 2.5 and 3.1)

How one simulated shopper shops a store from start to finish (2.5), and how a crowd of them runs in parallel on page
versions A and B (3.1). Depends on: 1.2 browser, 1.3 reader, 1.4 actions, 1.6 variants, 2.1 LLM client and budget
meter, 2.2 personas, 2.3 shopper step, 2.4 logs. The two halves meet at one function, `run_session`, so they can be
built in parallel.

## 1. The session loop (2.5): `ecosim/policy/llm_policy.py`

```python
@dataclass(frozen=True)
class SessionConfig:
    store: Store                 # ecosim.world.store.Store
    crowd_id: str
    page_version: str            # "A" or "B"
    edit: Edit | None            # ecosim.world.variants edit, None for the baseline
    changed: ChangedIds | None   # from variants.changed_ids(A, B); None on version A
    seed: int
    model: str
    prompt_commit: str
    entry_path: str = "/index.html"
    variant: str = "full"        # or "no_persona"
    max_steps: int = 20
    max_tokens: int = 700
    temperature: float = 0.7
    allocation: str = "test2"    # budget-meter allocation to charge

async def run_session(browser, llm, persona, cfg, *, base_url, meter=None, resume_from=None, executor=None) -> dict
```
Returns one finished session record (`docs/logs.md`). It never writes files; the caller does.

**One step:**
1. `obs = read(page)`.
2. `seen.observe(obs)`, then `messages = build_messages(obs, persona, history, prev_state, variant=cfg.variant, seen=seen)`.
   `seen` is the session's `SeenTracker` (what has been in view, per page; `docs/shopper.md` §3 item 4a).
3. `schema = step_schema(obs, can_go_back=await can_go_back(page))`.
4. `llm.complete(messages, schema, max_tokens=cfg.max_tokens, temperature=cfg.temperature, seed=step_seed, meter=meter,
   allocation=cfg.allocation)`, run in a worker thread (`loop.run_in_executor`), because the client is synchronous.
5. `state, action = parse_step(...)`.
6. `result = await execute(page, action, obs, store=cfg.store)`.
7. `log.add_step(...)`, with `page_hash = variants.page_hash(store, edit, path)` and
   `exposed = cfg.changed is not None and variants.exposed(obs, cfg.changed)`.

**Seeds:** `step_seed = stable_hash(cfg.seed, step_index, attempt)` (a documented, process-independent hash;
`attempt` is 1 for the first ask of a step and 2 for the session loop's retry), so a retry is not a repeat of the same
request. The LLM client gains a `seed` parameter, passed through to the server; its own retry after invalid JSON uses
`stable_hash(seed, "retry", 2)` and `temperature >= 0.3`. With the same seed, persona, page and server, a session is
meant to be reproducible. Pre-registration §4a's determinism check measures how true that is.

**Usage and calls.** A call that fails is still billed. `LLMOutputError` (and any `LLMError` raised after a billed
attempt) carries `.usage`; the session loop adds it to the step's usage and the session's dollar figure, so a failed
step's record shows the tokens the server reported. A step's `attempts`, and `usage.calls` in the record, count **HTTP
calls** (the client's own retry after invalid JSON counts), not session-loop attempts.

**Deadline.** One call has one monotonic deadline (`Client(deadline_s=180)`, per-call `deadline_s=`) covering all its
attempts and backoff waits. When it passes the client raises `LLMDeadlineError`, which the session loop retries like an
invalid output.

**Where model calls run.** `run_session(..., executor=None)` runs each blocking `llm.complete` in `executor` (default:
the event loop's pool, min(32, cpus+4) threads, which is below the 16-in-flight floor on small machines). The crowd
runners pass a dedicated `ThreadPoolExecutor(max_workers=concurrency + 4)`.

**When a session ends:**
- the shopper chooses `leave` → `end="leave"`;
- the shopper reaches the store's checkout page (the facts file's checkout path) → `end="checkout"`;
- `max_steps` actions have been taken → `end="step_cap"`;
- the model's output is invalid (`StepOutputError`, `LLMOutputError`), or the action is refused by the executor
  (`IllegalAction` on a quantity limit, `StaleObservation`): the step is retried **once** with a fresh read. A second
  failure logs a failed step and ends with `end="error"`.
- `BudgetExceeded` is **not** caught: it propagates, so the crowd runner can stop. Other exceptions close the page and
  propagate.

**`resume_from`** (used by 3.2): `{"replay": ReplayResult, "steps": [copied step dicts], "session_id": …,
"history": [HistoryItem], "state": MentalState, "seen": SeenTracker (optional)}`. `find_fork` fills `seen` from the
matched prefix pages (not the fork-point page); absent means a fresh tracker. The session continues from the replayed page with the copied
steps already in the log and `forked_from` set. `None` starts a fresh session at `cfg.entry_path`.

The page is always closed, on every path.

**Command line:** `ecosim_simulate.py` at the repo root: `--store`, `--edit FILE` (optional), `--n`, `--seed`,
`--out results/<name>.jsonl`, `--allocation`, `--concurrency`, `--resume`, `--allow-dirty`, `--gpu-usd-per-second`. It is
a **smoke-test tool, not a pre-registered run** (it says so on start): seeds are the crowd runner's `pair_seed`,
changed ids come from `compute_changed_ids`, it refuses to append to an existing `--out` unless `--resume` is given
(finished sessions are then skipped, after the same settings check as `run_crowd`), it charges GPU time, and it checks
`prompt_commit`. It reads the endpoint from the environment
(`ECOSIM_LLM_BASE_URL`, `ECOSIM_LLM_MODEL`, `ECOSIM_LLM_API_KEY`), prints cost and outcome counts, and never prints
the key.

**Done-when (tests use a scripted fake LLM; no model calls):** `tests/policy/test_llm_policy.py`
- a scripted shopper goes home → collection → product → picks options → adds to cart → cart → checkout:
  `end="checkout"`, `first_step` and `add_to_cart` set at the right steps; the record passes `validate_record`;
- `leave` on step 0; the step cap; invalid output once then valid (session continues, `attempts=2`); invalid twice
  (`end="error"`);
- an illegal quantity is retried once;
- `BudgetExceeded` propagates and the page is closed;
- on version B with an edit, `exposed` and `first_exposure_step` are right;
- the same fake script and seed twice give identical records, apart from timings;
- the messages sent to the LLM for two personas on the same page share the prefix (`messages[:2]`).
These tests drive a real browser, so they're slow-marked.

**Then, with the model deployed (the lead triggers this; it spends from the `reserve` allocation):** 10 sessions on the
mock store. Report outcomes, steps per session, tokens, cached share, seconds and **dollars per step and per session**,
and enter the measured cost in the pre-registration §9.

## 2. The crowd runner (3.1): `ecosim/simulation/orchestrator.py`

```python
async def run_crowd(store, versions, personas, *, llm, crowd_id, out_path, model, prompt_commit,
                    seed=0, concurrency=32, meter=None, allocation="test2", variant="full",
                    run_session=run_session, session_kwargs=None, gpu_usd_per_second=None, allow_dirty=False,
                    max_failed=10) -> CrowdResult
```
- `versions`: `{"A": None, "B": edit}` (any labels; `None` = the baseline page). The runner applies each edit once
  (`variants.apply`), computes `changed_ids` against the baseline once per affected page, and serves every version for
  the whole run.
- **Pairing (pre-registration §2):** every persona runs on every version with the **same seed**, derived from
  `(store slug, persona index, seed)` by a documented stable hash. `session_id = "<crowd_id>/<persona_id>/<version>"`.
- **Parallelism:** one browser, one context per session, at most `concurrency` sessions at once (default 32; each
  context costs roughly 100 MB of RAM). It should keep **at least 16 in flight** while enough work remains
  (pre-registration A2: below that, cost per step rises several-fold), and it warns if the average falls below 16.
- **Writing:** each finished record is appended with `append_jsonl(out_path, record)` as it completes.
- **Resume:** on start, session ids already in `out_path` are skipped. A crashed run restarted with the same
  arguments finishes the missing sessions, and never duplicates one.
- **Failures:** a session that raises a transient LLM or browser error is retried once. A second failure is recorded
  in `CrowdResult.failed` (not written as a session). `BudgetExceeded` stops new sessions from starting, lets none
  hang, and returns with `stopped="budget"`. **Circuit breaker:** failed sessions (the `failed` list plus records that
  ended `error`) are counted per version in `failed_by_version`; at `max_failed` (10), or more than 5% of started
  sessions once 40 have started, the run stops with `stopped="failures"`. Tokens spent by attempts that raised are
  priced and added to `usd` (`dropped_usd` is that part).
- **Model calls in flight.** Model calls run on a dedicated `ThreadPoolExecutor(concurrency + 4)` passed to
  `run_session(executor=...)`; the event loop's default pool (min(32, cpus + 4) threads) would cap concurrency
  silently. `mean_in_flight` counts **model calls** in flight, not sessions (a session spends time in the browser).
- **Budget accounting: the cap is enforced on GPU time.** With a `meter`, the run holds `meter.gpu_clock(allocation,
  gpu_usd_per_second)` for its whole duration (default rate: env `ECOSIM_GPU_USD_PER_SECOND`, else
  `gpu_usd_per_hour / 3600`). Wall seconds x rate accrue to the allocation (cold start and idle included), each call's
  tokens are recorded as zero-dollar rows (nothing is counted twice) and the reservation before each call is twice the
  observed GPU dollars per call (token worst case until 8 calls have finished). Invariant (tested):
  `meter.spent(allocation)` after a run equals GPU seconds x rate, and `BudgetExceeded` fires before the allocation is
  crossed by more than the calls in flight. `CrowdResult.gpu_seconds` / `gpu_usd` report it; `usd` stays the
  token-priced attribution figure. Measured (2.1 smoke): tokens $0.00024 per step, GPU time $0.00064 per step at 10 in
  flight, $0.00135 with the cold start, which is why tokens alone understate the bill.
- **The ledger at crowd scale** (`infrastructure/spend.py`, tests in `tests/infrastructure/test_spend_ledger.py`).
  - *Flat cost per call.* Each `Meter` keeps running totals in memory and, under the file lock, reads only the bytes
    appended since its last read (other processes share the file). A replaced, truncated or rewritten file is detected
    and read again in full. Measured: about 0.35 ms per reserve+settle pair at 600 to 150,000 rows (the full re-read
    it replaces took 3.8 ms at 600 rows and 733 ms at 150,000). The file format is unchanged: old ledgers load with
    identical totals, and old readers read new rows.
  - *Reservations of a dead process.* A `reserve` row carries `owner` (`"<pid>:<process start time>"`). On its first
    operation, and again before it refuses a reservation, a meter writes `release` rows for holds whose owner no
    longer exists and logs the count and the dollars (logger `ecosim.spend`). Holds of a live process, holds whose
    owner cannot be checked, and holds without an owner (rows from before this change) are never released.
    `Meter.release_dead()` does it on demand. One machine only: owners are local pids.
  - *A killed run keeps its GPU charge.* While a clock is held, a background thread writes the accrued charge every
    `tick_seconds` (default 5; `ECOSIM_GPU_TICK_SECONDS`, or `Meter(tick_seconds=...)`; 0 turns it off). Each row
    covers only the time since the previous one, so a clean exit charges the remainder and nothing twice. After
    `kill -9` the ledger is short by at most one tick.
  - *Stage spend from the ledger, not from the runner's own bookkeeping.* `meter.balance(allocation)` returns
    `{cap, spent, reserved, remaining, t}` (`t` is `time.time()` at the snapshot, taken after accruing the clock).
    `meter.spent_between(allocation, t0, t1=None)` sums the charges written in `(t0, t1]`, by any process, dead or
    alive. A runner writes `t0 = meter.balance(a)["t"]` into its stage marker **before** the stage starts; when the
    stage ends, or on the resume after a kill, the stage's spend is `meter.spent_between(a, t0, t1)` with `t1` from
    a new `balance()` (or omitted for "until now"). Other runs charging the same allocation in that window are
    included, as they are in a balance difference.
- **Resume safety.** Existing records for sessions the run would skip must match this run's `edit`, `model`,
  `prompt_commit`, `seed` and `variant`; otherwise `ResumeMismatch` is raised before anything runs.
- **Run checks.** `model` must equal the client's configured model, and `prompt_commit` must be `git rev-parse --short
  HEAD` with `ecosim/cognition/prompts.py` and `mental_state.py` unmodified, unless `allow_dirty=True` (tests only).
- `CrowdResult`: `completed`, `skipped`, `failed`, `failed_by_version`, `stopped: None | "budget" | "failures"`, `usd`,
  `dropped_usd`, `gpu_seconds`, `gpu_usd`, `calls`, `wall_seconds`, `mean_in_flight`, `complete_pairs`, `not_started`.
- No browser contexts are leaked on any path.

**Done-when (tests inject a fake `run_session`; no model, no browser needed for most):**
`tests/simulation/test_orchestrator.py`
- pairing: the same persona ids and seeds on A and B; session ids as specified;
- the concurrency bound is never exceeded, and in-flight stays ≥ 16 with enough work (measured with the fake);
- resume: kill after k records, restart, and the file ends with exactly one record per session;
- a budget stop: the fake raises `BudgetExceeded` after n sessions; no new sessions start; the result says so;
- a session failing once is retried; failing twice is reported;
- one slow-marked end-to-end test with the real browser, the real `run_session` and a scripted fake LLM: 6 personas
  × A/B with a real edit, records valid, `exposed` set on B only.

Out of scope here: reusing baseline sessions by forking at first exposure (3.2), scoring (3.3), stopping rules (3.4).

## 3. Baseline reuse (3.2): `ecosim/simulation/baseline.py`

One baseline crowd on the unedited page is the A side of every edit (pre-registration §4 and A3). For each edit, only
the part of each session after the shopper first sees the change is run again.

```python
await record_baseline(store, personas, *, llm, crowd_id, out_path, model, prompt_commit, seed=0, extra_meta=None, ...)  # CrowdResult
await compare_edit(store, edit, baseline_path, *, llm, out_path, model, prompt_commit, n_pairs=None, ...)  # CompareSummary
```

**Cache identity** (`<baseline>.meta.json`, written first by `record_baseline`): store slug, a fingerprint of every page
of the store, the entry page's `page_hash`, model, prompt commit, seed, variant, and the session settings (entry path,
`max_steps`, `max_tokens`, `temperature`). `compare_edit` takes the model and prompt commit it is being run with and
raises `BaselineMismatch` on any difference. It never reuses a baseline silently.
`record_baseline(extra_meta={...})` writes the caller's own fields into the same file (Test 2 stores the goals file's
hash and the persona seed). A key `record_baseline` writes itself is refused (`ValueError`), and resuming a recording
with a changed, added or dropped extra field raises `BaselineMismatch`. `compare_edit` does not read them.

**Finding first exposure.** Each baseline session's actions are replayed on version B in the browser (no model; about
0.45 s per step; sessions run concurrently, `concurrency=32`). Before each action the page is read; the replay stops at the
first step where `variants.exposed(obs_B, changed)` is true, or where the reader text differs from the baseline's
(`obs_hash`) with nothing flagged (counted as `changed_unflagged`; it should be 0). That replay page, already at step k,
is handed to `run_session(resume_from=...)`, so there is one replay pass and no second one.

**The three cases.**
1. *Never exposed* (the replay matched to the end): the B record is the baseline record relabelled `page_version "B"`,
   `page_hash` rewritten to B's, `forked_from = {baseline session, step: len(steps)}`. No model call, `usage.calls = 0`.
2. *Exposed at step k*: the first k baseline steps are copied (not re-charged: `usage` counts steps from k on), history
   and mental state are rebuilt from them, and `run_session` continues from step k on B.
3. *Diverged* (the baseline's action at the step is not legal on B's page, because the edit removed or renamed what the
   shopper used): that step is the exposure point; fork there as in 2. If the page refuses an action mid-replay, the
   page is rebuilt cleanly with `fork.resume` for the first k actions.

A baseline session that ended in `error` is not forked; its id is in `CompareSummary.baseline_errors`.

**Which shoppers a pilot takes.** `n_pairs=n` takes the first n baseline personas in their **sampled order**
(`persona_ids` in the identity file, written by `record_baseline`; persona-id order for an older file), the same
subset in the same order for every edit. The baseline file itself is written in completion order, so its first n
records would be the n fastest finishers (early leavers over-represented).

**Replay checks.** "Never exposed" is verified at the end of the replay too: B's final page must be the checkout page
iff the baseline ended at checkout, and the last action must navigate iff it did in the baseline; otherwise the
shopper is forked at the last step as `diverged`. A baseline step that itself logged an error is not replayed: the
prefix stops before it and the shopper is forked there (`baseline_error_steps`). If anything raises between `find_fork`
and `run_session`, the replay page is closed.

**Same runner guarantees as 3.1.** `compare_edit` holds the GPU clock, has the circuit breaker (`stopped="failures"`,
`failed_by_version`), prices dropped sessions into `usd_spent` (`dropped_usd`), runs model calls on the dedicated pool,
refuses to resume over B records made under other settings (`ResumeMismatch`), and takes `allow_dirty`,
`gpu_usd_per_second`, `max_failed`. `record_baseline` goes through `run_crowd`, so it has them too.

**Summary** (`CompareSummary`): `never_exposed`, `exposed`, `diverged`, `changed_unflagged`, `calls_made`,
`calls_full_rerun` (the baseline sessions' own calls, a proxy for a from-scratch B run), `calls_saved`, `usd_spent`.
The proxy overstates the saving when the edit changes what shoppers do; the equivalence test also counts a real
from-scratch run. Results are appended to `out_path` as they finish; a restart skips B sessions already there.

**Equivalence** (`tests/simulation/test_baseline.py`, slow): with a deterministic scripted model, `compare_edit`'s B
records equal a from-scratch B run with the same seeds, step for step (actions, observation hashes, exposure flags,
outcomes), for an edit that changes some shoppers' behaviour (`vague-cta`) and one that removes what they used. This
holds only while the model is a function of its messages and seed, which pre-registration §4a measures for the real one.

**Stopping rules** (`ecosim/evaluation/stopping.py`, 3.4): `run_pilot_then_fixed` is the pre-registered flow (100 pairs,
then the direction-blind pair count, caps 250 defect and 300 neutral). `screen_sequential` is the screening rule only,
and must not be used for Test 2. Both take `next_batch(n) -> pairs`.
