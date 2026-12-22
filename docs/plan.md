# ecosim: phasing plan

**What we're building:** an LLM-driven, agent-based simulation of shoppers on real e-commerce store pages. Simulated
people (persona + mental state + an LLM that picks the next action) shop a page in a headless browser. A crowd of
them runs on page version A and version B, and the scorer says which version does better and where people drop off.
The MVP is **prompting only** (no training). Imitation learning (a LoRA) is Phase 6 and runs only if the measurements
call for it.

## Status (2026-12-22)

Derived from the repo (code, `results/`, `git log`, `ctx brief`). **`docs/PREREGISTRATION.md` is the authority** for
every number, metric, budget and decision rule; this plan does not repeat its detail, and where the two differ the
pre-registration wins (it was approved by the human and has amendments A1-A6 in section 9).

| Micro-phases | State |
|---|---|
| Phase 0 (0.1-0.4) | Done |
| Phase 1 (1.1-1.6) | Done |
| 2.1-2.4 | Done |
| 2.5 Shopper loop | Built. First smoke test (10 shoppers, `results/2.5-smoke.md`): mechanically fine, but all 10 looped on scrolling to the step cap. Root cause (page text did not show section ids; scrolling was not legal in static mode) fixed in the reader and actions; shopper memory is being wired; real behaviour checks pending |
| 3.1-3.5 | Built. Review fixes for the Test 2 runner and scorer are in flight |
| 4.1 Test-page suite | Done |
| 4.2-4.4 | Test 2 runner built, **not run** |
| 5.1-5.5 | Done |
| 5.6 Model comparison + pick | Not run |
| Phase 6 | Not started (only if the measurements call for it) |
| Phase 7 | Outline only |

No pre-registered test has run. Model spend so far is $0.73 of the $20 cap for Phases 4 and 5 (pre-registration §0).
Numbers the plan's body predates: 54 OPeRA users (10 tuning, 44 test; A1), Test 1 page cap 8,000 tokens (the live
simulator keeps 4,000; A3 amendment on the cap), six scored Test 1 action types (A4), $20 total budget (§0).

---

## Package layout

Mirrors ShopMind's package organisation (decision 0013): folders and module names only, no code or text copied.

```
ecosim/
  world/           browser.py, store.py, page_reader.py, transitions.py, fork.py, variants.py   (1.1-1.6)
  config/          action_config.py                                                             (1.4)
  profile/         profile_sampler.py, priors/*.json, opera_loader.py, opera_adapter.py         (2.2, 5.1-5.3)
  infrastructure/  llm_client.py, spend.py                                                      (2.1)
  cognition/       mental_state.py, prompts.py                                                  (2.3)
  policy/          llm_policy.py, prompts.py                                                    (2.5)
  planning/        (placeholder, nothing assigned yet)
  simulation/      episode_logger.py, orchestrator.py, baseline.py                              (2.4, 3.1, 3.2)
  evaluation/      scorer.py, stats.py, stopping.py, checker.py, test2.py, opera_replay.py, baselines.py (3.3-3.5, 4.2, 5.4-5.5)
scripts/modal_vllm.py, modal_vllm_checker.py   root CLIs: ecosim_simulate.py (2.5), ecosim_test2.py (4.2), ecosim_replay.py (5.4)   stores/ (mock store files)   tools/ctx.py   tests/ (mirrors ecosim/)
```

Where we deliberately differ from ShopMind: we keep `pyproject.toml`, a `tests/` tree, the `stores/` mock-store
directory, `tools/ctx.py`, and an `evaluation/` package that ShopMind does not have.

---

## Decisions already made (from the design conversation)

| Topic | Decision |
|---|---|
| Perception | Rendered page → text + layout notes (section, size, above/below fold, contrast). Screenshots later. |
| Shopper model | Qwen3-30B-A3B-Instruct-2507 (non-thinking), self-hosted with vLLM on Modal. Fresh deploy, **not** `qwen-bridge`. Qwen3-8B is the LoRA target. Pick confirmed or changed by 5.6. |
| Calls per step | **One** structured call (mental state + action). ShopMind-style look-ahead only if 5.6 shows it helps. |
| Speed levers | Same personas on A and B (paired seeds) · fork at first exposure + reuse baseline sessions · sequential stopping · render each page once + prefix caching · cheap crowd model + stronger checker on a sample · coarse actions. |
| Leaving | Allowed from day one. |
| Stores | Mock stores supplied by the user, for the MVP. |
| Validation | Ladder: rung 0 = sense checks on mock stores (Phase 4) · rung 1 = OPeRA step imitation (Phase 5) · rungs 2–3 = real data (Phase 7, outline only). |
| Agent context | Local, not committed; parallel agents claim files; a Claude Code SessionStart hook injects the brief (Phase 0.2). |

## Hard rules (every phase)

- **Don't copy ShopMind code** (its repo has no licence). Rebuild from the paper's design and write everything fresh.
- **OPeRA is research-only.** Benchmark use only; never ship a model trained on it; label every OPeRA number. **Ask the user before downloading.**
- **No writes to live stores.** Mock stores and local copies only.
- **No secrets** in code, commits or logs. Keys come from environment variables only.
- **Edits must be visible to humans:** no hidden text aimed at agents, no invented facts (Legible's rule).
- **Git:** the merge queue in `AGENTS.md` (Git section) is the rule: a branch per lane in its own worktree, a commit per
  small working feature (imperative messages ending with the micro-phase id), run only the tests for the code you touched,
  push to your own branch (never `main`), and the lead integrates. Don't open PRs unless asked.
- **Stop and report to the user at the end of each phase**, and at every gate (G1–G5).

## Gates (user decisions that block work)

| Gate | Blocks | What's needed |
|---|---|---|
| **G1** | 1.1 | Mock stores delivered (page HTML/JS + facts JSON; optional planted-defect versions) |
| **G2** | 2.1 | Modal account access and a spend cap for inference |
| **G3** | 5.1 | OK to download OPeRA (file names and sizes shown first) |
| **G4** | 6.3 | GPU budget for LoRA training |
| **G5** | 3.5 | Which stronger model checks the crowd (a bigger Qwen, or another model) |

## Settled questions (2026-12-22)

1. This plan and `docs/` are **committed**. Only `.context/` stays local.
2. **One mock store** for now. Its format is still to come with G1.
3. Results live in **`results/` in the repo**, tracked.

---

## Dependency map

Only **direct** dependencies are listed. Anything implied through another phase is left out. The graph was checked by
script: no cycles, no dependency on a later-numbered phase, no redundant edges.

```mermaid
graph LR
  P01[0.1 scaffold] --> P02[0.2 ctx system] --> P03[0.3 seed context]
  P03 --> P04[0.4 pre-registration]
  P03 --> P11[1.1 mock store intake]
  P03 --> P12[1.2 browser harness] --> P13[1.3 page reader] --> P14[1.4 actions + executor] --> P15[1.5 session fork]
  P11 --> P16[1.6 page variants + exposure]
  P13 --> P16
  P03 --> P21[2.1 inference backend]
  P03 --> P22[2.2 persona sampler]
  P14 --> P23[2.3 output schema + prompts]
  P22 --> P23
  P23 --> P24[2.4 session logger]
  P21 --> P25[2.5 shopper loop]
  P24 --> P25
  P25 --> P31[3.1 crowd runner]
  P16 --> P31
  P31 --> P32[3.2 baseline reuse + fork]
  P15 --> P32
  P24 --> P33[3.3 scorer]
  P31 --> P34[3.4 sequential stopping]
  P33 --> P34
  P04 --> P34
  P31 --> P35[3.5 checker tier]
  P16 --> P41[4.1 test-page suite]
  P31 --> P42[4.2 A/A noise]
  P33 --> P42
  P41 --> P43[4.3 sensitivity + invariance]
  P42 --> P43
  P32 --> P43
  P34 --> P43
  P56 --> P42
  P56 --> P44
  P31 --> P44[4.4 persona coherence + endings]
  P33 --> P44
  P43 --> P45[4.5 rung-0 report]
  P44 --> P45
  P35 --> P45
  P04 --> P51[5.1 OPeRA intake]
  P51 --> P52[5.2 action mapping]
  P14 --> P52
  P51 --> P53[5.3 observation conversion]
  P13 --> P53
  P52 --> P54[5.4 replay harness]
  P53 --> P54
  P23 --> P54
  P21 --> P54
  P54 --> P55[5.5 baselines] --> P56[5.6 model comparison]
  P52 --> P61[6.1 SFT data]
  P53 --> P61
  P61 --> P62[6.2 mental-state labels]
  P23 --> P62
  P61 --> P63[6.3 LoRA actions-only]
  P21 --> P63
  P62 --> P64[6.4 LoRA + mental state]
  P63 --> P64
  P64 --> P65[6.5 imitation eval]
  P45 --> P65
```

| ID | Micro-phase | Needs | Unblocks | Gate | Size |
|---|---|---|---|---|---|
| 0.1 | Repo scaffold | — | 0.2 | — | S |
| 0.2 | Context-sharing system (`ctx`) | 0.1 | 0.3 | — | M |
| 0.3 | Seed context | 0.2 | 0.4, 1.1, 1.2, 2.1, 2.2 | — | S |
| 0.4 | Pre-registration (metrics + decision rules) | 0.3 | 3.4, 5.1 | — | S |
| 1.1 | Mock store intake | 0.3 | 1.6 | G1 | S |
| 1.2 | Browser harness | 0.3 | 1.3 | — | M |
| 1.3 | Page reader | 1.2 | 1.4, 1.6, 5.3 | — | L |
| 1.4 | Action space + executor | 1.3 | 1.5, 2.3, 5.2 | — | M |
| 1.5 | Session fork (replay a prefix) | 1.4 | 3.2 | — | M |
| 1.6 | Page variants + first-exposure detection | 1.1, 1.3 | 3.1, 4.1 | — | M |
| 2.1 | Inference backend (vLLM on Modal) | 0.3 | 2.5, 5.4, 6.3 | G2 | M |
| 2.2 | Persona sampler | 0.3 | 2.3 | — | M |
| 2.3 | Output schema + prompts | 1.4, 2.2 | 2.4, 5.4, 6.2 | — | M |
| 2.4 | Session logger | 2.3 | 2.5, 3.3 | — | S |
| 2.5 | Shopper loop | 2.1, 2.4 | 3.1 | — | M |
| 3.1 | Crowd runner (paired, parallel) | 2.5, 1.6 | 3.2, 3.4, 3.5, 4.2, 4.4 | — | M |
| 3.2 | Baseline reuse + fork at exposure | 3.1, 1.5 | 4.3 | — | M |
| 3.3 | Scorer (funnel + paired CIs) | 2.4 | 3.4, 4.2, 4.4 | — | M |
| 3.4 | Sequential stopping | 3.1, 3.3, 0.4 | 4.3 | — | S |
| 3.5 | Checker tier | 3.1 | 4.5 | G5 | S |
| 4.1 | Test-page suite (defects + neutral edits) | 1.6 | 4.3 | — | M |
| 4.2 | A/A noise test | 3.1, 3.3, 5.6 | 4.3 | — | S |
| 4.3 | Sensitivity + invariance runs | 4.1, 4.2, 3.2, 3.4 | 4.5 | — | M |
| 4.4 | Persona coherence + ending mix | 3.1, 3.3, 5.6 | 4.5 | — | S |
| 4.5 | Rung-0 report + go/no-go | 4.3, 4.4, 3.5 | 6.5 | — | S |
| 5.1 | OPeRA intake | 0.4 | 5.2, 5.3 | G3 | S |
| 5.2 | OPeRA → our action vocabulary | 5.1, 1.4 | 5.4, 6.1 | — | M |
| 5.3 | OPeRA pages → our page-reader format | 5.1, 1.3 | 5.4, 6.1 | — | L |
| 5.4 | Replay harness (teacher-forced) | 5.2, 5.3, 2.3, 2.1 | 5.5 | — | M |
| 5.5 | Baselines | 5.4 | 5.6 | — | S |
| 5.6 | Model comparison + pick | 5.5 | 4.2, 4.4 | — | M |
| 6.1 | SFT data builder | 5.2, 5.3 | 6.2, 6.3 | — | M |
| 6.2 | Mental-state pseudo-labels | 6.1, 2.3 | 6.4 | — | M |
| 6.3 | LoRA, actions only (Qwen3-8B) | 6.1, 2.1 | 6.4 | G4 | M |
| 6.4 | LoRA with mental state | 6.2, 6.3 | 6.5 | G4 | M |
| 6.5 | Imitation evaluation | 6.4, 4.5 | — | — | M |

**Critical path (14 steps):** 0.1 → 0.2 → 0.3 → 1.2 → 1.3 → 1.4 → 2.3 → 2.4 → 2.5 → 3.1 → 4.2 → 4.3 → 4.5 → 6.5.
**1.3 (page reader)** is the largest item on it. Slippage there delays everything.

**Waves** (everything in a wave can run in parallel once the previous waves are done):

| Wave | Micro-phases |
|---|---|
| 1 | 0.1 |
| 2 | 0.2 |
| 3 | 0.3 |
| 4 | 0.4, 1.1, 1.2, 2.1, 2.2 |
| 5 | 1.3, 5.1 |
| 6 | 1.4, 1.6, 5.3 |
| 7 | 1.5, 2.3, 4.1, 5.2 |
| 8 | 2.4, 5.4, 6.1 |
| 9 | 2.5, 3.3, 5.5, 6.2, 6.3 |
| 10 | 3.1, 5.6, 6.4 |
| 11 | 3.2, 3.4, 3.5, 4.2, 4.4 |
| 12 | 4.3 |
| 13 | 4.5 |
| 14 | 6.5 |

**Parallel lanes after 0.3** (one git worktree each; claims stop collisions):
- **Lane A, environment:** 1.2 → 1.3 → 1.4 → 1.5 / 1.6
- **Lane B, inference:** 2.1 (waits for G2)
- **Lane C, people:** 2.2
- **Lane D, measurement:** 0.4 → 5.1 (waits for G3) → 5.2 / 5.3

---

## Conventions used by every micro-phase

### Subagent roles

The **lead** is the session that owns the micro-phase. It holds the claims, integrates the work and makes the commit.
Subagents are spawned only when the work splits cleanly. Most micro-phases need 0–2. No phase uses more than 3 at once.

| Role | Agent type | Gets | Returns |
|---|---|---|---|
| **Implementer** | general-purpose | The interface contract from upstream handoffs, the files it may touch, the done-when tests | Code + a short note on deviations |
| **Test writer** | general-purpose | **The interface spec only, never the implementation**, so the tests aren't anchored on the code | Tests |
| **Reviewer** | general-purpose, fresh | The diff and the contract, **not** the lead's conclusions | Ranked findings (bugs, broken invariants, rule violations) |
| **Researcher** | web-fetch / general-purpose | One precise question with the sources to use | A sourced answer (prices, census tables, dataset cards, library APIs) |
| **Explorer** | Explore | A search target (e.g. Legible code to learn from) | Locations + a conclusion, not file dumps |

Rules: a subagent never edits files outside the lead's claim set. Nothing is done twice (once delegated, the lead
waits). Reviewers see code, not opinions.

### Context protocol (every micro-phase)

Built in 0.2. Before it exists, 0.1 and 0.2 hand off through their commit messages, and 0.3 writes their handoffs into `.context/`.

1. **Start:** `ctx brief --files <claim set>`. This gives the project summary, the topology map, recent handoffs, the
   active claims, and the **contracts of the upstream micro-phases** listed under "Needs".
2. **Claim:** `ctx claim --as <agent-id> <paths>` before editing. Release when done.
3. **Brief subagents:** pass the upstream contracts plus this micro-phase's section of the plan, **not** the whole
   conversation.
4. **Record decisions:** `ctx decide "<title>"` for anything a later phase depends on (schemas, vocabularies, thresholds).
5. **Finish:** update `.context/topology.md` (new modules and their contracts), then run `ctx handoff`:
   what changed, branch, commit, **the contract** (what dependents may rely on), open tensions, next micro-phase.

Each micro-phase below lists its **Load** (beyond the standard brief), **Claim**, **Decide**, and **Contract out**.

---

## Phase 0: Foundations

### 0.1 Repo scaffold
**Needs:** — · **Unblocks:** 0.2 · **Size:** S
- **Goal:** an empty project that installs, tests and type-checks.
- **Deliverables:** `pyproject.toml` (Python 3.11, package `ecosim/`), `tests/`, pytest config, `.gitignore`
  (including `.context/` and `.env*`; `results/` is tracked), `AGENTS.md` (canonical agent
  instructions), `CLAUDE.md` (one line: `@AGENTS.md`).
- **Done when:** `pytest` runs green on an empty suite; both instruction files load in Claude Code.
- **Subagents:** none (lead only).
- **Context:** Load: this plan. Claim: repo root files. Decide: package layout and Python version. Contract out:
  where code, tests and docs go.

### 0.2 Context-sharing system (`ctx`)
**Needs:** 0.1 · **Unblocks:** 0.3 · **Size:** M
- **Goal:** shared, local context for every coding agent, safe for parallel work across git worktrees.
- **Design (agreed):** context lives in `<main checkout>/.context/` (gitignored), found from any worktree via
  `git rev-parse --git-common-dir`. Commands: `brief [--files]`, `claim`, `release`, `handoff`, `decide`, `check`.
  Claims are stored in `claims.json`, guarded by `fcntl.flock` (atomic check-and-write, released if a process crashes),
  with a TTL so dead sessions expire. A claim conflicts when either path is a prefix of the other. Standard library only.
  Claude Code gets a **SessionStart hook** in `.claude/settings.json` that runs `ctx brief`. Codex is told in `AGENTS.md`
  to run it first.
- **Done when:** tests pass for concurrent claims from several processes (exactly one wins), overlapping paths,
  expiry, worktree resolution, and `check` flagging topology paths that no longer exist.
- **Subagents:** Test writer (given the CLI spec above, writes the concurrency and worktree tests). Reviewer (fresh,
  focus: races, path escaping with `..`, lock handling).
- **Context:** Load: AGENTS.md. Claim: `tools/ctx.py`, `tests/test_ctx.py`, `.claude/settings.json`.
  Decide: claim TTL, agent-id format. Contract out: the `ctx` command set and file layout.

### 0.3 Seed context
**Needs:** 0.2 · **Unblocks:** 0.4, 1.1, 1.2, 2.1, 2.2 · **Size:** S
- **Goal:** turn this design conversation into durable context so a fresh agent can start any lane cold.
- **Deliverables:** `.context/project.md` (goal, hard rules, decisions table, gates, open questions),
  `.context/topology.md` (planned modules and their contracts), decision records 0001+ for every row of
  "Decisions already made".
- **Done when:** a fresh agent given only `ctx brief` can say what's being built and what the next step is.
  Test it with a fresh subagent.
- **Subagents:** Reviewer (fresh, given only `ctx brief`, asked "what is this project and what would you do next?").
  Gaps in its answer get fixed.
- **Context:** Load: this plan. Claim: `.context/`. Decide: —. Contract out: the project brief every later phase starts from.

### 0.4 Pre-registration
**Needs:** 0.3 · **Unblocks:** 3.4, 5.1 · **Size:** S
- **Goal:** fix the metrics, baselines, splits, stopping rules and decision rules **before** any model runs.
- **Deliverables:** `docs/PREREGISTRATION.md`:
  - **Test 1 (OPeRA):** macro recall over the scored action types (primary; Test 1 scores six types, A4), exact match, leave/buy recall, top-k
    calibration, invalid-output rate; baselines; split of 10 tuning users and 44 test users (54 OPeRA users in the files; pre-registration A1); CIs by bootstrapping users.
  - **Test 2 (mock stores):** A/A false-alarm rate ≤5%; sensitivity and invariance pass rules; equivalence margin ±3 pts.
  - **Stopping:** sequential stopping rule.
  - **Decision rule:** the cheapest model within the best model's CI that also passes Test 2.
- **Done when:** the user approves the document, and its date and commit come before any result.
- **Subagents:** Reviewer (fresh, adversarial: "how could these metrics be gamed or mislead?").
- **Context:** Load: the measurement design in project.md. Claim: `docs/PREREGISTRATION.md`.
  Decide: every threshold. Contract out: the frozen metric definitions 3.4, 4.x and 5.x must implement exactly.

---

## Phase 1: Environment (the stage)

### 1.1 Mock store intake
**Needs:** 0.3 · **Unblocks:** 1.6 · **Gate:** G1 · **Size:** S
- **Goal:** load the user's mock stores as servable pages plus ground-truth facts.
- **Deliverables:** `ecosim/world/store.py` with a loader, a facts JSON schema (products, prices, options, plans), and a local
  static server. A validator checks that every price and product in the facts appears on the page.
- **Done when:** every mock store serves locally and passes the validator.
- **Subagents:** none.
- **Context:** Load: the mock store files. Claim: `ecosim/world/store.py`, `stores/`. Decide: the facts schema.
  Contract out: `load_store(name) -> Store(url, facts)`.

### 1.2 Browser harness
**Needs:** 0.3 · **Unblocks:** 1.3 · **Size:** M
- **Goal:** deterministic headless browsing.
- **Deliverables:** `ecosim/world/browser.py` (Playwright Chromium). Fixed viewport, locale and timezone. Network blocked
  except the local store server. Animations disabled. One browser with many contexts.
- **Done when:** the same page loaded twice gives an identical DOM snapshot; 50 parallel contexts run on one machine
  without errors (memory measured and noted).
- **Subagents:** Researcher (current Playwright API for context isolation and blocking network requests).
- **Context:** Load: —. Claim: `ecosim/world/browser.py`. Decide: viewport size (desktop first?).
  Contract out: `open_page(url) -> Page`, the determinism guarantees.

### 1.3 Page reader
**Needs:** 1.2 · **Unblocks:** 1.4, 1.6, 5.3 · **Size:** L (critical path)
- **Goal:** rendered page → text with layout notes. This is what a shopper "sees".
- **Deliverables:** `ecosim/world/page_reader.py`. Sections in visual order; visible elements with **stable ids** (derived from
  DOM path and text, the same across runs); per element: role, text, size class, above/below the fold, contrast flag,
  visible or hidden. Hidden text is excluded. Output includes a viewport window (what's on screen now) and a token cap.
- **Done when:** golden-file tests on each mock store pass; ids stay stable across reloads and across a neutral CSS
  edit; hidden elements never appear; output stays under the token cap.
- **Subagents:** Implementer (reader core). Test writer (golden files + id-stability tests, from the spec). Reviewer.
- **Context:** Load: the 1.2 contract. Claim: `ecosim/world/page_reader.py`, `tests/world/test_page_reader.py`. Decide: the observation text format
  (this is a **frozen interface**: 2.3, 5.3 and 6.1 depend on it). Contract out: `read(page) -> Observation(text, elements, viewport)`.

### 1.4 Action space + executor
**Needs:** 1.3 · **Unblocks:** 1.5, 2.3, 5.2 · **Size:** M
- **Goal:** the coarse actions a shopper can take, and their execution.
- **Deliverables:** `ecosim/config/action_config.py` (vocabulary) + `ecosim/world/transitions.py` (executor): `click(id)`, `scroll_to(section)`, `search(text)`, `select_option(id, value)`,
  `set_quantity(id, n)`, `back()`, `read()`, `leave()`. A legal-action list for each observation. The executor returns
  the next observation. Illegal actions are rejected without changing state.
- **Done when:** tests pass for every action on the mock stores; an illegal action leaves the page unchanged; `leave`
  ends the session.
- **Subagents:** Test writer (from the action spec).
- **Context:** Load: the 1.3 contract. Claim: `ecosim/config/action_config.py` (vocabulary) + `ecosim/world/transitions.py` (executor). Decide: the **action vocabulary (frozen)**:
  5.2 maps OPeRA onto it. Contract out: `legal_actions(obs)`, `execute(page, action) -> obs`.

### 1.5 Session fork
**Needs:** 1.4 · **Unblocks:** 3.2 · **Size:** M
- **Goal:** resume a session from step k on another version of the page.
- **Approach:** replay the recorded action prefix on a fresh page, not a browser-state snapshot. This is simpler, and
  correct as long as 1.2 is deterministic.
- **Done when:** replaying k actions reproduces the recorded observation at step k exactly.
- **Subagents:** none.
- **Context:** Load: the 1.2 and 1.4 contracts. Claim: `ecosim/world/fork.py`. Contract out: `resume(url, actions[:k]) -> page`.

### 1.6 Page variants + first-exposure detection
**Needs:** 1.1, 1.3 · **Unblocks:** 3.1, 4.1 · **Size:** M
- **Goal:** apply a JavaScript edit to make version B, and detect when a shopper first *sees* the edited part.
- **Deliverables:** `ecosim/world/variants.py`. Edits are JS patch files applied at page load. A diff of the 1.3 element sets
  gives the changed ids. The exposure check reports whether any changed id is in the current viewport window.
  An edit guard rejects hidden text, edits aimed at agents, and new numbers that aren't in the store's facts.
- **Done when:** the changed ids are exact on test edits; the guard rejects a planted hidden-text edit and an invented price.
- **Subagents:** Reviewer (focus: the guard can't be bypassed).
- **Context:** Load: the 1.1 and 1.3 contracts. Claim: `ecosim/world/variants.py`. Decide: the edit file format.
  Contract out: `apply(store, edit) -> url`, `changed_ids(A, B)`, `exposed(obs, ids)`.

---

## Phase 2: The shopper (prompted, no training)

### 2.1 Inference backend
**Needs:** 0.3 · **Unblocks:** 2.5, 5.4, 6.3 · **Gate:** G2 · **Size:** M
- **Goal:** fast, cheap, schema-enforced LLM calls.
- **Deliverables:** `ecosim/infrastructure/llm_client.py` + `ecosim/infrastructure/spend.py` + `scripts/modal_vllm.py`, a client for any OpenAI-compatible endpoint (model id from an environment
  variable). `scripts/modal_vllm.py` serves Qwen3-30B-A3B-Instruct-2507 in FP8 on one GPU with prefix caching and
  schema-guided decoding. Every call logs tokens, latency and cost. The spend cap from G2 is enforced in code.
- **Done when:** a smoke test returns schema-valid JSON; the second call with the same prefix shows a cache hit;
  throughput (tokens/s at batch size) is measured and recorded.
- **Subagents:** Researcher (current Modal GPU prices, vLLM version, latest Qwen release; confirm the model choice
  before deploying).
- **Context:** Load: the decisions table. Claim: `ecosim/infrastructure/llm_client.py`, `ecosim/infrastructure/spend.py`, `scripts/modal_vllm.py`. Decide: GPU type, max context length.
  Contract out: `complete(messages, schema) -> (json, usage)`.

### 2.2 Persona sampler
**Needs:** 0.3 · **Unblocks:** 2.3 · **Size:** M
- **Goal:** realistic, internally consistent simulated people.
- **Deliverables:** `ecosim/profile/profile_sampler.py`. Schema: age band, income band, region, shopping frequency, price
  sensitivity, patience, Big Five, goal, optional budget. Sampled from public US census-style tables (sources cited in
  code). A consistency checker rejects incoherent combinations and resamples. Seeded and reproducible.
- **Done when:** the same seed gives the same people; the marginal distributions match the source tables within
  tolerance; the checker rejects the planted incoherent cases.
- **Subagents:** Researcher (public tables: age, income, online-shopping rates; with citations).
- **Context:** Load: —. Claim: `ecosim/profile/profile_sampler.py`, `ecosim/profile/priors/`. Decide: **persona schema (frozen)**; OPeRA's
  survey fields should map onto it (check against its dataset card in 5.1). Contract out: `sample(n, seed) -> [Persona]`.

### 2.3 Output schema + prompts
**Needs:** 1.4, 2.2 · **Unblocks:** 2.4, 5.4, 6.2 · **Size:** M
- **Goal:** the single call per step: persona + mental state + observation in, updated mental state + action out.
- **Deliverables:** `ecosim/cognition/mental_state.py`: mental state = stage (explore / evaluate / compare / decide /
  confirm), beliefs (object, attribute, judgement, evidence, confidence), doubts, intention. The action is constrained
  to the legal actions. `ecosim/cognition/prompts.py` holds the templates, ordered so the cacheable part comes first.
  Parsing, validation, and one retry on bad output.
- **Done when:** schema tests pass; a prompt snapshot test passes; the cacheable prefix is the same across steps of one page.
- **Subagents:** none (prompt design is the lead's job; it's a design decision).
- **Context:** Load: the 1.4 and 2.2 contracts, the ShopMind notes (design only). Claim: `ecosim/cognition/`, `ecosim/policy/`.
  Decide: the mental-state schema. Contract out: `step_io(persona, state, obs, legal) -> prompt`, `parse(json) -> (state, action)`.

### 2.4 Session logger
**Needs:** 2.3 · **Unblocks:** 2.5, 3.3 · **Size:** S
- **Goal:** one JSON record per session, the raw material for scoring and later training.
- **Deliverables:** `ecosim/simulation/episode_logger.py`: persona, seed, page version, and per step: observation hash, mental state,
  action, tokens and latency; plus the outcome. Append-only JSONL. Schema version field.
- **Done when:** round-trip tests pass; the schema is documented.
- **Subagents:** none.
- **Context:** Claim: `ecosim/simulation/episode_logger.py`. Decide: the log schema (frozen: 3.3 reads it). Contract out: `SessionLog`.

### 2.5 Shopper loop
**Needs:** 2.1, 2.4 · **Unblocks:** 3.1 · **Size:** M
- **Goal:** one simulated person shops one page from start to finish.
- **Deliverables:** `ecosim/policy/llm_policy.py` + `ecosim/policy/prompts.py` + root CLI `ecosim_simulate.py`: observe → one call → act, until `leave`, add-to-cart or checkout, or the
  step cap (~20). Logs every step.
- **Done when:** 10 sessions on one mock store finish with valid logs; real tokens and seconds per step are measured.
  **These are the first real cost numbers**; update project.md with them.
- **Subagents:** none.
- **Context:** Load: the 2.1, 2.3 and 2.4 contracts. Claim: `ecosim/policy/llm_policy.py` + `ecosim/policy/prompts.py` + root CLI `ecosim_simulate.py`. Contract out:
  `run_session(persona, url, seed) -> SessionLog`, plus the measured cost per step.

---

## Phase 3: The crowd

### 3.1 Crowd runner
**Needs:** 2.5, 1.6 · **Unblocks:** 3.2, 3.4, 3.5, 4.2, 4.4 · **Size:** M
- **Goal:** many shoppers in parallel, with the **same personas and seeds** on A and B.
- **Deliverables:** `ecosim/simulation/orchestrator.py` with a concurrency limit, retry on transient errors, resume after a crash
  (skip finished sessions), and a cost meter that stops at the cap.
- **Done when:** a crowd of 50 runs on A and B; pairing is checked (same persona ids and seeds); a crash mid-run
  resumes without duplicating sessions.
- **Subagents:** Reviewer (focus: races on the results file, duplicate runs, leaked browser contexts).
- **Context:** Claim: `ecosim/simulation/orchestrator.py`. Contract out: `run_crowd(store, variants, n, seed) -> logs`.

### 3.2 Baseline reuse + fork at exposure
**Needs:** 3.1, 1.5 · **Unblocks:** 4.3 · **Size:** M
- **Goal:** record each page's baseline crowd once. For an edit, re-run only from the step where each shopper first
  sees the edited part.
- **Deliverables:** `ecosim/simulation/baseline.py`. A baseline cache keyed by store, page hash and seed. For each session, find
  the first-exposure step (1.6), resume (1.5), and continue on B. Shoppers never exposed are copied unchanged.
- **Done when:** results match a full re-run on a test edit (same seeds); the saving in calls is measured.
- **Subagents:** Test writer (equivalence test: fork result vs full re-run).
- **Context:** Load: the 1.5 and 1.6 contracts. Claim: `ecosim/simulation/baseline.py`. Decide: cache invalidation rules.
  Contract out: `compare(store, edit, n) -> paired logs`.

### 3.3 Scorer
**Needs:** 2.4 · **Unblocks:** 3.4, 4.2, 4.4 · **Size:** M
- **Goal:** turn logs into funnel numbers and an A vs B verdict.
- **Deliverables:** `ecosim/evaluation/scorer.py`: engaged, first step, add-to-cart, leave by section, steps to first step;
  paired differences with bootstrap CIs. Implements the 0.4 definitions exactly.
- **Done when:** tests on synthetic logs with known answers pass, including CI coverage checked by simulation.
- **Subagents:** Test writer (synthetic logs with known effects, written from the 0.4 definitions).
- **Context:** Load: the 0.4 metric definitions, the 2.4 log schema. Claim: `ecosim/evaluation/scorer.py`. Contract out: `score(logs) -> Report`.

### 3.4 Sequential stopping
**Needs:** 3.1, 3.3, 0.4 · **Unblocks:** 4.3 · **Size:** S
- **Goal:** run in batches and stop once the answer is clear, without inflating false positives.
- **Deliverables:** the stopping rule from 0.4 (alpha spending across batches), wired into the crowd runner.
- **Done when:** a simulation with zero true effect keeps the false-positive rate ≤ alpha.
- **Subagents:** none.
- **Context:** Load: 0.4. Claim: `ecosim/evaluation/stopping.py`. Contract out: the `stop_after` option on `run_crowd`.

### 3.5 Checker tier
**Needs:** 3.1 · **Unblocks:** 4.5 · **Gate:** G5 · **Size:** S
- **Goal:** re-run a sample of sessions on a stronger model to catch drift in the crowd model.
- **Deliverables:** about 10% of sessions re-run on the checker model; agreement metrics on action type and outcome.
- **Done when:** an agreement report exists for one crowd.
- **Subagents:** none.
- **Context:** Load: the G5 decision. Claim: `ecosim/evaluation/checker.py`. Contract out: `check(logs, frac) -> agreement`.

---

## Phase 4: Validation rung 0 (mock stores, no human data)

### 4.1 Test-page suite
**Needs:** 1.6 · **Unblocks:** 4.3 · **Size:** M
- **Goal:** edits with a known expected effect.
- **Deliverables:** for each mock store, **defects** (hide the price, remove Add to cart, vague CTA text, push pricing
  below the fold) and **neutral edits** (paraphrased text, reordered footer, renamed CSS classes), all as JS edit files
  that pass the 1.6 guard.
- **Done when:** each edit applies, and the reader diff shows exactly the intended change.
- **Subagents:** Implementer (writes the edit files from a list).
- **Context:** Claim: `tests/suite/`. Contract out: the edit list with expected direction for each.

### 4.2 A/A noise test
**Needs:** 3.1, 3.3, 5.6 · **Unblocks:** 4.3 · **Size:** S
- **Goal:** measure the noise floor. **Run this before any A/B claim.**
- **Deliverables:** the same page vs itself, many crowds; the false-alarm rate.
- **Done when:** the rate is reported against the 0.4 threshold (≤5%). If it fails, stop and report.
- **Context:** Load: 0.4. Contract out: the noise floor in project.md.

### 4.3 Sensitivity + invariance runs
**Needs:** 4.1, 4.2, 3.2, 3.4 · **Unblocks:** 4.5 · **Size:** M
- **Goal:** does the crowd react to real problems and ignore meaningless changes?
- **Deliverables:** every 4.1 edit run through `compare` with sequential stopping; pass/fail for each against 0.4.
- **Done when:** the scorecard is complete; cost and time per comparison are measured.
- **Context:** Load: 0.4, the 4.1 list. Contract out: the scorecard.

### 4.4 Persona coherence + ending mix
**Needs:** 3.1, 3.3, 5.6 · **Unblocks:** 4.5 · **Size:** S
- **Goal:** price-sensitive shoppers act price-sensitive; sessions end the way real ones do.
- **Deliverables:** behaviour compared by persona group; shares of sessions ending in buying, leaving, or hitting the step cap.
- **Done when:** both reports exist with CIs.
- **Context:** Load: the 2.2 schema. Contract out: the coherence report.

### 4.5 Rung-0 report + go/no-go
**Needs:** 4.3, 4.4, 3.5 · **Unblocks:** 6.5 · **Size:** S
- **Goal:** one honest page: does the simulator pass the sense checks, at what cost and speed?
- **Deliverables:** `README.md` results section with known limits, labelled "mock stores, no human data".
- **Done when:** **the user reviews it and decides go/no-go** on Phases 5–6.
- **Subagents:** Reviewer (fresh: "what does this report overclaim?").
- **Context:** Contract out: the go/no-go decision, recorded as a decision.

---

## Phase 5: Validation rung 1 (OPeRA, research-only)

### 5.1 OPeRA intake
**Needs:** 0.4 · **Unblocks:** 5.2, 5.3 · **Gate:** G3 · **Size:** S
- **Goal:** get the data safely and know exactly what's in it.
- **Deliverables:** before asking for G3, a Researcher reads the dataset card and lists file names and sizes. After
  the OK: download into its own empty directory, read only as data (Python `-I`, nothing executed from it). A loader,
  and a licence label on every derived artifact.
- **Done when:** the loader counts match the card (692 sessions, ~28.9k steps; 54 users, where the card says 51); the
  user split from 0.4 is fixed.
- **Subagents:** Researcher (the dataset card: files, sizes, fields, licence wording).
- **Context:** Claim: `ecosim/profile/opera_loader.py`, `data/opera/` (gitignored). Decide: the user split. Contract out: `load_sessions(split)`.

### 5.2 OPeRA → our action vocabulary
**Needs:** 5.1, 1.4 · **Unblocks:** 5.4, 6.1 · **Size:** M
- **Goal:** express real human actions in our coarse actions.
- **Deliverables:** `ecosim/profile/opera_adapter.py` and a documented mapping table, with coverage stats (share of actions
  mapped, unmapped kinds listed).
- **Done when:** ≥95% of steps map, or the gap is reported to the user before going on.
- **Subagents:** Reviewer (are the mapping choices defensible?).
- **Context:** Load: the 1.4 vocabulary. Claim: `ecosim/profile/opera_adapter.py`. Decide: the mapping. Contract out: `map_action(raw) -> Action`.

### 5.3 OPeRA pages → our page-reader format
**Needs:** 5.1, 1.3 · **Unblocks:** 5.4, 6.1 · **Size:** L
- **Goal:** what the model sees in OPeRA must match what it sees in the simulator.
- **Deliverables:** recorded pages re-rendered through the 1.3 reader (load the saved HTML in the harness); element
  ids matched to the recorded action targets.
- **Done when:** ≥90% of recorded click targets resolve to a reader element id, or the gap is reported.
- **Subagents:** Implementer (conversion). Test writer (target-resolution tests).
- **Context:** Load: the 1.3 contract. Claim: `ecosim/profile/opera_adapter.py`. Contract out: `observation(step) -> Observation`.

### 5.4 Replay harness
**Needs:** 5.2, 5.3, 2.3, 2.1 · **Unblocks:** 5.5 · **Size:** M
- **Goal:** for each recorded step, ask the model what the person did next, given their **real** history.
- **Deliverables:** `ecosim/evaluation/opera_replay.py`: persona from the survey, ~10 samples per step for top-k and calibration,
  all metrics from 0.4.
- **Done when:** a dry run on 50 tuning-user steps produces every metric.
- **Context:** Load: 0.4, the 2.3 contract. Claim: `ecosim/evaluation/opera_replay.py`. Contract out: `replay(model, steps) -> metrics`.

### 5.5 Baselines
**Needs:** 5.4 · **Unblocks:** 5.6 · **Size:** S
- **Deliverables:** most-common action, same type as last action, a simple action-sequence model (fit on tuning
  users), and the same LLM with no persona.
- **Done when:** all four produce the 0.4 metrics on the tuning set.
- **Context:** Contract out: baseline numbers.

### 5.6 Model comparison + pick
**Needs:** 5.5 · **Unblocks:** 4.2, 4.4 · **Size:** M
- **Budget note (pre-registration §0):** Test 1 runs before Test 2 and picks the model; Test 2 runs once, on the pick.
  If G3 isn't given, 4.2 and 4.4 run on Qwen3-30B-A3B instead and the pick waits.
- **Goal:** choose the crowd model with data, under the 0.4 decision rule.
- **Deliverables:** Qwen3-8B vs Qwen3-30B-A3B (± a reference model) on ~1,000 test steps plus every leave and buy step.
  Paired, user-level bootstrap CIs; cost per step. Prompts frozen first; the test set is run **once**.
- **Done when:** the report is labelled "OPeRA, 51 Amazon shoppers, research data", and the pick is recorded as a decision.
- **Subagents:** Reviewer (fresh: checks the run followed the pre-registration).
- **Context:** Load: 0.4. Contract out: the chosen model (it updates the 2.1 configuration).

---

## Phase 6: Imitation learning (LoRA), only if the measurements call for it

> Any model trained on OPeRA is **research-only**. A shippable model needs your own consented session data (Phase 7).

### 6.1 SFT data builder
**Needs:** 5.2, 5.3 · **Unblocks:** 6.2, 6.3 · **Size:** M
- **Deliverables:** step → (persona + history + observation, target action), using the 0.4 user split. No reweighting
  of rare actions, to keep the crowd's rates honest.
- **Done when:** no user appears in more than one split; the example count is reported.
- **Context:** Claim: `ecosim/train/data.py`. Contract out: the train/dev/test JSONL.

### 6.2 Mental-state pseudo-labels
**Needs:** 6.1, 2.3 · **Unblocks:** 6.4 · **Size:** M
- **Goal:** add plausible mental states to the training targets (option b).
- **Deliverables:** a stronger model writes a mental state for each step; its quality is checked against OPeRA's 604
  human rationales.
- **Done when:** the agreement report exists and the user OKs using the labels.
- **Context:** Load: the 2.3 schema. Contract out: the labelled JSONL.

### 6.3 LoRA, actions only (Qwen3-8B)
**Needs:** 6.1, 2.1 · **Unblocks:** 6.4 · **Gate:** G4 · **Size:** M
- **Deliverables:** LoRA SFT on Modal (TRL or Unsloth; rank 16–64; 1–3 epochs; loss on the target only); the adapter
  served through 2.1.
- **Done when:** the adapter loads, and dev-set metrics are recorded.
- **Subagents:** Researcher (current TRL/Unsloth LoRA setup for Qwen3).
- **Context:** Claim: `ecosim/train/`, `deploy/train_modal.py`. Contract out: an adapter id usable in `complete()`.

### 6.4 LoRA with mental state
**Needs:** 6.2, 6.3 · **Unblocks:** 6.5 · **Gate:** G4 · **Size:** M
- **Deliverables:** the same recipe as 6.3, with mental-state targets.
- **Done when:** dev-set metrics are recorded next to 6.3's.
- **Context:** Contract out: a second adapter id.

### 6.5 Imitation evaluation
**Needs:** 6.4, 4.5 · **Unblocks:** — · **Size:** M
- **Goal:** did training make shoppers more human, without breaking the crowd?
- **Deliverables:** Test 1 on held-out users (both adapters vs the 5.6 pick); the Phase 4 checks re-run (fine-tuning
  can make a model ignore a missing price); closed-loop totals (session length, action mix, where people leave)
  compared with real sessions.
- **Done when:** the report is written; the user decides whether the trained shopper replaces the prompted one.
- **Subagents:** Reviewer (fresh: does it overclaim?).
- **Context:** Contract out: the decision, recorded as a decision.

---

## Phase 7: Toward real stores (outline only, planned after Phase 5)

- **7.1** Consented session collection on partner stores (reuse ideas from Legible's `adtest` collector: consent,
  GPC/DNT, no personal data).
- **7.2** Rung 2: compare crowd totals with real funnels.
- **7.3** Rung 3: predict real A/B winners before seeing them, against an LLM-judge baseline.
- **7.4** Hook into the edit loop (scan → JS edit → simulated crowd → real-traffic confirm).

## What not to claim, at any phase

- Mock-store results show the simulator is **sensible**, not that it is **realistic**.
- OPeRA results show how well we imitate **51 Amazon shoppers**, not Whop or any other store's buyers.
- Nothing before 7.3 shows the simulator predicts **real A/B outcomes**.
