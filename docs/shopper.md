# The shopper step: mental state, prompt and output (micro-phase 2.3, frozen interface)

One LLM call per step. It takes who the shopper is, what they were thinking, what they did so far and what's on
screen, and returns their updated mental state **and** their next action. Depends on: 1.3 (`Observation`), 1.4
(`Action`, `action_schema`), 2.2 (`Persona`). Used by: 2.4 (logs), 2.5 (the live loop), 5.4 (OPeRA replay), 6.2
(training labels).

Modules: `ecosim/cognition/mental_state.py` (schema, validation; standard library only) and
`ecosim/cognition/prompts.py` (prompt building and output parsing). Design notes come from the ShopMind paper's
description of mental-state modelling; **no ShopMind code or prompt text is used** (its repo has no licence).

## 1. Mental state

```python
MentalState(stage, beliefs, doubts, intention)          # frozen dataclass, to_dict()/from_dict()
Belief(object, attribute, judgement, evidence, confidence)
```
- `stage`: one of `explore | evaluate | compare | decide | confirm`.
- `beliefs`: 0–4 items. `object` (what it's about, ≤ 60 chars), `attribute` (≤ 40), `judgement` (≤ 80),
  `evidence` (what on the page supports it, ≤ 100), `confidence` (`low | medium | high`).
- `doubts`: 0–3 strings (≤ 100 chars each): what the shopper is unsure about.
- `intention`: one string (≤ 140 chars): what they're about to do and why.
- `MentalState.initial()` is `stage="explore"`, no beliefs, no doubts, `intention=""`.

The length limits are part of the output schema. They exist because unbounded fields got cut off mid-string in about
6% of calls in the 2.1 smoke test.

## 2. Output of one call (schema-constrained JSON)

```json
{"state": {"stage": "...", "beliefs": [...], "doubts": [...], "intention": "..."},
 "action": {"type": "...", ...}}
```
- `step_schema(obs, *, can_go_back) -> dict` builds the JSON Schema: the state schema above, plus
  `action_schema(obs, can_go_back=...)` from 1.4, with `required: ["state", "action"]` and no extra properties. The
  action is therefore legal by construction (except the page-specific quantity limit; see `docs/actions.md`).
- `state` comes **before** `action` in the schema's property order, so the model writes its thinking first and the
  action follows from it.
- `parse_step(json) -> (MentalState, Action)` validates both. Invalid output raises `StepOutputError`. The caller (2.5)
  decides whether to retry.
- Call settings: `max_tokens=700`. Live crowd runs sample at temperature 0.7 with a per-shopper seed (2.5 adds the
  `seed` parameter to the client). OPeRA replay uses greedy decoding (pre-registration §3).

## 3. Input of one call (message layout, ordered for prompt caching)

Order matters: vLLM reuses the longest shared **prefix**, and many shoppers look at the same page at the same time.

1. **System** (fixed text, identical for every call): the role and the rules (§4).
2. **Page**: `obs.text` exactly as the reader produced it. Shared across every shopper on the same page state.
3. **Persona**: `render_persona(persona)`, or the fixed line `Persona: not available.` when there's none. The
   **no-persona variant** (baseline B4) omits this block and the persona sentence in the system text. That's the only
   difference.
4. **So far**: the last 6 actions, one line each, oldest first: `<n>. <type> <target role> "<target name>"` plus
   ` -> <new page title>` when it navigated. Earlier steps are summarised as `(… <k> earlier steps)`. No step counter
   and no mention of a step limit, since a real shopper doesn't know one.
4a. **What has been looked at** (added 2026-12-22, `SeenTracker`, passed as `build_messages(..., seen=)`): between
   "So far" and "Previous state", three lines, each omitted when empty: `On this page you have already looked at: <heading>; ...`,
   `Not yet looked at: <headed sections of this page never in view>`, `Pages visited: <title>; ...; this page.` A section
   partly in view counts as looked at; memory is per page URL and survives revisits. When nothing is left, the second
   line reads `You have looked at every section of this page.` When the last 3 or more actions were all `scroll_to` or
   `read`, a line follows it: `Your last <n> actions only moved around this page or re-read it; nothing else has happened.` **Static mode (OPeRA replay)
   and `seen=None` render nothing** (no viewport, so nothing is known). The block is after the page message, so
   `messages[:2]` is unchanged.
5. **Previous state**: the previous `MentalState` as compact JSON, or `(none: just arrived)` on the first step.
   **In OPeRA replay there is no previous state** (each step is predicted independently under the true history), so
   this block always reads `(none)` there. That's stated in the Test 1 labels.
6. **Instruction**: one fixed line asking for the JSON output.

`build_messages(obs, persona, history, prev_state, *, variant="full"|"no_persona") -> list[dict]` returns OpenAI-style
messages. The system and page parts go in a way that keeps them a common prefix. A test asserts that two different
personas on the same page share every byte up to the persona block.

## 4. The system text (fixed, in `prompts.py`)

It must say, in plain words:
- You're simulating how **this particular person** would shop this page: what they'd realistically do next, not what
  would be optimal. People skim, hesitate, compare, get bored and leave.
- **Leaving is a normal outcome.** Use `leave` when this person would stop: not interested, too expensive, can't
  find what they need, or done.
- Use only what's shown in the page text. Don't assume prices, features, stock or policies that aren't shown.
- You can only act on listed elements. To see a section marked `[below]` or `[above]`, use `scroll_to` with the id in
  square brackets on its `---` line.
- What is on screen (sections marked `[in view]`) has already been read: reading it isn't a step left to do; record
  what was found as beliefs and plan what comes after. Don't repeat an action that changed nothing.
- Don't scroll back to a section already looked at unless something in it is needed; once the person has seen what they
  would want to see, make the decision they would make (choose options and add to cart, look elsewhere, or leave).
  Nothing pushes toward buying or leaving.
- Update the state every turn: new beliefs with evidence, answered doubts dropped, a new intention (what they do
  next, having read what is on screen); don't repeat an intention already carried out.
- Never enter personal or payment details.
- Return only the JSON.

It must **not** mention tests, experiments, scoring, A/B versions, or that the page may have been edited.

`render_persona` writes 3–5 plain sentences from the `Persona` fields (age band, household income band, region,
how often they shop online, price sensitivity and patience as words: low / moderate / high, the Big Five as words
for the traits that are notably high or low, the goal, and the budget if any). Fields that are `None` are left
out, never guessed.

## 5. Done-when tests (`tests/cognition/test_mental_state.py`, `tests/cognition/test_prompts.py`)

- `MentalState` round-trips; length and count limits are enforced; `initial()` is valid.
- `step_schema` accepts a valid step and rejects: a missing `action`, an illegal action target, a 5th belief, an
  over-long intention, extra properties. Checked with the small schema checker from the 1.4 tests.
- `parse_step` on good and bad payloads.
- **Prefix sharing:** the same page with two personas gives messages identical up to the persona block; the same
  persona on two pages differs from the page block on.
- **Variants:** `no_persona` differs from `full` only by the persona block and the one persona sentence.
- **Persona rendering:** `None` fields never appear as "None" or "unknown"; a persona with no survey gives the fixed
  line; the same persona always renders the same text.
- **Snapshot test** of the full message list for one fixed (observation, persona, history, state), so prompt changes
  show up in review. The pre-registration freezes the prompt by commit hash before Test 1.
- **Token budget:** for the mock store's product page, the whole input is under 1,500 tokens (estimate), and the
  largest valid output fits in 700 tokens (estimate).
- No model calls in these tests.

## 6. Settled during implementation (2026-12-22)

- **Messages:** `[0]` system; `[1]` user `"Current page:\n" + obs.text` (byte-identical across personas: the cacheable
  prefix is `messages[:2]`); `[2]` user with the persona block, `So far:`, `Previous state:` and the instruction.
- **History lines** append the chosen value or text: `2. select_option select "Size" = "12 x 16 in"`. Numbers are
  positions in the whole history. An empty history reads `So far: (nothing yet)`.
- **Previous state** reads `(none: just arrived)` only when the history is empty. With history but no state (OPeRA
  replay), it reads `(none)`.
- **`no_persona`** drops the persona block and the one persona **rule line** of the system text (two sentences).
- **Forbidden topics:** the system text never hints at being tested or evaluated. The stage name `evaluate` is
  allowed.
- The system text explains the stage and state fields in one rule line, because the model isn't shown the schema.
- `StepOutputError` (a `ValueError`) and `state_schema()` live in `mental_state.py`; `HistoryItem` lives in
  `prompts.py`. `render_persona(None)` gives `Persona: not available.`; budgets are rounded to whole dollars.
- Measured on the mock product page: input about 914 tokens, largest valid output about 530 tokens.

- **2026-12-22 (shopper memory, after the 2.5 smoke test):** all 10 smoke shoppers looped on `scroll_to` with an
  unchanged intention (`results/2.5-smoke.md`). Part 1 (decision 0018) put section ids in the page text; this part adds
  `SeenTracker` (§3 item 4a) and the three system-text rules in §4. The policy keeps one tracker per session and, on a
  fork, `find_fork` fills it while replaying the prefix (`resume_from["seen"]`).
- **2026-12-22 (dev run 1, `results/dev/shopper-memory.md`):** 19 of 20 shoppers still hit the step cap: the intention
  was a plan to read something already on screen, repeated turn after turn. The system text now says what is on screen
  has been read, and the seen block gains the two code-built lines in §3 item 4a.

- **2026-12-22 (prompt variants, before the Test 1 freeze):** `build_messages(..., prompt_variant=)` picks one of
  `PROMPT_VARIANTS`: `control` (the default: everything above, byte for byte), `static_page` (four system lines
  rewritten for a page shown whole with no carried state), `action_guide` (one added system line that says what each
  action type does), `scroll_runs` ("So far" shows two or more scrolls in a row as one line with a count and the
  distance, from `HistoryItem.scroll_px`), `replay` (all three). They are candidates for the OPeRA replay prompt
  only; the live session never passes the parameter. `system_text(variant, prompt_variant)` returns the system
  message of a combination. Protocol and selection rule: `docs/prompt-dev.md`.

Out of scope for 2.3: calling the model, retries, the session loop (2.5), log format (2.4), OPeRA history mapping (5.2).
